"""Register all eligible COCO 2017 train IDs and a fixed official validation sample."""
import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import hashlib
import io
import json
import multiprocessing
from pathlib import Path
import random

import numpy as np
from PIL import Image
from pycocotools import mask as coco_mask

CATEGORIES = [0, 5, 2, 16, 9, 44, 6, 3, 17, 62, 21, 67, 18, 19, 4, 1, 64, 20, 63, 7, 72]
LABEL = {cat: i for i, cat in enumerate(CATEGORIES) if i}
CHUNK = 256
SIZE = 224


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for part in iter(lambda: f.read(1 << 20), b''):
            h.update(part)
    return h.hexdigest()


def jsonfile(path, obj):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj, separators=(',', ':')) + '\n')
    tmp.replace(path)


def semantic(anns, h, w):
    seg = np.zeros((h, w), dtype=np.uint8)
    seen = np.zeros((h, w), dtype=bool)
    for ann in anns:
        rle = ann['segmentation']
        if isinstance(rle, list) or isinstance(rle['counts'], list):
            rle = coco_mask.frPyObjects(rle, h, w)
        pixels = coco_mask.decode(rle)
        region = pixels.any(2) if pixels.ndim == 3 else pixels.astype(bool)
        seg[region & ~seen] = LABEL[ann['category_id']]
        seg[region & seen] = 255
        seen |= region
    return seg


def build_chunk(start):
    rows = selected[start:start + CHUNK]
    path = out / f'{start // CHUNK:04d}.npy'
    receipt = path.with_suffix('.json')
    if receipt.exists():
        old = json.loads(receipt.read_bytes())
        if (old['ids'] == [r['id'] for r in rows] and old['annotations_sha256'] == annsha
                and path.exists() and digest(path) == old['sha256']):
            return len(rows)
    packed = np.empty((len(rows), SIZE, SIZE, 4), dtype=np.uint8)
    hashes = []
    for i, row in enumerate(rows):
        h, w = row['height'], row['width']
        name = row['file_name']
        assert Path(name).name == name
        img = (origin / (role + '2017') / name).read_bytes()
        with Image.open(io.BytesIO(img)) as im:
            assert im.size == (w, h)
            packed[i, :, :, :3] = im.convert('RGB').resize((SIZE, SIZE), Image.Resampling.BILINEAR)
        mask = semantic(by_image[row['id']], h, w)
        packed[i, :, :, 3] = Image.fromarray(mask).resize((SIZE, SIZE), Image.Resampling.NEAREST)
        hashes.append([hashlib.sha256(img).hexdigest(), hashlib.sha256(mask.tobytes()).hexdigest()])
    with path.with_suffix('.partial').open('wb') as f:
        np.save(f, packed, allow_pickle=False)
    path.with_suffix('.partial').replace(path)
    jsonfile(receipt, dict(ids=[r['id'] for r in rows], sha256=digest(path), annotations_sha256=annsha,
                           source_jpeg_and_native_mask_sha256=hashes))
    return len(rows)


def split(root, destination, split_name, workers):
    global origin, role, annsha, out, by_image, selected
    origin, role = root, split_name
    out = destination / 'data' / role
    out.mkdir(parents=True, exist_ok=True)
    source = root / 'annotations' / f'instances_{role}2017.json'
    annsha = digest(source)
    doc = json.loads(source.read_bytes())
    by_image = defaultdict(list)
    for a in doc['annotations']:
        if a['category_id'] in LABEL and a.get('segmentation'):
            by_image[a['image_id']].append(a)
    rows = sorted((r for r in doc['images'] if sum(a['area'] for a in by_image[r['id']]) > 1000),
                  key=lambda r: r['id'])
    selected = random.Random(42).sample(rows, len(rows) if role == 'train' else 256)
    ids = [r['id'] for r in selected]
    assert len(ids) == len(set(ids))
    summary = dict(source=role+'2017', official_images=len(doc['images']), official_annotations=len(doc['annotations']),
                   eligible=len(rows), selected=len(ids), annotations_sha256=annsha, chunk=CHUNK,
                   selected_crowd_objects=sum(a.get('iscrowd', 0) for r in selected for a in by_image[r['id']]),
                   categories=CATEGORIES, seed=42, ids=ids)
    jsonfile(destination / f'{role}-ids.json', summary)
    del doc
    print(role, summary['official_images'], summary['eligible'], summary['selected'], flush=True)
    total = 0
    with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context('fork')) as pool:
        for n in pool.map(build_chunk, range(0, len(ids), CHUNK)):
            total += n
            if total % 4096 == 0 or total == len(ids):
                print(role, total, '/', len(ids), flush=True)
    if role == "train":
        counts = np.empty(len(ids), dtype=np.int64)
        for start in range(0, len(ids), CHUNK):
            images = np.load(out / f"{start // CHUNK:04d}.npy", mmap_mode="r", allow_pickle=False)
            counts[start:start + len(images)] = [np.count_nonzero(image[..., 3] != 255) for image in images]
        target = destination / "train-valid-pixels.npy"
        with target.with_suffix(".partial").open("wb") as f:
            np.save(f, counts, allow_pickle=False)
        target.with_suffix(".partial").replace(target)
    return summary


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--origin', type=Path, required=True, help='COCO 2017 images and annotations')
    p.add_argument('--out', type=Path, required=True, help='Fresh directory for the registered data')
    p.add_argument('--workers', type=int, default=3)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    reports = [split(args.origin, args.out, role, args.workers) for role in ('val', 'train')]
    assert not set(reports[0]['ids']).intersection(reports[1]['ids'])
    checks = {}
    for role in ('train', 'val'):
        for receipt in sorted((args.out/'data'/role).glob('*.json')):
            checks[str(receipt.with_suffix('.npy').relative_to(args.out))] = json.loads(receipt.read_bytes())['sha256']
            checks[str(receipt.relative_to(args.out))] = digest(receipt)
        checks[f'{role}-ids.json'] = digest(args.out/f'{role}-ids.json')
    checks['train-valid-pixels.npy'] = digest(args.out/'train-valid-pixels.npy')
    jsonfile(args.out/'data-checksums.json', checks)
    print('DATA READY', digest(args.out/'data-checksums.json'), flush=True)
