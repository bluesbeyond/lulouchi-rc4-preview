"""Identical model, sample stream and Torch microbatch step in all four jobs."""
import hashlib
from itertools import islice
import json
import os
from pathlib import Path
import socket
import sys
import time

import torch
from torch.nn import functional as F
from torch.utils.data import Dataset
from torchvision import datasets, transforms
from torchvision.datasets.folder import default_loader
from torchvision.models import resnet50

SEED = 197
IMAGES = 100_000
GLOBAL_BATCH = 2000
MICRO = 100


def manifest_name(count):
    if count not in (IMAGES, 500_000):
        raise ValueError("Expected 100,000 or 500,000 training samples")
    return f"resnet50-seed{SEED}-first{count // 1000}k.tsv"


def prepare(root, count=IMAGES):
    root = Path(root).resolve()
    images = datasets.ImageFolder(root / "train_mini")
    if (len(images), len(images.classes)) != (500000, 10000):
        raise ValueError("Expected the 500k-image, 10k-class iNaturalist mini training set")
    order = torch.randperm(len(images), generator=torch.Generator().manual_seed(SEED))[:count]
    cache = root / ".lulouchi"
    cache.mkdir(exist_ok=True)
    manifest = cache / manifest_name(count)
    tmp = manifest.with_suffix(f".{os.getpid()}.tmp")
    with tmp.open("w") as f:
        for idx in order.tolist():
            filename, label = images.samples[idx]
            f.write(f"{idx}\t{label}\t{Path(filename).relative_to(root)}\n")
    digest = hashlib.sha256(tmp.read_bytes()).hexdigest()
    prefix = hashlib.sha256()
    with tmp.open("rb") as f:
        for line in islice(f, IMAGES):
            prefix.update(line)
    os.replace(tmp, manifest)
    print(json.dumps(dict(root=str(root), manifest=str(manifest), sha256=digest,
                          source_images=len(images), classes=len(images.classes), images=len(order),
                          torch=str(torch.__version__), mps=torch.backends.mps.is_available(),
                          host=socket.gethostname(), first100k_sha256=prefix.hexdigest())))


class Images(Dataset):
    def __init__(self, root, count=IMAGES):
        self.root = Path(root)
        self.count = count
        self.manifest = self.root / ".lulouchi" / manifest_name(count)
        self.rows = None
        self.transform = transforms.Compose([
            transforms.RandomResizedCrop(224), transforms.RandomHorizontalFlip(),
            transforms.ToTensor(), transforms.Normalize([.485,.456,.406],[.229,.224,.225])])

    def __len__(self):
        return self.count

    def __getitem__(self, position):
        if self.rows is None:
            self.rows = self.manifest.read_text().splitlines()
        index, target, filename = self.rows[position].split("\t", 2)
        torch.random.default_generator.manual_seed(SEED + int(index))
        start = time.perf_counter()
        before = time.thread_time()
        image = default_loader(str(self.root / filename))
        decoded = time.perf_counter()
        tensor = self.transform(image)
        return tensor, int(target), (decoded-start, time.perf_counter()-decoded, time.thread_time()-before)


def model():
    return resnet50(weights=None, num_classes=10000)


def forward_loss(model, x, y):
    return F.cross_entropy(model(x), y, reduction="sum")


def optimizer(parameters):
    return torch.optim.SGD(parameters, lr=.05, momentum=.9, weight_decay=.0001)


if __name__ == "__main__":
    prepare(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else IMAGES)
