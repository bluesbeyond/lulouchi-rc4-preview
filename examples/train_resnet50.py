"""Train a randomly initialized ResNet-50 on labeled ImageFolder splits."""
import argparse
import fcntl
import json
import math
import os
from pathlib import Path
import time
from lulouchi.pool_config import read_document

import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from lulouchi import open_pool


def splits(args):
    normalize = transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    train = datasets.ImageFolder(args.train_dir, transforms.Compose([
        transforms.RandomResizedCrop(224), transforms.RandomHorizontalFlip(),
        transforms.ToTensor(), normalize]))
    val = datasets.ImageFolder(args.val_dir, transforms.Compose([
        transforms.Resize(256), transforms.CenterCrop(224), transforms.ToTensor(), normalize]))
    if train.class_to_idx != val.class_to_idx:
        raise ValueError("Train and validation must have matching class directories")
    return train, val


class EpochOrder:
    def __init__(self, size, seed, offset):
        self.size, self.seed, self.offset = size, seed, offset

    def __len__(self):
        return self.size - self.offset

    def __iter__(self):
        rng = torch.Generator().manual_seed(self.seed)
        order = torch.randperm(self.size, generator=rng)[self.offset:]
        for chunk in order.split(8192):
            yield from chunk.tolist()


def save(path, model, optimizer, settings, epoch, offset, steps, metrics):
    checkpoint = dict(model=model.module.state_dict(), optimizer=optimizer.state_dict(),
                      settings=settings, epoch=epoch, offset=offset, steps=steps, metrics=metrics)
    temp = path.with_suffix('.tmp')
    torch.save(checkpoint, temp)
    os.replace(temp, path)


@torch.inference_mode()
def evaluate(model, loader, *, local_device=None):
    model.eval()
    target_device = model.device if local_device is None else local_device
    count = top1 = top5 = 0
    cross_entropy = 0.
    for x, y in loader:
        y = y.to(target_device)
        if local_device is not None:
            x = x.to(local_device)
        scores = model(x)
        cross_entropy += F.cross_entropy(scores, y, reduction='sum').item()
        matches = scores.topk(min(5, scores.size(1))).indices.eq(y[:, None])
        top1 += matches[:, 0].sum().item()
        top5 += matches.any(dim=1).sum().item()
        count += len(y)
    return dict(val_images=count, val_loss=cross_entropy/count, top1=top1/count, top5=top5/count)


def train_run(args):
    if args.train_dir.resolve() == args.val_dir.resolve():
        raise ValueError("Supply separate training and validation splits")
    path = args.output / 'last.pt'
    if path.exists() != args.resume:
        raise ValueError("Use --resume with an existing last.pt, or a fresh output directory")
    torch.manual_seed(args.seed)
    train, val = splits(args)
    config = read_document(args.config)
    classes = config['model']['kwargs']['num_classes']
    if len(train.classes) != classes:
        raise ValueError(f"Found {len(train.classes)} classes, but the configured classifier has {classes}")
    settings = dict(architecture='resnet50', classes=train.classes, train_dir=str(args.train_dir.resolve()),
                    val_dir=str(args.val_dir.resolve()), train_images=len(train), val_images=len(val),
                    batch=args.batch, epochs=args.epochs, seed=args.seed, lr=args.lr)
    options = dict(batch_size=args.batch, num_workers=args.workers)
    val_loader = DataLoader(val, **options)
    with open_pool(args.config) as model:
        print(json.dumps(dict(nodes=model.nodes, parameters=sum(p.numel() for p in model.parameters()),
                              classes=classes, train_images=len(train), val_images=len(val),
                              initialization='resume' if args.resume else 'random')), flush=True)
        optimizer = torch.optim.SGD(model.parameters(), lr=args.lr, momentum=.9, weight_decay=1e-4)
        epoch = offset = steps = 0
        metrics = [0., 0]
        if args.resume:
            state = torch.load(path, weights_only=True, map_location='cpu')
            if state['settings'] != settings:
                raise ValueError("Checkpoint data, class mapping or training settings differ")
            model.module.load_state_dict(state['model'])
            optimizer.load_state_dict(state['optimizer'])
            epoch, offset, steps, metrics = (state[k] for k in ('epoch', 'offset', 'steps', 'metrics'))
            del state
        while epoch < args.epochs:
            model.train()
            lr = args.lr * (1 + math.cos(math.pi * epoch / args.epochs)) / 2
            for group in optimizer.param_groups:
                group['lr'] = lr
            loader = DataLoader(train, sampler=EpochOrder(len(train), args.seed + epoch, offset), **options)
            started, initial_offset = time.monotonic(), offset
            for x, y in loader:
                y = y.to(model.device)
                optimizer.zero_grad(set_to_none=True)
                scores = model(x)
                loss = F.cross_entropy(scores, y)
                value = loss.item()
                if not math.isfinite(value):
                    raise FloatingPointError(f"Nonfinite loss at step {steps+1}")
                loss.backward()
                optimizer.step()
                steps += 1
                offset += len(y)
                metrics[0] += value * len(y)
                metrics[1] += scores.detach().argmax(1).eq(y).sum().item()
                if steps == 1 or steps % 20 == 0:
                    print(json.dumps(dict(epoch=epoch+1, step=steps, samples=offset, loss=value,
                                          images_per_s=(offset-initial_offset)/(time.monotonic()-started))), flush=True)
                if steps % args.save_every == 0:
                    save(path, model, optimizer, settings, epoch, offset, steps, metrics)
            result = dict(epoch=epoch+1, step=steps, train_loss=metrics[0]/len(train),
                          train_top1=metrics[1]/len(train), **evaluate(model, val_loader))
            print(json.dumps(result), flush=True)
            # Each epoch record and checkpoint can be written again after interruption.
            record = args.output / f'epoch-{epoch+1:03}.json'
            temp = record.with_suffix('.tmp')
            temp.write_text(json.dumps(result, indent=2))
            os.replace(temp, record)
            epoch, offset, metrics = epoch+1, 0, [0., 0]
            save(path, model, optimizer, settings, epoch, offset, steps, metrics)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--train-dir', type=Path, required=True)
    parser.add_argument('--val-dir', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--config', type=Path, default=Path(__file__).with_name('resnet50-10k.toml'))
    parser.add_argument('--batch', type=int, default=64)
    parser.add_argument('--epochs', type=int, default=90)
    parser.add_argument('--lr', type=float)
    parser.add_argument('--seed', type=int, default=197)
    parser.add_argument('--workers', type=int, default=0)
    parser.add_argument('--save-every', type=int, default=500)
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    if min(args.batch, args.epochs, args.save_every) < 1 or args.workers < 0:
        parser.error('batch, epochs and save-every must be positive; workers must be nonnegative')
    if args.lr is None:
        args.lr = .1 * args.batch / 256
    if not math.isfinite(args.lr) or args.lr <= 0:
        parser.error('lr must be finite and positive')
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / '.train.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        train_run(args)


if __name__ == '__main__':
    main()
