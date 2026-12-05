"""One native epoch, with optional Lulouchi placement and a reloadable checkpoint."""
import argparse
from collections import Counter
from contextlib import contextmanager
import json
import math
from pathlib import Path
import socket
import time

import torch
from torch.utils.data import DataLoader

from .workloads import datasets, inputs, native_model, objective, optimization


@contextmanager
def execution(case, model, pool):
    if pool is None:
        yield model, None
    elif case == "fashion":
        from lulouchi import parallelize
        with parallelize(model, pool) as forward:
            yield forward, forward
    else:
        from lulouchi import parallelize_layers
        # Native BatchNorm layers and global pixel reduction see the original batch.
        with parallelize_layers(model, ["classifier.high_classifier"], pool) as receipt:
            yield model, receipt


def evaluate(case, model, loader, device):
    model.eval()
    loss_sum, batches, count, correct = 0., 0, 0, 0
    confusion = torch.zeros(21, 21, dtype=torch.int64)
    with torch.inference_mode():
        for batch in loader:
            x, y = inputs(case, batch, device)
            output = model(x)
            loss_sum += objective(case, output, y).item()
            batches += 1
            count += len(x)
            if case == "fashion":
                correct += (output.argmax(1) == y).sum().item()
            else:
                target = y.cpu().flatten()
                pred = output["out"].argmax(1).cpu().flatten()
                valid = target != 255
                confusion += torch.bincount(21*target[valid]+pred[valid], minlength=441).reshape(21, 21)
    if case == "fashion":
        return dict(images=count, loss=loss_sum/batches, accuracy=correct/count)
    hits = confusion.diag()
    union = confusion.sum(0)+confusion.sum(1)-hits
    return dict(images=count, loss=loss_sum/batches, miou=(hits[union>0]/union[union>0]).mean().item(),
                pixel_accuracy=(hits.sum()/confusion.sum()).item())


def measure(args):
    started = time.perf_counter()
    out = args.out
    out.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(args.seed)
    torch.set_num_threads(2)
    device = torch.device("mps")
    train, val = datasets(args.case, args.data)
    loader = DataLoader(train, batch_size=args.batch, shuffle=args.case=="coco",
                        generator=torch.Generator().manual_seed(args.seed), num_workers=args.workers)
    val_loader = DataLoader(val, batch_size=64 if args.case=="fashion" else 8)
    model = native_model(args.case, args.weights).to(device)
    model.train()
    optimizer, scheduler = optimization(args.case, model, len(loader))
    counts = Counter()
    seen = 0
    with execution(args.case, model, args.pool) as (forward, receipt):
        torch.mps.synchronize()
        train_start = time.perf_counter()
        with (out/"steps.jsonl").open("w", buffering=1) as log:
            for step, batch in enumerate(loader, 1):
                x, y = inputs(args.case, batch, device)
                result = forward(x)
                loss = objective(args.case, result, y)
                if args.case=="coco":
                    optimizer.zero_grad()
                value = loss.item()
                if not math.isfinite(value):
                    raise ValueError(f"Nonfinite native loss at step {step}")
                loss.backward()
                optimizer.step()
                if scheduler is not None:
                    scheduler.step()
                if args.case=="fashion":
                    optimizer.zero_grad()
                    if receipt is not None:
                        counts[receipt.last_shard_sizes] += 1
                seen += len(x)
                log.write(json.dumps(dict(step=step, images=seen, batch=len(x), loss=value))+"\n")
        torch.mps.synchronize()
        train_s = time.perf_counter()-train_start
        members = receipt.nodes if receipt is not None else []
        if args.case=="coco" and receipt is not None:
            counts.update({shape: n for (_, shape), n in receipt.shards.items()})
        if args.pool and (sum(counts.values())!=len(loader) or not any(len(s)>1 for s in counts)):
            raise RuntimeError(f"Missing distributed training calls: {counts}")
    assert seen==len(train)
    checkpoint = dict(model=model.state_dict(), optimizer=optimizer.state_dict(), updates=len(loader),
                      scheduler=scheduler.state_dict() if scheduler is not None else None, images=seen)
    tmp = out/"checkpoint.tmp"
    torch.save(checkpoint,tmp)
    tmp.replace(out/"checkpoint.pt")
    validation = evaluate(args.case, model, val_loader, device)
    result = dict(case=args.case, host=socket.gethostname(), device=str(device), torch=str(torch.__version__),
                  images=seen, updates=len(loader), global_batch=args.batch, seed=args.seed, last_loss=value,
                  train_s=train_s, images_s=seen/train_s, end_to_end_s=time.perf_counter()-started,
                  members=members, actual_shards=[dict(sizes=s,steps=n) for s,n in counts.items()],
                  validation=validation)
    tmp=out/"result.tmp"
    tmp.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    tmp.replace(out/"result.json")
    print(json.dumps(result),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("case",choices=["fashion","coco"])
    p.add_argument("--data",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--weights",type=Path)
    p.add_argument("--pool",type=Path)
    p.add_argument("--batch",type=int)
    p.add_argument("--workers",type=int,default=0)
    p.add_argument("--seed",type=int,default=42)
    args=p.parse_args()
    if args.batch is None:
        args.batch=64 if args.case=="fashion" else 128
    measure(args)
