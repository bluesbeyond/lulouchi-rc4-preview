"""Run the original DETR-R50 training loop with optional Lulouchi operator placement."""
import argparse
from collections import Counter
from contextlib import contextmanager, nullcontext
import hashlib
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import time

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

REVISION = "29901c51d7fe8712168b8d0d64351170bc0f83e0"


def parse():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--upstream", required=True, type=Path)
    cli.add_argument("--data", required=True, type=Path)
    cli.add_argument("--out", required=True, type=Path)
    cli.add_argument("--pool", type=Path)
    cli.add_argument("--placement", choices=["projection", "backbone"], default="projection")
    cli.add_argument("--batch", type=int, default=2)
    cli.add_argument("--include-tail", action="store_true", help="Keep the final partial training batch")
    cli.add_argument("--steps", type=int, help="Limit updates for an integration check")
    cli.add_argument("--timing-warmup", type=int, help="Run a timed update window after this many warmups")
    cli.add_argument("--seed", type=int, default=42)
    return cli.parse_args()


@contextmanager
def place_backbone(model, pool):
    import cloudpickle
    from lulouchi import parallelize
    from models import backbone

    # Send the original FrozenBatchNorm class with the module, including its native forward.
    parent = model.backbone[0]
    original = parent.body
    was_registered = backbone.__name__ in cloudpickle.list_registry_pickle_by_value()
    if not was_registered:
        cloudpickle.register_pickle_by_value(backbone)
    try:
        session = parallelize(original, pool)
    finally:
        if not was_registered:
            cloudpickle.unregister_pickle_by_value(backbone)
    with session:
        calls = Counter()
        def record(module, inputs, output):
            calls[("backbone.0.body", tuple(module.last_shard_sizes))] += 1
        handle = session.register_forward_hook(record)
        parent.body = session
        try:
            from types import SimpleNamespace
            yield SimpleNamespace(shards=calls, nodes={"backbone.0.body": session.nodes})
        finally:
            parent.body = original
            handle.remove()


def run(options):
    repo = options.upstream.resolve()
    revision = subprocess.check_output(["git", "-C", repo, "rev-parse", "HEAD"], text=True).strip()
    if revision != REVISION or subprocess.check_output(["git", "-C", repo, "diff", "HEAD", "--name-only"]):
        raise ValueError("Use an unmodified checkout of DETR at " + REVISION)
    sys.path.insert(0, str(repo))
    from main import get_args_parser
    from datasets import build_dataset, get_coco_api_from_dataset
    from engine import evaluate, train_one_epoch
    from models import build_model
    from util.misc import collate_fn

    if not torch.backends.mps.is_available():
        raise RuntimeError("An MPS device is required")
    if options.batch <= 0 or (options.steps is not None and options.steps <= 0):
        raise ValueError("Batch and update count must be positive")
    if options.pool and options.batch < 2:
        raise ValueError("A two-Mac placement requires at least two images in the batch")
    args = get_args_parser().parse_args(["--device", "mps", "--coco_path", str(options.data)])
    device = torch.device(args.device)
    torch.set_num_threads(2)
    torch.manual_seed(options.seed)
    np.random.seed(options.seed)
    random.seed(options.seed)
    out = options.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    t0 = time.monotonic()
    model, criterion, postprocessors = build_model(args)
    model.to(device)
    groups = [
        {"params": [p for name, p in model.named_parameters() if p.requires_grad and "backbone" not in name]},
        {"params": [p for name, p in model.named_parameters() if p.requires_grad and "backbone" in name],
         "lr": args.lr_backbone},
    ]
    optimizer = torch.optim.AdamW(groups, lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, args.lr_drop)
    train = build_dataset(image_set="train", args=args)
    order = torch.randperm(len(train), generator=torch.Generator().manual_seed(options.seed)).tolist()
    if options.steps:
        if options.steps * options.batch > len(order):
            raise ValueError("Requested integration check exceeds one epoch")
        order = order[:options.steps * options.batch]
    elif not options.include_tail:
        # The upstream BatchSampler uses drop_last=True for training.
        order = order[:len(order) // options.batch * options.batch]
    if not order:
        raise ValueError("The training order has no complete batch")
    loader = DataLoader(Subset(train, order), batch_size=options.batch, collate_fn=collate_fn, num_workers=0)
    initial = hashlib.sha256()
    for tensor in model.state_dict().values():
        initial.update(tensor.detach().cpu().contiguous().numpy().tobytes())

    warmup = options.timing_warmup
    if warmup is not None and (not options.steps or not 0 < warmup < options.steps):
        raise ValueError("A timed window requires a positive warmup shorter than --steps")
    placement = nullcontext()
    if options.pool:
        from lulouchi import parallelize_layers
        placement = (place_backbone(model, options.pool) if options.placement == "backbone" else
                     parallelize_layers(model, ["input_proj"], options.pool))
    projection_before = model.input_proj.weight.detach().cpu().clone() if options.steps else None
    trace = []
    handles = []
    if options.steps and warmup is None:
        # Inspection is limited to integration runs. Loss values remain in their native computation graph.
        matches = []
        def record_match(module, args, result):
            matches.append([[a.tolist(), b.tolist()] for a, b in result])
        def record_loss(module, args, result):
            outputs, targets = args
            trace.append(dict(ids=[int(t["image_id"].item()) for t in targets],
                              boxes=[len(t["boxes"]) for t in targets], matches=matches.copy(),
                              target_labels=[t["labels"].tolist() for t in targets],
                              target_boxes=[t["boxes"].tolist() for t in targets],
                              logits=list(outputs["pred_logits"].shape), boxes_shape=list(outputs["pred_boxes"].shape),
                              raw={k: float(v.detach()) for k, v in result.items() if k in criterion.weight_dict}))
            matches.clear()
        handles += [criterion.matcher.register_forward_hook(record_match), criterion.register_forward_hook(record_loss)]
    with placement as distributed:
        random.seed(options.seed)
        np.random.seed(options.seed)
        torch.manual_seed(options.seed)
        torch.mps.synchronize()
        tick = time.monotonic()
        boundaries = []
        if warmup is not None:
            def end_update(*_):
                torch.mps.synchronize()
                boundaries.append(time.monotonic())
            handles.append(optimizer.register_step_post_hook(end_update))
        stats = train_one_epoch(model, criterion, loader, optimizer, device, 0, args.clip_max_norm)
        torch.mps.synchronize()
        train_s = time.monotonic() - tick
        calls = [] if distributed is None else [
            dict(layer=layer, shards=list(shards), forwards=count)
            for (layer, shards), count in distributed.shards.items()]
        nodes = {} if distributed is None else distributed.nodes
        if options.pool and sum(r["forwards"] for r in calls if len(r["shards"]) == 2) != sum(min(options.batch,len(order)-i) >= 2 for i in range(0,len(order),options.batch)):
            raise RuntimeError("Missing two-node training calls")
    for handle in handles:
        handle.remove()
    if trace and [i for row in trace for i in row["ids"]] != [train.ids[i] for i in order]:
        raise RuntimeError("Actual training IDs disagree with the requested sample order")
    if not options.steps:
        scheduler.step()
    window = None
    if warmup is None:
        torch.save(dict(model=model.state_dict(), optimizer=optimizer.state_dict(), scheduler=scheduler.state_dict(),
                        updates=len(loader), images=len(order)), out / "checkpoint.pt")
    else:
        if len(boundaries) != options.steps:
            raise RuntimeError("Actual optimizer update count differs from the timing plan")
        seconds = boundaries[-1] - boundaries[warmup-1]
        window = dict(warmup=warmup, measured_updates=len(boundaries)-warmup, seconds=seconds,
                      images_s=(len(order)-warmup*options.batch)/seconds)
    metrics = None
    if not options.steps:
        val = build_dataset(image_set="val", args=args)
        metrics, _ = evaluate(model, criterion, postprocessors,
                              DataLoader(val, batch_size=options.batch, collate_fn=collate_fn),
                              get_coco_api_from_dataset(val), device, str(out))
    projection_delta = None
    if projection_before is not None:
        projection_delta = float((model.input_proj.weight.detach().cpu() - projection_before).norm())
        if not np.isfinite(projection_delta) or projection_delta <= 0:
            raise RuntimeError("No finite parameter update measured at the pooled projection")
    result = dict(timed_window=window, projection_update_norm=projection_delta, revision=revision, seed=options.seed, device=str(device), torch=str(torch.__version__),
                  fallback_env=os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK", "0"), initial_sha256=initial.hexdigest(),
                  scope="integration" if options.steps else "full_epoch", registered_images=len(train), include_tail=options.include_tail,
                  images=len(order), updates=len(loader), train_s=train_s, end_to_end_s=time.monotonic()-t0,
                  metrics=stats, validation=metrics, calls=calls, nodes=nodes, trace=trace)
    (out / "result.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(f"Saved {len(loader)} optimizer updates for {len(order)} images in {out}", flush=True)


if __name__ == "__main__":
    run(parse())
