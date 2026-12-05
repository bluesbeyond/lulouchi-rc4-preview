"""Re-estimate tracked BatchNorm buffers on one node from an explicit training subset."""
import argparse
from lulouchi.core.checkpoint import fingerprint
import json
from pathlib import Path
import time

import torch
from torch import nn


@torch.no_grad()
def calibrate(model, batches, forward):
    """Use minibatch BN in the forward pass and pool channel moments across the stream."""
    layers = {layer: name for name, layer in model.named_modules()
              if isinstance(layer, (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d))
              and layer.track_running_stats}
    if not layers:
        raise ValueError("Model has no tracked BatchNorm layers")
    modes = {layer: layer.training for layer in model.modules()}
    moments = {}
    handles = []

    def collect(layer, inputs):
        x = inputs[0].detach()
        n = x.numel() // x.size(1)
        if n < 2:
            raise ValueError(f"{layers[layer]} needs at least two elements per channel per call")
        axes = (0, *range(2, x.ndim))
        var, mean = torch.var_mean(x if x.dtype == torch.float64 else x.float(), dim=axes, unbiased=False)
        mean = mean.cpu().double()
        m2 = var.cpu().double() * n
        if layer not in moments:
            moments[layer] = (n, mean, m2, 1)
            return
        count, previous, previous_m2, calls = moments[layer]
        delta = mean - previous
        total = count + n
        moments[layer] = (total, previous + delta * (n / total),
                          previous_m2 + m2 + delta.square() * (count * n / total), calls + 1)

    try:
        model.eval()
        for layer in layers:
            layer.training = True
            layer.track_running_stats = False
            handles.append(layer.register_forward_pre_hook(collect))
        for batch in batches:
            forward(model, batch)
    finally:
        for handle in handles:
            handle.remove()
        for layer in layers:
            layer.track_running_stats = True
        for layer, mode in modes.items():
            layer.training = mode
    if missing := layers.keys() - moments.keys():
        raise ValueError(f"Calibration samples did not reach BatchNorm layers: {[layers[m] for m in missing]}")
    for count, mean, m2, calls in moments.values():
        if not (torch.isfinite(mean).all() and torch.isfinite(m2).all()):
            raise ValueError("Non-finite calibration moments")
    for layer, (count, mean, m2, calls) in moments.items():
        layer.running_mean.copy_(mean.to(layer.running_mean.dtype))
        layer.running_var.copy_((m2 / (count - 1)).to(layer.running_var.dtype))
        layer.num_batches_tracked.fill_(calls)
    return {layers[layer]: dict(elements_per_channel=n, calls=calls)
            for layer, (n, _, _, calls) in moments.items()}


def main():
    from torchvision.datasets import ImageFolder
    from torchvision.models import resnet50
    from torchvision.transforms import CenterCrop, Compose, Normalize, Resize, ToTensor
    from torch.utils.data import DataLoader, Subset
    from examples.train_resnet50 import evaluate

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("train", type=Path)
    p.add_argument("val", type=Path)
    p.add_argument("output", type=Path, help="a new result directory")
    p.add_argument("--train-count", type=int, default=256)
    p.add_argument("--val-count", type=int, default=256)
    p.add_argument("--micro", type=int, default=8)
    p.add_argument("--seed", type=int, default=197)
    p.add_argument("--device", choices=["cpu", "mps"], default="mps")
    args = p.parse_args()
    if args.train.resolve() == args.val.resolve():
        p.error("provide separate train and validation roots")
    transform = Compose([Resize(256), CenterCrop(224), ToTensor(),
                         Normalize([.485, .456, .406], [.229, .224, .225])])
    train, val = (ImageFolder(path, transform) for path in (args.train, args.val))
    if train.class_to_idx != val.class_to_idx or args.micro < 1:
        p.error("use matching class indices and a positive microbatch")
    data = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    model = resnet50(weights=None, num_classes=len(train.classes))
    model.load_state_dict(data["model"])
    del data
    model.to(args.device)
    subsets = {}
    def loader(samples, count, key):
        if not 1 <= count <= len(samples):
            p.error(f"{key} subset size is out of range")
        indices = torch.randperm(len(samples), generator=torch.Generator().manual_seed(args.seed))[:count]
        # Record the selected inputs themselves for inspection and replay.
        subsets[key] = [Path(samples.samples[i][0]).relative_to(samples.root).as_posix() for i in indices.tolist()]
        return DataLoader(Subset(samples, indices.tolist()), batch_size=args.micro, shuffle=False)

    calibration = loader(train, args.train_count, "train")
    validation = loader(val, args.val_count, "val")
    args.output.mkdir(parents=True, exist_ok=False)
    before = evaluate(model, validation, local_device=args.device)
    start = time.monotonic()
    layers = calibrate(model, calibration, lambda net, batch: net(batch[0].to(args.device)))
    if args.device == "mps":
        torch.mps.synchronize()
    seconds = time.monotonic() - start
    after = evaluate(model, validation, local_device=args.device)
    src = args.checkpoint
    digest = fingerprint(src)
    result = dict(checkpoint_sha256=digest, device=args.device, seed=args.seed, micro=args.micro,
                  subset=subsets, before=before, after=after, calibration_seconds=seconds, layers=layers)
    torch.save({"model": model.cpu().state_dict()}, args.output / "calibrated.pt")
    (args.output / "report.json").write_text(json.dumps(result, indent=2)+"\n")
    print(json.dumps(dict(before=before, after=after, seconds=seconds)))


if __name__ == "__main__":
    main()
