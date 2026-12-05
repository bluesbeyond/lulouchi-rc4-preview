"""Evaluate the four completed full-epoch checkpoints separately from training timing."""
from lulouchi.core.checkpoint import fingerprint
import math
from pathlib import Path
import socket
import sys
import time
from types import SimpleNamespace

import torch
from torch.utils.data import DataLoader

from examples.resnet50_fixed import model
from examples.resnet50_match import read, report, report_cases, save
from examples.train_resnet50 import evaluate, splits
from lulouchi.awake import prevent_idle_sleep
from lulouchi.resource_probe import thermal_pressure
from lulouchi.train_memory import sample


def validate_checkpoints(root):
    cfg = read(root / "config.json")
    verified = read(root / "verification.json")
    if socket.gethostname() != verified["hosts"]["A"]:
        raise ValueError("Use Studio A for the common validation measurements")
    if cfg.get("clean_between_jobs"):
        from lulouchi.fixed_preflight import wait_for_clean_nodes
        folder = root / "validation-preflight"
        folder.mkdir(exist_ok=True)
        wait_for_clean_nodes(cfg, "A", folder)
    data = Path(cfg["data"])
    train, val = splits(SimpleNamespace(train_dir=data / "train_mini", val_dir=data / "val"))
    if len(train) != 500_000 or len(val) != 100_000 or len(val.classes) != 10_000:
        raise ValueError("Unexpected validation split")
    del train
    torch.set_num_threads(2)
    sample(.70)
    loader = DataLoader(val, batch_size=128, shuffle=False, num_workers=3,
                        persistent_workers=True, prefetch_factor=1)
    net = model().to("mps")
    summary = {}
    status = root / "validation-status.json"
    with prevent_idle_sleep():
        for case in report_cases(root):
            folder = root / "formal" / case
            path = folder / "last.pt"
            destination = folder / "validation.json"
            digest = fingerprint(path)
            previous = read(destination) if destination.is_file() else {}
            if previous.get("checkpoint_sha256") == digest and previous.get("val_images") == len(val):
                summary[case] = previous
                continue
            checkpoint = torch.load(path, map_location="cpu", weights_only=True)
            if checkpoint["offset"] != 500_000 or checkpoint["manifest_sha256"] != cfg["manifest"]:
                raise ValueError(f"Unexpected checkpoint for {case}")
            net.load_state_dict(checkpoint["model"])
            del checkpoint
            save(status, dict(case=case, images=0, total=len(val), complete=False))

            def batches():
                seen = 0
                for x, y in loader:
                    yield x, y
                    last = seen
                    seen += len(y)
                    if seen // 10_000 != last // 10_000:
                        save(status, dict(case=case, images=seen, total=len(val), complete=False))
                        if thermal_pressure() == "critical":
                            raise RuntimeError("Studio A reported critical thermal pressure during validation")

            torch.mps.synchronize()
            start = time.monotonic()
            result = evaluate(net, batches(), local_device="mps")
            torch.mps.synchronize()
            if result["val_images"] != len(val) or not math.isfinite(result["val_loss"]):
                raise ValueError(f"Incomplete validation for {case}")
            result.update(seconds=time.monotonic() - start, checkpoint_sha256=digest, host=socket.gethostname())
            save(destination, result)
            summary[case] = result
            print(f"{case} validation 100000 images, loss {result['val_loss']:.5f}", flush=True)
    save(root / "validation.json", summary)
    report(root)
    save(status, dict(complete=True, images=len(val), total=len(val)))


if __name__ == "__main__":
    validate_checkpoints(Path(sys.argv[1]).resolve())
