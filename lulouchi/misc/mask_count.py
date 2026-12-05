"""Qualify mask reductions at setup. Exact label counts stay on the CPU."""
import fcntl
import hashlib
import json
import os
import platform
import sys
import tempfile
from pathlib import Path


def exact_count(mask, ignore):
    """Count labels from the CPU view; bound temporary storage to one image."""
    import numpy as np

    if mask.device.type != "cpu":
        raise ValueError("Count the CPU mask before moving the batch to the accelerator")
    array = mask.detach().numpy()
    if array.ndim == 2:
        return int(np.count_nonzero(array != ignore))
    if array.ndim != 3:
        raise ValueError("Expected a mask of shape H,W or N,H,W")
    return sum(int(np.count_nonzero(image != ignore)) for image in array)


def verify():
    import torch

    policy = "cpu_exact"
    if not torch.backends.mps.is_available():
        return dict(status="mps_unavailable", policy=policy)
    # This odd count cannot be represented as float32. No training data are read.
    mask = torch.zeros((337, 224, 224), dtype=torch.uint8)
    mask[0, 0, 0] = 255
    expected = exact_count(mask, 255)
    assert expected == mask.numel() - 1
    try:
        valid = mask.to("mps").ne(255)
        observed = [int(valid.sum().item()) for _ in range(3)]
    except (RuntimeError, NotImplementedError) as exc:
        return dict(status="probe_error", policy=policy, reason=str(exc))
    return dict(status="matched_fixture" if all(x == expected for x in observed) else "mismatch",
                expected=expected, observed=observed, policy=policy)


def qualify(directory):
    import torch
    from lulouchi import __version__

    root = Path(directory)
    root.mkdir(parents=True, exist_ok=True)
    identity = dict(schema=1, host=platform.node(), machine=platform.machine(), os=platform.release(),
                    python=sys.version, torch=str(torch.__version__), framework=__version__,
                    mps=torch.backends.mps.is_available())
    key = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    target = root / (key + ".json")
    with (root / (key + ".lock")).open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if target.exists():
            cached = json.loads(target.read_text())
            if cached["identity"] == identity and cached["policy"] == "cpu_exact":
                return cached
        receipt = dict(identity=identity, **verify())
        with tempfile.NamedTemporaryFile(mode="w", dir=root, delete=False) as f:
            json.dump(receipt, f)
            f.write("\n")
        os.replace(f.name, target)
    return receipt


if __name__ == "__main__":
    print(json.dumps(qualify(sys.argv[1])))
