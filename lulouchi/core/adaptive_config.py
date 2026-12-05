"""Configuration and control records shared by the trainer and its lightweight supervisor."""
import hashlib
import json
from pathlib import Path
import time

from ..job_files import load, save
from ..pool_config import read_config
from .batch_policy import validate
from .checkpoint import fingerprint

DEFAULTS = dict(checkpoint_steps=32, stable_windows=3, max_retries=3, stop_free=.20,
                shrink_free=.35, grow_free=.50, min_gain=.05)


def settings(path):
    path = Path(path).resolve()
    cfg = {**DEFAULTS, **load(path)}
    validate(cfg)
    if type(cfg.get("require_nominal_thermal", False)) is not bool:
        raise ValueError("require_nominal_thermal must be a boolean")
    recovery = cfg.get("mps_pressure_recovery", False)
    if type(recovery) is not bool:
        raise ValueError("mps_pressure_recovery must be a boolean")
    if recovery:
        threshold = cfg.setdefault("recycle_free", (cfg["stop_free"] + cfg["shrink_free"]) / 2)
        if type(threshold) not in (int, float) or not cfg["stop_free"] < threshold < 1:
            raise ValueError("recycle_free must be a physical free-memory fraction greater than stop_free")
    elif "recycle_free" in cfg:
        raise ValueError("recycle_free requires mps_pressure_recovery")
    files = {}
    for key in ("pool", "workload"):
        cfg[key] = str((path.parent / cfg[key]).resolve(strict=True))
        files[cfg[key]] = fingerprint(cfg[key])
    topology = read_config(cfg["pool"])
    definition = topology.get("model")
    if not definition:
        raise ValueError("Adaptive training requires a pool model factory")
    factory = (Path(cfg["pool"]).parent / definition["file"]).resolve(strict=True)
    files[str(factory)] = fingerprint(factory)
    for value in cfg.get("identity_files", []):
        source = (path.parent / value).resolve(strict=True)
        files[str(source)] = fingerprint(source)
    identity = hashlib.sha256(json.dumps([cfg, files, topology], sort_keys=True).encode()).hexdigest()
    cfg["resource_workers"] = topology["cluster"]["workers"]
    cfg.setdefault("monitoring", topology.get("monitoring", {}))
    return cfg, identity


def write_status(folder, **fields):
    save(folder/"adaptive-status.json", dict(at=time.time(), **fields))


def pause_requested(folder, session):
    if session is None:
        return False
    marker = folder/"adaptive-pause.json"
    return marker.exists() and load(marker).get("session") == session
