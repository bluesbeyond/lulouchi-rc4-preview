"""Persistent job configuration, explicit loop metrics and a read-only dashboard."""

from functools import lru_cache
import math
import os
from pathlib import Path
import time

from .metrics_log import MetricsLog


@lru_cache(maxsize=8)
def _store(folder):
    return MetricsLog(Path(folder) / "training.sqlite3")


def record_step(*, images, loss, seconds=None, step=None, **metrics):
    """Record a completed update from an ordinary Torch loop when launched with --run-dir."""
    folder = os.environ.get("LULOUCHI_RUN_DIR")
    if not folder:
        return
    if type(images) != int or images < 1 or not math.isfinite(float(loss)):
        raise ValueError("Supply a positive batch count and a finite scalar loss")
    row = dict(
        step=step, batch_images=images, loss=float(loss), step_s=seconds, at=time.time(), metrics=metrics
    )
    if seconds is not None:
        if not math.isfinite(seconds) or seconds <= 0:
            raise ValueError("seconds must be positive")
        row["images_s"] = images / seconds
    _store(folder).append("steps", row)


def view(root):
    from ..train_dashboard import read

    store = MetricsLog(root / "training.sqlite3", read_only=True)

    def last(key):
        rows = store.latest(key, 1)
        return rows[0] if rows else {}

    config = read(root / "session.json", {})
    latest = last("steps") or last("probe-step")
    state = last("state")
    state.update(read(root / "timing.json", {}))
    plan = config.get("plan") or read(root / "selection.json", {}) or {}
    return dict(
        state=state,
        setup=last("setup"),
        plan=plan,
        checkpoint=last("checkpoints"),
        balance=store.latest("balance", 30),
        recovery=store.latest("recovery", 15),
        config={
            k: config[k]
            for k in (
                "mode",
                "names",
                "initial_shards",
                "initial_micro",
                "micro_limits",
                "physical_memory_target",
                "require_shard_probe",
                "loader_workers",
                "seed",
                "manifest",
                "data",
                "workload",
                "model",
                "latency",
            )
            if k in config
        },
        elastic=store.latest("elastic", 40),
        trials=store.latest("trials") or plan.get("shard_probe", {}).get("candidates", []),
        milestones=store.latest("milestones"),
        latest=latest,
        steps=[
            {
                k: r.get(k)
                for k in ("step", "images", "batch_images", "step_s", "images_s", "loss", "train_loss",
                          "sync_wait_s", "shards", "sample_start", "sample_stop", "phase")
            }
            for r in store.latest("steps", 40)
        ],
    )
