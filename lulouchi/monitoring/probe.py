"""Read the latest pressure probe attached to a resource pool."""

from contextlib import closing
import hashlib
import json
import math
from pathlib import Path
import sqlite3

from ..job_files import load, save
from ..pool_config import disabled, read_config, topology


def _pool_stamp(config):
    document, selection, _ = topology(config)
    content = json.dumps([document, sorted(disabled(selection))], sort_keys=True, default=str)
    return hashlib.sha256(content.encode()).hexdigest()


def watch(config, state, run):
    save(state / "latest-probe.json", dict(pool=_pool_stamp(config), run=str(run)))


def _plan(record):
    if not isinstance(record, dict):
        return None
    shards, micro = record.get("shards"), record.get("microbatches")
    if (not isinstance(shards, list) or not isinstance(micro, list) or not shards
            or len(shards) != len(micro) or any(type(value) is not int or value < 1 for value in shards + micro)):
        return None
    data = dict(shards=shards, microbatches=micro, batch=sum(shards))
    for key in ("images_s", "root_wait_s", "replicates", "arrival_gap_s"):
        value = record.get(key)
        if type(value) in (float, int) and math.isfinite(value) and value >= 0:
            data[key] = value
    for key in ("physical_used_fraction", "max_physical_used_fraction"):
        used = record.get(key)
        if (isinstance(used, list) and len(used) == len(shards)
                and all(type(value) in (float, int) and 0 <= value <= 1 for value in used)):
            data[key] = used
    rates = record.get("window_images_s")
    if (isinstance(rates, list) and 1 <= len(rates) <= 3
            and all(type(rate) in (float, int) and math.isfinite(rate) and rate > 0 for rate in rates)):
        data["window_images_s"] = rates
    reason = record.get("selection_reason")
    if reason in ("retained_start", "repeatable_gain", "measured_throughput", "memory_and_arrival",
                  "throughput_outside_target"):
        data["selection_reason"] = reason
    evidence = record.get("shard_probe")
    if isinstance(evidence, dict) and isinstance(evidence.get("splits"), list):
        data["compared_layouts"] = len(evidence["splits"])
        data["timed_out"] = evidence.get("timed_out") is True
    origin = record.get("origin")
    if origin in ("seed", "estimated", "refinement"):
        data["origin"] = origin
    return data


def _configured(config):
    try:
        document = read_config(config, all_workers=True)
        if not all(key in document for key in ("prepare", "workload", "training")):
            return {}
        training = document["training"]
        names = ["local", *(node.get("name") or node["host"] for node in document["cluster"]["workers"])]

        def by_rank(values):
            return [values[name] for name in names] if isinstance(values, dict) else values

        initial = dict(shards=by_rank(training["shards"]), microbatches=by_rank(training["microbatches"]))
        candidates = [initial, *document.get("probe", {}).get("candidates", [])]
        plans = list(filter(None, map(_plan, candidates)))
        return dict(planned=plans, physical_memory_target=training.get("physical_memory_target"))
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return {}


def view(config, run=None):
    configured = _configured(config)
    pending = dict(phase="pending", candidates=[], recommendation=None, **configured)
    try:
        if run is None:
            config = Path(config).resolve()
            reference_path = config.parent / ".lulouchi" / config.stem / "latest-probe.json"
            if not reference_path.is_file():
                return pending if configured else None
            reference = load(reference_path)
            if reference["pool"] != _pool_stamp(config):
                return dict(pending, phase="stale")
            run = reference["run"]
        folder = Path(run).expanduser().resolve()
        log = folder / "training.sqlite3"
        if not log.is_file():
            return pending
        with closing(sqlite3.connect(log.as_uri() + "?mode=ro", uri=True, timeout=.2)) as db:
            state = db.execute("SELECT at,payload FROM records WHERE stream='state' ORDER BY id DESC LIMIT 1").fetchone()
            if state is None:
                return pending
            at, payload = state
            status = json.loads(payload)
            if status.get("action") != "probe":
                return None
            phase = status.get("phase")
            if phase not in ("starting", "running", "complete", "failed"):
                return None
            candidates = [_plan(json.loads(row[0])) for row in db.execute(
                "SELECT payload FROM records WHERE stream='trials' ORDER BY id LIMIT 200"
            )]
        recommendation = _plan(load(folder / "selection.json")) if phase == "complete" else None
        return dict(phase=phase, updated_at=at, candidates=[row for row in candidates if row],
                    recommendation=recommendation, **configured)
    except (OSError, ValueError, KeyError, TypeError, AttributeError, sqlite3.Error):
        return None
