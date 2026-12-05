"""Read the latest pressure probe attached to a resource pool."""

from contextlib import closing
import hashlib
import json
import math
from pathlib import Path
import sqlite3

from ..job_files import load, save
from ..pool_config import disabled, topology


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
    for key in ("images_s", "root_wait_s", "replicates"):
        value = record.get(key)
        if type(value) in (float, int) and math.isfinite(value) and value >= 0:
            data[key] = value
    origin = record.get("origin")
    if origin in ("seed", "estimated", "refinement"):
        data["origin"] = origin
    return data


def view(config, run=None):
    try:
        if run is None:
            config = Path(config).resolve()
            reference = load(config.parent / ".lulouchi" / config.stem / "latest-probe.json")
            if reference["pool"] != _pool_stamp(config):
                return {"phase": "stale", "candidates": [], "recommendation": None}
            run = reference["run"]
        folder = Path(run).expanduser().resolve()
        log = folder / "training.sqlite3"
        if not log.is_file():
            return {"phase": "pending", "candidates": [], "recommendation": None}
        with closing(sqlite3.connect(log.as_uri() + "?mode=ro", uri=True, timeout=.2)) as db:
            state = db.execute("SELECT at,payload FROM records WHERE stream='state' ORDER BY id DESC LIMIT 1").fetchone()
            if state is None:
                return {"phase": "pending", "candidates": [], "recommendation": None}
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
                    recommendation=recommendation)
    except (OSError, ValueError, KeyError, TypeError, AttributeError, sqlite3.Error):
        return None
