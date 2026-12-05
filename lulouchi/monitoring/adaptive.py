"""Read adaptive progress without taking ownership of the run or loading model tensors."""
from contextlib import closing
import fcntl
import json
from pathlib import Path
import sqlite3


def read_record(path):
    try:
        value = json.loads(path.read_bytes())
        return value if isinstance(value, dict) else {}
    except (OSError, ValueError):
        return {}


def has_writer(folder):
    try:
        with (folder / "adaptive.lock").open("rb") as lease:
            try:
                fcntl.flock(lease, fcntl.LOCK_SH | fcntl.LOCK_NB)
            except BlockingIOError:
                return True
    except FileNotFoundError:
        pass
    return False


def recent_events(folder):
    path = folder / "adaptive-events.jsonl"
    if not path.exists():
        return []
    with path.open("rb") as stream:
        end = stream.seek(0, 2)
        stream.seek(max(0, end - 65536))
        if stream.tell():
            stream.readline()
        rows = []
        for line in stream:
            if line.endswith(b"\n"):
                try:
                    rows.append(json.loads(line))
                except ValueError:
                    continue
    return rows[-12:]


def view(root):
    root = Path(root).resolve()
    tag = read_record(root / "adaptive-identity.json")
    if not tag:
        raise ValueError("This directory has no adaptive run identity")
    state = read_record(root / "adaptive-status.json")
    owns_run = has_writer(root)
    phase = state.get("phase", "starting")
    if not owns_run and phase in {"starting", "running", "recovering", "checkpoint_fallback"}:
        phase = "interrupted"
    cfg = tag.get("settings", {})
    events = recent_events(root)
    rows = []
    journal_error = None
    db_path = root / "adaptive-steps.sqlite3"
    if db_path.exists():
        try:
            with closing(sqlite3.connect(db_path.as_uri() + "?mode=ro", uri=True, timeout=0.5)) as db:
                query = "SELECT record FROM steps ORDER BY step DESC LIMIT 40"
                rows = [json.loads(row[0]) for row in db.execute(query)]
        except (sqlite3.DatabaseError, ValueError) as exc:
            journal_error = str(exc)
    steps = []
    for row in rows:
        try:
            seconds, batch = row["seconds"], row["effective_batch"]
            steps.append(dict(step=row["step"], images=row["stop"], batch_images=batch, physical_batch=row["physical_batch"],
                              images_s=batch / seconds if seconds > 0 else None, step_s=seconds, loss=row["loss"]))
        except (TypeError, KeyError) as exc:
            journal_error = f"Invalid step entry: {exc}"
    latest = steps[0] if steps else {}
    # The manifest is a publication receipt. Byte verification belongs to the exclusive resume path.
    manifests = (read_record(root / name) for name in ("checkpoints.json", "checkpoints.mirror.json"))
    checkpoint = next((m["generations"][0] for m in manifests
                       if m.get("identity") == tag["identity"] and isinstance(m.get("generations"), list)
                       and m["generations"] and isinstance(m["generations"][0], dict)), {})
    cursor, step = checkpoint.get("cursor"), checkpoint.get("step")
    if phase in {"failed", "recovery_exhausted", "interrupted", "paused"} and state.get("phase") == phase:
        cursor, step = state.get("cursor"), state.get("step")
    adaptive = dict(writer_active=owns_run, cursor=cursor, step=step, physical_batch=state.get("next_batch"),
                    global_batch=cfg.get("global_batch"), candidates=cfg.get("batch_sizes"),
                    total_samples=cfg["epochs"] * cfg["samples_per_epoch"] if "epochs" in cfg else None,
                    decision=state.get("decision"), reason=state.get("reason"),
                    journal_error=journal_error, events=events)
    if cfg.get("mps_pressure_recovery"):
        adaptive.update(mps_pressure_recovery=True, recycle_free=cfg["recycle_free"])
    return dict(state=dict(state, phase=phase, action="adaptive", error=state.get("reason")), adaptive=adaptive,
                steps=list(reversed(steps)), latest=latest, trials=[], milestones=[], elastic=[],
                config=dict(mode="adaptive", seed=cfg.get("seed")), setup={}, plan={})
