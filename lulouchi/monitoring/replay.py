"""Read a time slice from a run's recorded resource and training databases."""

from contextlib import closing
import json
import math
import sqlite3
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

from .metrics_log import readonly_connection


PAGE = Path(__file__).resolve().parents[1] / "resource_replay.html"
WINDOW = 180
STAMP = "json_extract(payload,'$.sampled_at')"
TREND_FIELDS = ("online", "error", "name", "last_seen", "memory_total", "physical_free_bytes", "memory_available",
                "cpu_pct", "gpu_pct", "thermal_pressure", "rx_bps", "tx_bps",
                "cpu_watts", "gpu_watts", "ane_watts", "observed_app", "app_cpu_cores", "app_summed_rss_bytes")


def query_time(url):
    values = parse_qs(urlsplit(url).query, keep_blank_values=True, max_num_fields=16).get("at")
    if values is None:
        return None
    if len(values) != 1:
        raise ValueError("Supply one Unix timestamp in seconds.")
    try:
        value = float(values[0])
    except ValueError:
        raise ValueError("Supply a finite Unix timestamp in seconds.") from None
    if not math.isfinite(value):
        raise ValueError("Supply a finite Unix timestamp in seconds.")
    return value


def connect(path):
    db = readonly_connection(path)
    db.row_factory = sqlite3.Row
    return db


def training_at(root, at):
    path = root / "training.sqlite3"
    if not path.is_file():
        return {}
    with closing(connect(path)) as db:
        tail = db.execute("SELECT at FROM records ORDER BY id DESC LIMIT 1").fetchone()
        columns = ("step", "images", "batch_images", "images_s", "loss", "train_loss",
                   "sync_wait_s", "step_s", "shards", "micro")
        projection = ", ".join(f"json_extract(payload,'$.{key}') AS {key}" for key in columns)
        # Stream IDs increase with commit order. Uncommitted updates do not appear in replay.
        step = db.execute(f"SELECT id,at,{projection} FROM records WHERE id=("
                          "SELECT id FROM records WHERE stream IN ('steps','probe-step') AND at<=? "
                          "ORDER BY at DESC,id DESC LIMIT 1)", (at,)).fetchone()
        phase = db.execute("SELECT at, json_extract(payload,'$.phase') AS phase FROM records "
                           "WHERE stream='state' AND at<=? ORDER BY at DESC,id DESC LIMIT 1", (at,)).fetchone()
        ranks = []
        if step:
            fields = dict(samples="count", wait_s="wait_after_delivery_s", loader_wait_s="loader_wait_s",
                          mps_forward_s="mps_forward_s", mps_backward_s="mps_backward_s",
                          driver_bytes="memory.driver_bytes", tensor_bytes="memory.tensor_bytes")
            rank_projection = ", ".join(f"json_extract(r.value,'$.{key}') AS {alias}" for alias,key in fields.items())
            ranks = [dict(row) for row in db.execute(
                f"SELECT r.key AS rank,{rank_projection} FROM records, json_each(payload,'$.ranks') AS r "
                "WHERE records.id=? ORDER BY r.key", (step["id"],))]
    return dict(step=dict(step) if step else None, state=dict(phase) if phase else None, ranks=ranks,
                recorded_until=tail[0] if tail else None)


def app_usage(node, prior):
    """Process RSS can share pages. CPU accounts for PIDs present at both observations."""
    processes = node.get("app_processes")
    if not node.get("online") or not isinstance(processes, dict):
        return
    node["app_summed_rss_bytes"] = sum(p["rss_bytes"] for p in processes.values())
    if (not prior or prior.get("observed_app") != node.get("observed_app")
            or not isinstance(prior.get("app_processes"), dict)):
        return
    mono, prev_mono = node.get("mono"), prior.get("mono")
    if not isinstance(mono, (int, float)) or not isinstance(prev_mono, (int, float)):
        return
    if mono == prev_mono:
        # A peer published another sample while this node's reading remained the same.
        node["app_cpu_cores"] = prior.get("app_cpu_cores")
    elif mono > prev_mono:
        previous = prior["app_processes"]
        total = sum(max(0., processes[pid]["cpu_seconds"] - previous[pid]["cpu_seconds"])
                    for pid in processes.keys() & previous.keys())
        node["app_cpu_cores"] = total / (mono - prev_mono)


def snapshot(root, at=None):
    path = root / "resources.sqlite3"
    view = dict(status="missing", message="This run has no resource archive.", range=dict(start=None,end=None),
                sampled_at=None, nodes=[], summary={}, history=[], events=[], training={})
    if not path.is_file():
        return view
    try:
        with closing(connect(path)) as db:
            db.execute("BEGIN")
            if not db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='records'").fetchone():
                return dict(view, status="empty", message="No resource samples were recorded.")
            first = db.execute(f"SELECT {STAMP} FROM records WHERE stream='resources' ORDER BY {STAMP} LIMIT 1").fetchone()
            if first is None:
                return dict(view, status="empty", message="No resource samples were recorded.")
            start = first[0]
            end = db.execute(f"SELECT {STAMP} FROM records WHERE stream='resources' ORDER BY {STAMP} DESC LIMIT 1").fetchone()[0]
            if start is None:
                return dict(view, status="empty", message="No resource samples were recorded.")
            try:
                training = training_at(root, math.inf if at is None else at)
            except sqlite3.Error:
                training = {"error": "Training metrics could not be read."}
            # The last training update can occur between two resource samples.
            recorded_until = training.get("recorded_until")
            if recorded_until is not None:
                end = max(end, recorded_until)
            view["range"] = dict(start=start, end=end)
            cursor = end if at is None else min(at, end)
            if cursor < start:
                return dict(view, status="before_first", message="The selected time precedes the first recorded sample.")
            rows = db.execute(f"SELECT payload FROM (SELECT id,payload,{STAMP} AS sample FROM records "
                              f"WHERE stream='resources' AND {STAMP}<=? ORDER BY {STAMP} DESC,id DESC LIMIT ?) "
                              "ORDER BY sample,id", (cursor, WINDOW))
            previous = {}
            for row in rows:
                frame = json.loads(row[0])
                current = {str(n.get("id") or n.get("name")): n for n in frame["nodes"]}
                for key, node in current.items():
                    app_usage(node, previous.get(key))
                view["history"].append(dict(t=frame["sampled_at"], nodes={
                    key: {k:n[k] for k in TREND_FIELDS if k in n} for key, n in current.items()}))
                view.update(sampled_at=frame["sampled_at"], summary=frame.get("summary", {}),
                            nodes=frame["nodes"], interval=frame.get("interval"))
                previous = current
            events = db.execute("SELECT payload FROM records WHERE stream='resource-events' "
                                "AND COALESCE(json_extract(payload,'$.t'),at)<=? ORDER BY id DESC LIMIT 25", (cursor,))
            view["events"] = [json.loads(row[0]) for row in events]
            view.update(cursor=cursor, training=training)
    except (sqlite3.Error, KeyError, TypeError, ValueError):
        return dict(view, status="error", message="The resource archive could not be read.")
    return dict(view, status="ready", message="")


def response(root, route, url, mode="auto"):
    """Return the archive page or its API without launching any collectors."""
    if route == "resources":
        return "text/html; charset=utf-8", PAGE.read_bytes()
    view = snapshot(root, query_time(url))
    view["default_mode"] = mode
    state_path = root / "training.sqlite3"
    view["run_phase"] = None
    if state_path.is_file():
        try:
            with closing(connect(state_path)) as db:
                state = db.execute("SELECT json_extract(payload,'$.phase') FROM records WHERE stream='state' "
                                   "ORDER BY id DESC LIMIT 1").fetchone()
                view["run_phase"] = state[0] if state else None
        except sqlite3.Error:
            pass
    return "application/json; charset=utf-8", json.dumps(view, allow_nan=False).encode()
