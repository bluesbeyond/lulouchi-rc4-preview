"""Local resource dashboard for a pool of trusted Macs."""
import json
import shlex
import subprocess
import sys
import threading
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote

from .pool_config import allocation, read_config, set_enabled, topology
from .ssh import ssh_args

ROOT = Path(__file__).parent
PROBE = ROOT / "resource_probe.py"
PERIOD = 5
CAPS = ("caps_checked", "training_env_ready", "training_env_error", "mps_checked", "mps_ready",
        "working_set", "torch_version", "mps_error", "ane_present")
POWER = ("cpu_watts", "gpu_watts", "ane_watts")
TEMPERATURE = ("cpu_temp_c", "gpu_temp_c")
TREND = (*POWER, *TEMPERATURE, "thermal_pressure", "memory_total", "memory_available", "cpu_pct", "gpu_pct", "rx_bps", "tx_bps", "online")


def inventory(path):
    config = read_config(path, all_workers=True)
    workers = config["cluster"]["workers"]
    prepared = {}
    if "prepare" in config:
        from .prepare.project import Project
        try:
            prepared = Project(path).record_for("env")["nodes"]
        except (OSError, ValueError, KeyError, TypeError):
            pass
    local = prepared.get("local", {}).get("python")
    nodes = {"local": {"host": "localhost", "python": local or sys.executable,
                       "interpreter_source": "Prepared training environment" if local else "Monitor interpreter"}}
    for entry in workers:
        worker = {"python": "/usr/bin/python3", **entry}
        python = prepared.get(worker.get("name") or worker["host"], {}).get("python")
        if python:
            worker.update(python=python, interpreter_source="Prepared training environment")
        else:
            worker["interpreter_source"] = "Configured interpreter" if "python" in entry else "System Python"
        ssh_args(worker)
        if not worker["python"].startswith("/"):
            raise ValueError("Use an absolute path for the remote Python interpreter")
        nodes["ssh:" + worker["host"]] = dict(worker)
    nodes["local"]["peer"] = workers[0]["host"].split("@")[-1] if workers else ""
    return nodes


def poll(key, node, caps):
    args = [node.get("peer", node.get("bind_address", "")), "caps" if caps else "sample"]
    if key == "local":
        command = [node["python"], str(PROBE), *args]
        payload = None
    else:
        command = [*ssh_args(node), shlex.join([node["python"], "-", *args])]
        payload = PROBE.read_bytes()
    p = subprocess.run(command, input=payload, capture_output=True, timeout=12 if caps else 4)
    if p.returncode:
        lines = p.stderr.decode(errors="replace").strip().splitlines()
        raise RuntimeError(lines[-1][:250] if lines else f"Sampling process exited ({p.returncode})")
    data = json.loads(p.stdout)
    if not data.get("id") or not isinstance(data.get("memory_total"), int):
        raise ValueError("The node returned an incomplete resource sample")
    return data


def with_rates(new, old):
    new = new.copy()
    new.update(cpu_pct=None, rx_bps=None, tx_bps=None)
    if new["id"] != old.get("id") or new["mono"] <= old["mono"]:
        return new
    if new.get("ticks") and old.get("ticks"):
        diff = [a - b for a, b in zip(new["ticks"], old["ticks"])]
        total = sum(diff)
        if min(diff) >= 0 and total > 0:
            new["cpu_pct"] = 100 * (total - diff[2]) / total
    if new.get("iface") and new["iface"] == old.get("iface"):
        for direction in ("rx", "tx"):
            key = direction + "_bytes"
            if key in new and key in old and new[key] >= old[key]:
                new[direction + "_bps"] = 8 * (new[key] - old[key]) / (new["mono"] - old["mono"])
    return new


def aggregate(nodes):
    fresh = [r for r in nodes if r["online"]]
    s = {"online": len(fresh), "configured": len(nodes)}
    for k in ("cpu_cores", "gpu_cores", "memory_total", "memory_available"):
        values = [r[k] for r in fresh if r.get(k) is not None]
        s[k] = sum(values) if values else None
    s["memory_reporting"] = sum(r.get("memory_available") is not None for r in fresh)
    for k, weight in (("gpu", "gpu_cores"), ("cpu", "logical_cores")):
        rows = [r for r in fresh if r.get(k + "_pct") is not None and r.get(weight)]
        s[k + "_reporting"] = len(rows)
        s[k + "_pct"] = (sum(r[k + "_pct"] * r[weight] for r in rows) /
                          sum(r[weight] for r in rows)) if rows else None
    for key in POWER:
        readings = [r[key] for r in fresh if r.get(key) is not None]
        s[key] = sum(readings) if readings else None
        s[key + "_reporting"] = len(readings)
    s["ane_present_nodes"] = sum(r.get("ane_present") is True for r in fresh)
    s["temp_reporting"] = sum(any(r.get(k) is not None for k in TEMPERATURE) for r in fresh)
    for key in TEMPERATURE:
        readings = [r for r in fresh if r.get(key) is not None]
        hottest = max(readings, key=lambda r: r[key], default=None)
        s[key] = hottest[key] if hottest else None
        s[key + "_node"] = hottest.get("name") if hottest else None
        s[key + "_reporting"] = len(readings)
    return s


class ResourceProfiler:
    """Periodically collect and aggregate resource use on the configured Macs."""

    def __init__(self, path, store=None):
        self.store = store
        self.path = Path(path)
        self.config = {}
        self.rows = {}
        self.jobs = {}
        self.error = None
        self.history = deque(store.latest("resource-history") if store else [],maxlen=180)
        self.events = deque(reversed(store.latest("resource-events",50)) if store else [],maxlen=50)
        self.states = {}
        self.lock = threading.Lock()
        self.stop = threading.Event()
        self.latest = {}
        self.publish(True)
        self.thread = threading.Thread(target=self.run, daemon=True)

    def reload(self):
        try:
            config = inventory(self.path)
        except (OSError, ValueError, KeyError, TypeError, AttributeError) as e:
            self.error = str(e)
            return
        self.error = None
        for key in tuple(self.rows):
            if self.config.get(key) != config.get(key):
                self.rows.pop(key)
                if future := self.jobs.pop(key, None):
                    future.cancel()
        self.config = config
        for key in config:
            self.rows.setdefault(key, {})

    def accept(self, key, future):
        row = self.rows[key]
        try:
            raw = future.result()
            prev = row.get("raw", {})
            fresh = time.monotonic() - row.get("seen_mono", float("-inf")) < 3 * PERIOD
            data = with_rates(raw, prev if fresh else {})
            if fresh and raw["id"] == prev.get("id"):
                for k in CAPS:
                    if k not in data and k in prev:
                        data[k] = prev[k]
            row.update(raw=data, error=None, seen=time.time(), seen_mono=time.monotonic())
        except (OSError, RuntimeError, ValueError, subprocess.SubprocessError) as e:
            row["error"] = str(e)[:250]

    def publish(self, history_point):
        now, mono = time.time(), time.monotonic()
        groups = {}
        for key, node in self.config.items():
            row = self.rows[key]
            raw = row.get("raw", {})
            ident = raw.get("id", key)
            online = mono - row.get("seen_mono", float("-inf")) < 3 * PERIOD
            data = {k: v for k, v in raw.items() if k not in ("mono", "ticks", "rx_bytes", "tx_bytes")}
            data.update(id=ident, name=node.get("name") or raw.get("name") or node["host"],
                        host=node["host"], online=online, last_seen=row.get("seen"), error=row.get("error"),
                        interpreter_source=node.get("interpreter_source"),
                        role="controller" if key == "local" else "worker")
            stamp = data.get("power_sample_at")
            if stamp is not None and not -2 <= now - stamp < 15:
                for field in (*POWER, "power_source", "power_window_s", "power_sample_at"):
                    data.pop(field, None)
            groups.setdefault(ident, []).append(data)
        nodes = []
        for ident, aliases in groups.items():
            row = max(aliases, key=lambda r: (r["last_seen"] or 0)).copy()
            row["addresses"] = [a["host"] for a in aliases]
            if any(a["role"] == "controller" for a in aliases):
                row["role"] = "controller"
            nodes.append(row)
        previous_event = self.events[0] if self.events else None
        states = {r["id"]: (r["name"], r["online"]) for r in nodes}
        for ident, (name, online) in states.items():
            if online != self.states.get(ident, (None, False))[1]:
                self.events.appendleft({"t": now, "name": name, "message": "Online" if online else "Sampling timed out"})
        for ident, (name, online) in self.states.items():
            if online and ident not in states:
                self.events.appendleft({"t": now, "name": name, "message": "Removed from the pool"})
        self.states = states
        summary = aggregate(nodes)
        # Keep a missing point when a node drops out, so trend lines do not bridge outages.
        if history_point and nodes:
            self.history.append({"t": now, "summary": summary, "nodes": {
                r["id"]: {k: r.get(k) if r["online"] or k == "online" else None for k in TREND}
                for r in nodes}})
        view = {"sampled_at": now, "interval": PERIOD, "error": self.error, "summary": summary,
                "nodes": nodes, "history": list(self.history), "events": list(self.events)}
        if self.store:
            new_events=[]
            for event in self.events:
                if event is previous_event:
                    break
                new_events.append(event)
            for event in reversed(new_events):
                self.store.append("resource-events",event)
            if history_point and nodes:
                self.store.append("resource-history",self.history[-1])
                self.store.append("resources",dict(sampled_at=now,summary=summary,nodes=nodes))
        with self.lock:
            self.latest = view

    def run(self):
        next_poll = 0
        with ThreadPoolExecutor(max_workers=8, thread_name_prefix="mac-probe") as executor:
            while not self.stop.is_set():
                due = time.monotonic() >= next_poll
                if due:
                    self.reload()
                changed = False
                for key, f in list(self.jobs.items()):
                    if f.done():
                        self.accept(key, f)
                        del self.jobs[key]
                        changed = True
                if due:
                    for key, node in self.config.items():
                        if key not in self.jobs:
                            seen = self.rows[key].get("seen_mono", float("-inf"))
                            needs_caps = not self.rows[key].get("raw", {}).get("caps_checked")
                            self.jobs[key] = executor.submit(poll, key, node, needs_caps or time.monotonic() - seen >= 3 * PERIOD)
                    next_poll = time.monotonic() + PERIOD
                if changed or due:
                    self.publish(due)
                self.stop.wait(0.2)


Sampler = ResourceProfiler  # Compatibility with 0.5 callers.


def serve(config, port, database=None, *, training_ui=None, probe_run_dir=None):
    from .monitoring.metrics_log import MetricsLog
    from .monitoring.probe import view as probe_view
    path = Path(config).expanduser().resolve()
    store = MetricsLog(database or path.parent/".lulouchi"/path.stem/"resources.sqlite3")
    profiler = ResourceProfiler(config,store)

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            launch = self.path == "/api/jobs" and training_ui is not None
            if self.path != "/api/allocation" and not launch:
                self.send_error(404)
                return
            # Allocation changes are local browser actions, scoped to configured names.
            allowed={f"http://127.0.0.1:{self.server.server_port}",f"http://localhost:{self.server.server_port}"}
            if self.headers.get("Origin") not in allowed or self.headers.get_content_type()!="application/json":
                self.send_error(403)
                return
            try:
                length=int(self.headers.get("Content-Length",0))
                if not 0<length<=8192:raise ValueError("Invalid request length")
                payload=json.loads(self.rfile.read(length))
                if launch:
                    result = {"id": training_ui.start(payload["task"])}
                else:
                    result = set_enabled(config, payload["name"], payload["enabled"])
            except BlockingIOError:
                self.send_error(409, "A training job is already running")
                return
            except (ValueError,KeyError,OSError,TypeError) as exc:
                self.send_error(400,str(exc))
                return
            body=json.dumps(result).encode()
            self.send_response(201 if launch else 200)
            self.send_header("Content-Type","application/json")
            self.send_header("Content-Length",str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            route = self.path.partition("?")[0]
            if route == "/api/resources":
                with profiler.lock:
                    view = profiler.latest
                data = json.dumps(view, ensure_ascii=False, allow_nan=False).encode()
                content_type = "application/json; charset=utf-8"
            elif route == "/api/probe":
                data = json.dumps(probe_view(path, probe_run_dir), allow_nan=False).encode()
                content_type = "application/json; charset=utf-8"
            elif route == "/api/allocation":
                try:
                    data=json.dumps(allocation(config)).encode()
                except (ValueError,KeyError,OSError) as exc:
                    self.send_error(400,str(exc))
                    return
                content_type="application/json"
            elif route == "/api/resources/history":
                data = json.dumps(store.latest("resources"),allow_nan=False).encode()
                content_type = "application/json; charset=utf-8"
            elif training_ui and route == "/api/jobs":
                data = json.dumps(training_ui.jobs(), ensure_ascii=False).encode()
                content_type = "application/json; charset=utf-8"
            elif training_ui and route.startswith("/jobs/"):
                name, separator, page = route[len("/jobs/"):].partition("/")
                name = unquote(name)
                try:
                    if not separator:
                        raise FileNotFoundError
                    if page in ("", "training"):
                        training_ui.paths(name)
                        data = (ROOT / "managed_dashboard.html").read_bytes()
                        content_type = "text/html; charset=utf-8"
                    elif page == "api/training":
                        data = json.dumps(training_ui.detail(name), allow_nan=False).encode()
                        content_type = "application/json"
                    elif page in ("resources", "api/resources"):
                        from .monitoring import replay
                        folder, _ = training_ui.paths(name)
                        try:
                            content_type, data = replay.response(folder, page, self.path)
                        except ValueError as exc:
                            return self.send_error(400, str(exc))
                    elif page == "console":
                        data = training_ui.console(name)
                        content_type = "text/plain; charset=utf-8"
                    else:
                        raise FileNotFoundError
                except (FileNotFoundError, ValueError):
                    self.send_error(404)
                    return
            elif route in ("/", "/resources"):
                page = "training_ui.html" if training_ui and route == "/" else "dashboard.html"
                data = (ROOT / page).read_bytes()
                content_type = "text/html; charset=utf-8"
            else:
                self.send_error(404)
                return
            self.send_response(200)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            try:
                self.wfile.write(data)
            except (BrokenPipeError, ConnectionResetError):
                pass

        def log_message(self, *args):
            pass

    with ThreadingHTTPServer(("127.0.0.1", port), Handler) as server:
        def discover_members():
            while not profiler.stop.is_set():
                try:
                    _, _, discovery = topology(config)
                    if discovery is not None:
                        discovery.scan()
                except (OSError, ValueError, KeyError, subprocess.SubprocessError) as exc:
                    print(f"Resource discovery: {exc}", file=sys.stderr, flush=True)
                profiler.stop.wait(PERIOD)

        discovery_thread = threading.Thread(target=discover_members, daemon=True)
        discovery_thread.start()
        profiler.thread.start()
        print(f"Lulouchi {'training UI' if training_ui else 'monitor'}: http://127.0.0.1:{server.server_port}", flush=True)
        try:
            server.serve_forever()
        finally:
            profiler.stop.set()
            profiler.thread.join()
