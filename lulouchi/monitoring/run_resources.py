"""One passive resource stream per Mac for the lifetime of a training command."""
from contextlib import closing, contextmanager
import json
import math
import os
from pathlib import Path
import selectors
import shlex
import subprocess
import sys
import threading
import time

from ..monitor import CAPS, PROBE, aggregate, with_rates
from ..ssh import ssh_args
from .metrics_log import MetricsLog


def start_probe(key, node, interval):
    args = [node.get("peer", node.get("bind_address", "")), "stream", str(interval)]
    if node.get("observe_app"):
        args.append(node["observe_app"])
    remote = key != "local"
    cmd = ([*ssh_args(node), shlex.join([node["python"], "-u", "-", *args])] if remote else
           [sys.executable, "-u", str(PROBE), *args])
    with PROBE.open("rb") as source:
        return subprocess.Popen(cmd, stdin=source if remote else subprocess.DEVNULL,
                                stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)


class RunRecorder:
    def __init__(self, folder, workers, options):
        self.interval = options.get("interval_seconds", 5)
        if type(self.interval) not in (int, float) or not math.isfinite(self.interval) or self.interval < 1:
            raise ValueError("monitoring.interval_seconds must be finite and at least one second")
        app = options.get("observe_app")
        if app is not None and (not isinstance(app, str) or not app.strip() or "/" in app):
            raise ValueError("monitoring.observe_app must be a macOS bundle name without a path")
        self.nodes = {"local": {"host": "localhost", "peer": workers[0]["host"] if workers else ""}}
        self.nodes.update({f"ssh:{n['host']}": dict(n) for n in workers})
        if app:
            for node in self.nodes.values():
                node["observe_app"] = app
        self.store = MetricsLog(Path(folder) / "resources.sqlite3")
        with closing(self.store.connect()) as db, db:
            db.execute("""CREATE INDEX IF NOT EXISTS resource_time
                          ON records(json_extract(payload,'$.sampled_at'),id) WHERE stream='resources'""")
        self.stop = threading.Event()
        self.latest = {}
        self.raw = {}
        self.errors = {}
        self.states = {}
        self.thread = threading.Thread(target=self.run, daemon=True, name="lulouchi-run-resources")

    def publish(self, write):
        rows = []
        for key, node in self.nodes.items():
            data = self.latest.get(key, {}).copy()
            online = key in self.latest and key not in self.errors
            data.update(id=data.get("id", key), name=node.get("name") or data.get("name", node["host"]),
                        host=node["host"], online=online, role="controller" if key == "local" else "worker",
                        interpreter_source="Prepared training environment" if node.get("prepared") else "Configured interpreter",
                        error=self.errors.get(key))
            rows.append(data)
            if (online or key in self.errors) and self.states.get(key) != online:
                write("resource-events", dict(t=time.time(), name=data["name"],
                      message="Connected" if online else self.errors[key]))
                self.states[key] = online
        write("resources", dict(sampled_at=time.time(), interval=self.interval, nodes=rows, summary=aggregate(rows)))

    def run(self):
        processes, buffers, retry_at, last_rx = {}, {}, {}, {}
        def close_probe(key):
            proc = processes.pop(key)
            select.unregister(proc.stdout)
            proc.stdout.close()
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=1)
                except subprocess.TimeoutExpired:
                    proc.kill()
            proc.wait()

        def disconnected(key, error):
            if key in processes:
                close_probe(key)
            self.raw.pop(key, None)
            self.latest.pop(key, None)
            retry_at[key] = time.monotonic() + max(5, self.interval)
            self.errors[key] = error

        with selectors.DefaultSelector() as select, closing(self.store.connect()) as db:
            db.execute("PRAGMA synchronous=NORMAL")
            def write(stream, record):
                db.execute("INSERT INTO records(stream,at,payload) VALUES(?,?,?)",
                           (stream, time.time(), json.dumps(record, separators=(",", ":"), allow_nan=False)))

            try:
                with db:
                    write("recorder", dict(phase="started", interval=self.interval, at=time.time()))
                while True:
                    changed = False
                    now = time.monotonic()
                    for key, node in self.nodes.items():
                        if key in processes:
                            if now - last_rx[key] > max(12, 3*self.interval):
                                disconnected(key, "Resource sample timed out")
                                changed = True
                        elif now >= retry_at.get(key, 0) and not self.stop.is_set():
                            try:
                                proc = start_probe(key, node, self.interval)
                                processes[key] = proc
                                select.register(proc.stdout, selectors.EVENT_READ, key)
                                buffers[key] = bytearray()
                                last_rx[key] = now
                            except OSError as exc:
                                disconnected(key, str(exc))
                                changed = True
                    for fd, _ in select.select(.2):
                        key = fd.data
                        chunk = os.read(fd.fd, 65536)
                        if not chunk:
                            disconnected(key, "Resource probe exited")
                            changed = True
                            continue
                        buffers[key].extend(chunk)
                        while b"\n" in buffers[key]:
                            line, _, rest = buffers[key].partition(b"\n")
                            buffers[key] = bytearray(rest)
                            changed = True
                            try:
                                raw = json.loads(line)
                                if not isinstance(raw.get("memory_total"), int):
                                    raise ValueError("Resource sample missing physical memory capacity")
                                raw["last_seen"] = time.time()
                                prior = self.raw.get(key, {})
                                if prior.get("id") == raw.get("id") and not raw.get("caps_checked"):
                                    raw = {**{field: prior[field] for field in CAPS if field in prior}, **raw}
                                self.latest[key] = with_rates(raw, prior)
                                self.raw[key] = raw
                                last_rx[key] = time.monotonic()
                                self.errors.pop(key, None)
                            except (TypeError, KeyError, ValueError) as exc:
                                disconnected(key, str(exc))
                                break
                    if changed:
                        with db:
                            self.publish(write)
                    if self.stop.is_set():
                        break
            except Exception as exc:
                print(f"Resource recorder stopped: {exc}", file=sys.stderr, flush=True)
                with db:
                    write("recorder", dict(phase="error", error=str(exc), at=time.time()))
            finally:
                for key in list(processes):
                    close_probe(key)
                with db:
                    write("recorder", dict(phase="stopped", at=time.time()))


@contextmanager
def recording(folder, workers, options=None):
    recorder = RunRecorder(folder, workers, options or {})
    recorder.thread.start()
    try:
        yield
    finally:
        recorder.stop.set()
        recorder.thread.join()
