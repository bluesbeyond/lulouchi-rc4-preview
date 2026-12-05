"""Persistent resource membership on one Thunderbolt bridge."""
from concurrent.futures import ThreadPoolExecutor
import fcntl
import json
from pathlib import Path
import re
import shlex
import subprocess
import time

from ..discovery import bridge_neighbors
from ..job_files import load, save
from ..ssh import ssh_args
from .discovery_probe import machine_id

PERIOD = 30
PROBE = Path(__file__).with_name("discovery_probe.py")


def inspect_group(options, cache):
    for node in options:
        prior = cache.get(node["host"], {})
        if time.time() - prior.get("checked", 0) >= 300:
            prior = {}
        cached = {key: prior.get(key) for key in ("id", "boot", "python", "ready")}
        command = ["/usr/bin/python3", "-", node["python"], json.dumps(cached)]
        try:
            out = subprocess.run([*ssh_args(node), shlex.join(command)], input=PROBE.read_bytes(),
                                 stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, timeout=15, check=True)
            result = json.loads(out.stdout)
            if not re.fullmatch(r"[0-9a-f]{24}", result["id"]):
                continue
            same = all(result[k] == prior.get(k) for k in cached)
            checked = prior["checked"] if prior.get("ready") and same else time.time()
            worker = dict(node, python=result["python"])
            return dict(result, worker=worker, online=True, checked=checked, last_seen=time.time())
        except (OSError, ValueError, KeyError, subprocess.SubprocessError):
            continue


class PoolDiscovery:
    def __init__(self, settings, directory, workers):
        self.interface = settings.get("interface", "bridge0")
        self.python = settings["python"]
        if not re.fullmatch(r"bridge[0-9]+", self.interface):
            raise ValueError("cluster.discovery.interface must be a Thunderbolt bridge")
        if not self.python.startswith(("/", "~/")):
            raise ValueError("cluster.discovery.python must be an absolute or ~/ interpreter path")
        self.path = directory / "discovery.json"
        self.workers = workers

    def cached(self):
        return load(self.path) if self.path.exists() else dict(nodes=[], scanned_at=0)

    def scan(self, *, force=False):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.with_suffix(".lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            old = self.cached()
            settings = [self.interface, self.python, self.workers]
            if (not force and old.get("settings") == settings
                    and 0 <= time.time() - old["scanned_at"] < PERIOD):
                return old
            records = {row["id"]: dict(row, online=False) for row in old["nodes"]}
            error = None
            try:
                # One link-local multicast solicits neighbor advertisements from a newly
                # attached Mac even if neither machine has sent application traffic yet.
                try:
                    subprocess.run(["/sbin/ping6", "-n", "-c", "1", "-I", self.interface,
                                    "ff02::1%" + self.interface], capture_output=True, timeout=2)
                except (OSError, subprocess.TimeoutExpired):
                    pass
                nearby = bridge_neighbors(self.interface)
            except (OSError, ValueError, subprocess.SubprocessError) as exc:
                nearby = []
                error = str(exc)
            configured = {w["host"].rsplit("@", 1)[-1]: dict(w, python=w.get("python", self.python))
                          for w in self.workers}
            groups = [[node] for node in configured.values()]
            for addresses in nearby:
                if not any(host in configured for host, _ in addresses):
                    groups.append([dict(host=host, bind_address=source, python=self.python)
                                   for host, source in addresses])
            known = {r["worker"]["host"]: r for r in records.values()}
            local = machine_id()
            used = {w.get("name", w["host"]) for w in self.workers}
            used.update(r["name"] for r in records.values())
            seen = set()
            with ThreadPoolExecutor(max_workers=6) as pool:
                for row in pool.map(lambda group: inspect_group(group, known), groups):
                    if row is None or row["id"] == local or row["id"] in seen:
                        continue
                    ident = row["id"]
                    seen.add(ident)
                    worker = row["worker"]
                    if worker["host"].rsplit("@", 1)[-1] in configured:
                        name = worker.get("name", worker["host"])
                    elif ident in records:
                        name = records[ident]["name"]
                    else:
                        name = re.sub(r"[^\w.-]+", "-", row["name"]).strip(".-") or "Mac"
                        if name in used or name == "local":
                            name += "-" + ident[:8]
                    used.add(name)
                    worker["name"] = row["name"] = name
                    records[ident] = row
            result = dict(scanned_at=time.time(), interface=self.interface, settings=settings,
                          error=error, nodes=list(records.values()))
            save(self.path, result)
            return result
