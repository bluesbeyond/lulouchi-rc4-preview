"""Read a topology and its optional operator-controlled allocation."""

import fcntl
import json
from pathlib import Path
import time
try:
    import tomllib
except ModuleNotFoundError:
    import tomli as tomllib

from .job_files import save


def read_document(path):
    path = Path(path)
    with path.open("rb") as f:
        return json.load(f) if path.suffix == ".json" else tomllib.load(f)


def topology(path):
    path = Path(path).expanduser().resolve()
    config = read_document(path)
    cluster = config["cluster"]
    selection = cluster.pop("selection", None)
    parent = path.parent
    owner = path
    discovery = cluster.pop("discovery", None)
    if "inventory" in cluster:
        if "workers" in cluster:
            raise ValueError("Use either cluster.inventory or cluster.workers")
        inventory_path = parent / Path(cluster["inventory"]).expanduser()
        with inventory_path.open("rb") as f:
            inv = tomllib.load(f)["cluster"]
        cluster["workers"] = inv["workers"]
        if discovery is None:
            discovery = inv.get("discovery")
            owner = inventory_path
        if selection is None:
            selection = inv.get("selection")
            parent = inventory_path.parent
    if not isinstance(cluster["workers"], list):
        raise ValueError("cluster.workers must be an array of worker tables")
    service = None
    if discovery is not None:
        from .monitoring.discovery import PoolDiscovery
        state = owner.parent / ".lulouchi" / owner.stem
        service = PoolDiscovery(discovery, state, cluster["workers"])
        if selection is None:
            selection = state / "allocation.json"
    return config, (parent / selection if selection else None), service


def node_name(node):
    return node.get("name") or node["host"]


def disabled(path):
    if not path or not path.exists():
        return set()
    with path.open() as f:
        names = json.load(f)["disabled"]
    if not isinstance(names, list) or not all(isinstance(name, str) for name in names):
        raise ValueError("Invalid disabled resource list")
    return set(names)


def roster(path, *, refresh=False, force=False):
    config, selection, service = topology(path)
    cluster = config["cluster"]
    workers = list(cluster["workers"])
    scan = None
    status = {}
    if service is not None:
        from .monitoring.discovery import PERIOD
        scan = service.scan(force=force) if refresh or force else service.cached()
        current = 0 <= time.time() - scan["scanned_at"] <= 2 * PERIOD
        # Prefer a live endpoint when a machine changes IP or an old address is reused.
        observed = {r["name"]: r for r in sorted(scan["nodes"], key=lambda r: r["online"])}
        seeds = {node_name(w) for w in workers}
        workers.extend(observed[n]["worker"] for n in sorted(observed) if n not in seeds)
        for i, worker in enumerate(workers):
            name = node_name(worker)
            row = observed.get(name, {})
            online = current and row.get("online", False)
            status[name] = dict(id=row.get("id"), online=online, ready=bool(online and row.get("ready")),
                                source="configured" if name in seeds else "discovered",
                                last_seen=row.get("last_seen"))
            if row:
                workers[i] = row["worker"]
        weights = cluster.get("shard_weights")
        if weights is not None and len(weights) == len(seeds) + 1:
            cluster["shard_weights"] = [*weights, *([1] * (len(workers) - len(seeds)))]
    cluster["workers"] = workers
    return config, selection, status, scan


def read_config(path, *, all_workers=False):
    config, selection, status, scan = roster(path, refresh=not all_workers)
    cluster = config["cluster"]
    workers = cluster["workers"]
    if all_workers:
        # Use system Python for monitoring a recognized Mac awaiting its training environment.
        for i, worker in enumerate(workers):
            node = status.get(node_name(worker), {})
            if node.get("online") and not node.get("ready"):
                workers[i] = dict(worker, python="/usr/bin/python3")
        return config
    cluster.pop("inventory", None)
    members = cluster.pop("members", None)
    if members is None and selection is None and scan is None:
        return config
    names = [node_name(n) for n in workers]
    if members is None:
        members = names
    if (
        not isinstance(members, list)
        or any(not isinstance(k, str) for k in members)
        or len(set(names)) != len(names)
        or len(set(members)) != len(members)
        or any(k not in names for k in members)
    ):
        raise ValueError("cluster.members must list distinct names from the inventory")
    excluded = disabled(selection)
    indices = [names.index(k) for k in members if k not in excluded
               and status.get(k, {}).get("id") not in excluded
               and (scan is None or status[k]["ready"])]
    cluster["workers"] = [workers[i] for i in indices]
    if "shard_weights" in cluster and len(cluster["shard_weights"]) == len(names) + 1:
        weights = cluster["shard_weights"]
        cluster["shard_weights"] = [weights[0], *(weights[i + 1] for i in indices)]
    return config


def allocation(path, *, refresh=False, force=False):
    cfg, file, status, scan = roster(path, refresh=refresh, force=force)
    inactive = disabled(file)
    rows = []
    members = cfg["cluster"].get("members")
    for worker in cfg["cluster"]["workers"]:
        name = node_name(worker)
        node = status.get(name, {})
        enabled = name not in inactive and node.get("id") not in inactive
        eligible = (members is None or name in members) and node.get("ready", True)
        rows.append(dict(node, name=name, enabled=enabled, selected=enabled and eligible))
    meta = {k: scan.get(k) for k in ("interface", "scanned_at", "error")} if scan is not None else None
    return dict(editable=file is not None, discovery=meta, workers=rows)


def set_enabled(path, name, enabled):
    cfg, file, status, _ = roster(path)
    if file is None:
        raise ValueError("Set cluster.selection to a JSON allocation file to enable manual changes")
    if type(enabled) != bool or name not in [node_name(n) for n in cfg["cluster"]["workers"]]:
        raise ValueError("Select a configured worker and a boolean enabled state")
    file.parent.mkdir(parents=True, exist_ok=True)
    with file.with_name(file.name + ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        inactive = disabled(file)
        ident = status.get(name, {}).get("id") or name
        inactive.discard(name)
        if enabled:
            inactive.discard(ident)
        else:
            inactive.add(ident)
        save(file, dict(disabled=sorted(inactive)))
    return allocation(path)
