"""Equipment qualification records bound to a measured prepared workload."""

from concurrent.futures import ThreadPoolExecutor
import re
import shlex
import subprocess

from ..ssh import ssh_args


_FINGERPRINT_COMMAND = (
    "import torch; from lulouchi import __version__; "
    "from lulouchi.resource_probe import probe_fingerprint; "
    "print(probe_fingerprint(str(torch.__version__), __version__))"
)


def fingerprint_valid(value):
    return isinstance(value, str) and re.fullmatch(r"[a-f0-9]{64}", value) is not None


def live_devices(cfg):
    def read(node):
        argv = [node["python"], "-I", "-c", _FINGERPRINT_COMMAND]
        if "host" in node:
            argv = [*ssh_args(node), shlex.join(argv)]
        try:
            value = subprocess.check_output(argv, text=True, timeout=20).strip()
        except (OSError, subprocess.SubprocessError) as exc:
            raise ValueError(f"Device fingerprint check failed on {node['name']}; verify preparation") from exc
        if not fingerprint_valid(value):
            raise ValueError(f"Invalid device fingerprint on {node['name']}; verify preparation")
        return value

    coordinator = dict(python=cfg["runtime"], name=cfg["names"][0])
    nodes = [coordinator, *cfg["peers"]]
    with ThreadPoolExecutor(max_workers=len(nodes)) as executor:
        values = list(executor.map(read, nodes))
    if len(set(values)) != len(values):
        raise ValueError("Probe roles must refer to different physical Macs")
    return values


def context(cfg, effective_batch):
    keys = ("manifest", "code_digest", "env_key", "seed", "workload", "loader_workers", "mps_limit_bytes")
    matched = dict({key: cfg.get(key) for key in keys}, effective_batch=effective_batch)
    # Historical records all used node-local reads.
    if cfg.get("data_source", "node") != "node":
        matched["data_source"] = cfg["data_source"]
    for key in ("physical_memory_target", "mps_cleanup"):
        if key in cfg:
            matched[key] = cfg[key]
    return matched


def record(cfg, selected, members):
    fingerprints = [entry.get("probe_fingerprint") for entry in members]
    if (len(fingerprints) != len(cfg["names"]) or not all(map(fingerprint_valid, fingerprints))
            or len(set(fingerprints)) != len(fingerprints)):
        raise ValueError("Probe did not report distinct equipment fingerprints; verify the prepared framework")
    return dict(context=context(cfg, sum(selected["shards"])),
                devices=dict(zip(cfg["names"], fingerprints, strict=True)), initial_model=members[0]["model"],
                micro_limits={name: cfg["micro_limits"][name] for name in cfg["names"]})


def measured_shards(cfg, plan):
    counts = plan.get("shard_probe")
    batch, ranks = sum(cfg["initial_shards"]), len(cfg["names"])
    if not isinstance(counts, dict):
        return False
    splits = counts.get("splits")
    return (isinstance(splits, list)
            and all(isinstance(split, list) and len(split) == ranks
                    and all(type(n) is int and n > 0 for n in split) and sum(split) == batch
                    for split in splits)
            and len(set(map(tuple, splits))) >= (1 if batch == ranks else 2)
            and plan.get("shards") in splits
            and type(plan.get("replicates")) is int and plan["replicates"] >= 3)


def reusable(cfg, plan):
    entry = plan.get("qualification", {})
    if not isinstance(entry, dict):
        return False
    devices = entry.get("devices", {})
    shards = plan.get("shards")
    if (not isinstance(devices, dict) or set(devices) != set(cfg["names"])
            or not isinstance(shards, list) or len(shards) != len(devices)
            or any(type(shard) is not int or shard < 1 for shard in shards)
            or entry.get("context") != context(cfg, sum(shards))
            or entry.get("micro_limits") != cfg["micro_limits"]
            or not entry.get("initial_model")):
        return False
    micros = plan.get("microbatches")
    if (not isinstance(micros, list) or len(micros) != len(shards)
            or any(type(micro) is not int or not 1 <= micro <= cfg["micro_limits"][name]
                   for name, micro in zip(cfg["names"], micros))):
        return False
    expected = [devices.get(name) for name in cfg["names"]]
    return (all(map(fingerprint_valid, expected)) and len(set(expected)) == len(expected)
            and live_devices(cfg) == expected)


def elastic_history(cfg, history):
    qualification = history.get("qualification") if isinstance(history, dict) else None
    if not isinstance(qualification, dict):
        raise ValueError("Elastic expansion requires prepared probe history with device fingerprints")
    batch = sum(cfg["plan"]["shards"])
    if qualification.get("context") != context(cfg, batch):
        raise ValueError("Probe history is for a different workload, environment or effective batch")
    names = [*cfg["names"], cfg["elastic"]["candidate"]]
    devices = qualification.get("devices", {})
    limits = qualification.get("micro_limits", {})
    if not isinstance(devices, dict) or not isinstance(limits, dict) or not qualification.get("initial_model"):
        raise ValueError("Invalid elastic probe history")
    if set(devices) != set(names) or not all(map(fingerprint_valid, devices.values())):
        raise ValueError("Qualify the complete elastic pool with prepare probe before expansion")
    if len(set(devices.values())) != len(devices):
        raise ValueError("Historical fingerprints must identify different physical Macs")
    used = dict(zip(names, [*cfg["plan"]["microbatches"], cfg["elastic"]["microbatch"]], strict=True))
    if any(type(limits.get(name)) is not int or type(size) is not int or not 1 <= size <= limits[name]
           for name, size in used.items()):
        raise ValueError("Elastic microbatches exceed the historically prepared limits")
    return qualification


def verify_members(names, members, qualification):
    if ([row.get("probe_fingerprint") for row in members]
            != [qualification["devices"][name] for name in names]):
        raise ValueError("Current equipment differs from the qualified probe history")
    if not members or any(row.get("model") != qualification["initial_model"] for row in members):
        raise ValueError("Initial model differs from the qualified probe history")
