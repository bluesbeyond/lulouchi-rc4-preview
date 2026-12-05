"""Prepare an independent four-group experiment from an existing Lulouchi pool."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import shlex
import shutil
import subprocess
import sys

from lulouchi.pool_config import read_config
from lulouchi.ssh import ssh_args


def prepare(args):
    from examples.resnet50_local_run import source_bundle
    from examples.resnet50_match import BATCH, CASES, read, save

    pool = read_config(args.pool)["cluster"]["workers"]
    workers = {}
    for key, identity in (("M", args.macbook), ("B", args.studio_b)):
        matches = [node for node in pool if identity in (node.get("name"), node["host"])]
        if len(matches) != 1:
            raise ValueError(f"Expected one inventory member matching {identity!r}")
        workers[key] = dict(matches[0], name=key)
        if args.ssh_config:
            workers[key]["ssh_config"] = str(args.ssh_config.resolve(strict=True))
    if workers["B"]["host"] == workers["M"]["host"]:
        raise ValueError("Studio B and MacBook must be different hosts")
    root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=False)
    inventory = root / "inventory"
    inventory.mkdir()
    (root / "plans").mkdir()
    source = source_bundle()
    digest = hashlib.sha256(source).hexdigest()
    remote_dir = f".cache/lulouchi/fixed-training/{digest}"
    (root / "worker-source.tar").write_bytes(source)
    data = str(args.data.resolve())

    def inspect(key):
        module_args = ["-m", "examples.resnet50_fixed", data, str(args.training_images)]
        if key == "A":
            command = [sys.executable, *module_args]
        else:
            node = workers[key]
            ssh = ssh_args(node)
            unpack = f"mkdir -p {remote_dir} && tar -xf - -C {remote_dir}"
            subprocess.run([*ssh, unpack], input=source, check=True)
            run = shlex.join([node["python"], *module_args])
            command = [*ssh, f"cd {remote_dir} && exec {run}"]
        result = subprocess.run(command, check=True, capture_output=True, text=True)
        info = json.loads(result.stdout)
        save(inventory / f"{key}.json", info)
        return info

    with ThreadPoolExecutor(max_workers=3) as executor:
        machines = list(executor.map(inspect, "AMB"))
    if len({m["host"] for m in machines}) != 3:
        raise ValueError("The inventory resolves to fewer than three distinct machines")
    if not all(m["mps"] for m in machines) or len({m["torch"] for m in machines}) != 1:
        raise ValueError("All nodes need MPS and matching Torch versions")
    if len({m["sha256"] for m in machines}) != 1:
        raise ValueError("Ordered data manifests do not match")
    config = dict(module="examples.resnet50_fixed", seed=197, data=data, manifest=machines[0]["sha256"],
                  nodes=workers, code_dir=remote_dir, worker_source_sha256=digest,
                  probe_budget_s=args.probe_seconds, training_images=args.training_images, clean_between_jobs=True)
    if args.studio_micro_limit or args.macbook_micro_limit:
        limits = {}
        if args.studio_micro_limit:
            limits.update(A=args.studio_micro_limit, B=args.studio_micro_limit)
        if args.macbook_micro_limit:
            limits["M"] = args.macbook_micro_limit
        config.update(micro_limits=limits, strict_memory=True)
    if args.reuse_plans or args.rematch_from or args.scale_from:
        source_root = (args.reuse_plans or args.rematch_from or args.scale_from).resolve(strict=True)
        destination = root / ("plans" if args.reuse_plans else "reference-plans")
        destination.mkdir(exist_ok=True)
        if args.scale_from:
            source_cfg = read(source_root / "config.json")
            verified = dict(initial_sha256=source_cfg["expected_initial_sha256"], manifest_sha256=source_cfg["manifest"],
                            hosts={k: read(source_root / "inventory" / f"{k}.json")["host"] for k in "AMB"})
        else:
            verified = read(source_root / "verification.json")
        for key, machine in zip("AMB", machines):
            reference = read(source_root / "inventory" / f"{key}.json")
            prefix = reference.get("first100k_sha256", verified["manifest_sha256"])
            if machine["host"] != verified["hosts"][key] or machine["first100k_sha256"] != prefix:
                raise ValueError(f"Host or first 100,000 sample positions changed on {key}")
            if machine["images"] == reference["images"] and machine["sha256"] != verified["manifest_sha256"]:
                raise ValueError(f"Full reference manifest differs on {key}")
        for case in CASES:
            path = source_root / "plans" / f"{case}.json"
            plan = read(path)
            if args.scale_from and len(plan.get("full_step_s", [])) != 3:
                raise ValueError(f"Expected three completed reference steps for {case}")
            if (len(plan["shards"]) != len(case) or len(plan["micro"]) != len(case)
                    or min(plan["shards"] + plan["micro"]) < 1 or sum(plan["shards"]) != BATCH):
                raise ValueError(f"Invalid fixed plan for {case}")
            shutil.copyfile(path, destination / path.name)
        config["expected_initial_sha256"] = verified["initial_sha256"]
        if args.reuse_plans:
            config["plan_source"] = str(source_root)
            save(root / "probe-budget.json", {})
        else:
            config["probe_reference"] = str(source_root)
            config["battery_guard"] = dict(stop_percent=10, resume_percent=50, adequate_w=60)
            if args.scale_from:
                config["load_reference"] = str(source_root)
    save(root / "config.json", config)
    if args.local_batch_comparison:
        save(root / "queue-order.json",
             dict(order=["AM","A","BA","BA-5000","BMA","BMA-local"], before_macbook=[],
                  after={"A":["AM"],"BA":["A"],"BA-5000":["BA"],
                         "BMA":["BA-5000"],"BMA-local":["BMA"]}, deferred=["B","BM"]))
        save(root / "plans/BA-5000.json", dict(shards=[2500,2500], micro=[250,250]))
        save(root / "plans/BMA-local.json", dict(shards=[], micro=[250,140,250],
                                                 selection="Awaiting isolated MacBook calibration"))
    elif args.studio_b_coordinator:
        ordered = ["A", "BA", "B", "AM", "BM", "BMA"]
        save(root / "queue-order.json", dict(order=ordered, before_macbook=["A", "BA", "B"]))
    elif args.studio_b_control:
        save(root / "queue-order.json", dict(order=["A", "AB", "B", "AM", "AMB"],
                                             before_macbook=["A", "AB", "B"]))
    for key, machine in zip("AMB", machines):
        print(f"{key}  {machine['host']}  {machine['root']}  torch {machine['torch']}")
    print(root)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pool", type=Path, help="Lulouchi workload or pool TOML")
    parser.add_argument("output", type=Path, help="New experiment directory")
    parser.add_argument("--data", required=True, type=Path, help="Absolute dataset root shared by name on all nodes")
    parser.add_argument("--macbook", required=True, help="Inventory name or host for M")
    parser.add_argument("--studio-b", required=True, help="Inventory name or host for B")
    parser.add_argument("--studio-b-control", action="store_true",
                        help="Also run a native single-node control on Studio B with Studio A's batch settings")
    parser.add_argument("--studio-b-coordinator", action="store_true",
                        help="Use B for both Studios and the three-node job, and compare both B and B+MacBook")
    parser.add_argument("--local-batch-comparison", action="store_true",
                        help="Compare fixed global and per-Studio batches on B+A and B+MacBook+A")
    parser.add_argument("--ssh-config", type=Path, help="Optional OpenSSH config with pinned host keys")
    parser.add_argument("--probe-seconds", type=int, default=360)
    parser.add_argument("--training-images", type=int, choices=[100_000, 500_000], default=100_000)
    parser.add_argument("--studio-micro-limit", type=int, help="Safety ceiling per physical Studio forward/backward")
    parser.add_argument("--macbook-micro-limit", type=int, help="Safety ceiling per physical MacBook forward/backward")
    reference = parser.add_mutually_exclusive_group()
    reference.add_argument("--reuse-plans", type=Path, help="Reuse the four verified partitions without a new probe")
    reference.add_argument("--rematch-from", type=Path, help="Compare freshly measured partitions against these verified reference plans")
    reference.add_argument("--scale-from", type=Path, help="Measure larger global and physical batches against these powered full-step probes")
    args = parser.parse_args()
    if args.probe_seconds < 1:
        parser.error("--probe-seconds must be positive")
    if any(x is not None and x < 1 for x in (args.studio_micro_limit, args.macbook_micro_limit)):
        parser.error("Microbatch limits must be positive")
    prepare(args)


if __name__ == "__main__":
    main()
