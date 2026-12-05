"""Compare B-heavy partitions on the two Studios, then run one independent epoch."""
from collections import defaultdict
from contextlib import closing
import json
import os
from pathlib import Path
import shlex
import signal
import statistics
import subprocess
import sys
import tempfile
import time

from examples.resnet50_match import node_thermals, read, report, samples, save, successful, verify
from examples.resnet50_remote_group import local_worker_source, run_remote_group, stage
from lulouchi.ssh import ssh_args


def emit(kind, value):
    print(json.dumps([kind, value], allow_nan=False), flush=True)


def probe(cfg, folder, offsets):
    from lulouchi.fixed_preflight import wait_for_clean_nodes
    node = cfg["nodes"]["B"]
    peer = dict(node, name="A", host=node["bind_address"], bind_address=node["host"])
    peer.pop("ssh_config", None)
    cfg = dict(cfg, local_node="B", nodes={"A": peer})
    emit("clean", wait_for_clean_nodes(cfg, "BA", folder))
    start = time.monotonic()
    def deadline(*_):
        raise TimeoutError("Probe budget reached")
    signal.signal(signal.SIGALRM, deadline)
    signal.alarm(cfg["probe_budget_s"])
    try:
        import torch
        from examples.resnet50_fixed import optimizer
        from examples.resnet50_local_run import metal_failures
        from lulouchi.fixed_training import ActiveGroup
        detect = metal_failures([folder / "B.log", folder / "A.log"])
        with closing(ActiveGroup(cfg, [peer], folder)) as group:
            if group.members[0]["model"] != cfg["expected_initial_sha256"]:
                raise ValueError("Probe initial weights differ from the control")
            emit("loader", group.prime_loaders())
            initial = {k: v.detach().to("cpu", copy=True) for k, v in group.local.model.state_dict().items()}
            for index, move in enumerate(offsets):
                states = node_thermals(cfg, "BA")
                if any(v not in ("nominal", "fair") for v in states.values()):
                    raise RuntimeError(f"Probe stopped on thermal check {states}")
                shards = [2500 + move, 2500 - move]
                group.clear_trial_cache()
                group.local.model.load_state_dict(initial)
                opt = optimizer(group.local.params)
                group.configure(shards, [250, 250], 20000)
                for step in range(1, 5):
                    begin = time.monotonic()
                    opt.zero_grad(set_to_none=True)
                    row = group.backward()
                    opt.step()
                    torch.mps.synchronize()
                    end = time.monotonic()
                    if log := detect():
                        raise RuntimeError(f"Metal error in {log}")
                    row.update(step=step, step_s=end-begin, at=time.time(), warmup=step==1,
                               trial=f"{index+1}. B {shards[0]} / A {shards[1]}", shards=shards,
                               micro=[250, 250], states=states)
                    emit("step", row)
                del opt
    except TimeoutError:
        emit("budget_limit", True)
    finally:
        signal.alarm(0)
        emit("seconds", time.monotonic() - start)


def select(rows):
    trials = defaultdict(list)
    for row in rows:
        if not row["warmup"]:
            trials[row["trial"]].append(row)
    measurements = []
    for name, rr in trials.items():
        if len(rr) != 3:
            continue
        gaps = [r["ranks"][1]["gradient_delivery_s"] - r["ranks"][0]["gradient_delivery_s"] for r in rr]
        measurements.append(dict(trial=name, shards=rr[0]["shards"], rate=15000/sum(r["step_s"] for r in rr),
                                 signed_gap_s=statistics.mean(gaps), spread_s=statistics.mean(map(abs, gaps)),
                                 root_arrived_first=all(gap > 0 for gap in gaps),
                                 root_wait_s=statistics.mean(r["sync_wait_s"] for r in rr)))
    contenders = [m for m in measurements if m["shards"][0] > 2500 and m["root_arrived_first"]]
    if not contenders or not any(m["shards"] == [2500,2500] for m in measurements):
        raise RuntimeError("No complete B-heavy candidate with coordinator headroom and a measured control")
    best = max(contenders, key=lambda m: m["rate"])
    return dict(shards=best["shards"], micro=[250,250], selection="Highest measured throughput with B arriving first in all three repetitions",
                trials=measurements)


def run(root):
    cfg = read(root / "config.json")
    plan = root / "plans/BA.json"
    if not plan.exists():
        local_worker_source(root, cfg)
        staged = stage(root, "B")
        node = cfg["nodes"]["B"]
        folder = root / "pressure/BA"
        folder.mkdir(parents=True, exist_ok=True)
        reference = samples(root / "formal/BA-5000")
        gaps = [r["ranks"][1]["gradient_delivery_s"]-r["ranks"][0]["gradient_delivery_s"] for r in reference]
        slopes = [sum((v["mps_forward_s"]+v["mps_backward_s"]+v["loader_wait_s"])/v["count"]
                      for v in r["ranks"]) for r in reference]
        center = max(25, min(250, 25 * round(statistics.median(gaps)/statistics.median(slopes)/25)))
        offsets = [0, center, 2*center, 25*round(center*.5/25), 25*round(center*1.5/25), 0]
        requested = cfg.get("requested_shards")
        ledger_path = root / "probe-budget.json"
        ledger = read(ledger_path) if ledger_path.exists() else {}
        tag = "pair_balance"
        if requested is not None:
            if sum(requested) != 5000 or not 2500 < requested[0] < 5000:
                raise ValueError("Expected a B-heavy 5000-image split")
            offsets = [requested[0] - 2500]
            tag = f"requested_{requested[0]}"
        remaining = int(cfg["probe_budget_s"] - sum(ledger.values()))
        if remaining < 1 or tag in ledger:
            raise RuntimeError("No unused probe budget for this comparison")
        cfg = dict(cfg, probe_budget_s=remaining)
        cmd = shlex.join([node["python"], "-u", "-m", "examples.resnet50_pair_balance", "probe"])
        with (folder/"remote.log").open("ab") as log, (folder/"steps.jsonl").open("a" if requested else "x") as steps:
            with subprocess.Popen([*ssh_args(node), f'cd {staged["code"]} && exec /usr/bin/caffeinate -i {cmd}'],
                                  text=True, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log) as process:
                process.stdin.write(json.dumps([cfg, offsets]))
                process.stdin.close()
                for line in process.stdout:
                    key, value = json.loads(line)
                    if key == "step":
                        if requested:
                            value["trial"] = f"Requested B {requested[0]} / A {requested[1]}"
                        steps.write(json.dumps(value)+"\n")
                        steps.flush()
                    elif key == "seconds":
                        save(ledger_path, {**ledger, tag:value})
                    else:
                        save(folder/((tag+"-" if requested else "")+key+".json"), value)
                if process.wait():
                    raise RuntimeError(f"Probe exited with {process.returncode}, see {folder}/remote.log")
        rows = samples(folder)
        selected = select(rows)
        if requested:
            matching = [r for r in rows if r["shards"] == requested and not r["warmup"]]
            if len(matching) != 3 or any(v["pressure"] != 1 for r in matching for v in r["ranks"]):
                raise RuntimeError("Requested split did not finish three healthy timed steps")
            selected.update(shards=requested, selection="User-specified split after three healthy measured steps")
        save(plan, selected)
        print("Selected", read(plan)["shards"], flush=True)
    if not successful(root/"formal/BA"):
        save(root/"scheduler.json", dict(running="BA", at=time.time()))
        run_remote_group(root, "BA")
    if not successful(root/"formal/BA"):
        raise RuntimeError("Incomplete Studio epoch")
    save(root/"scheduler.json", dict(running=None, at=time.time()))
    verify(root)
    report(root)
    from examples.resnet50_fixed_validation import validate_checkpoints
    validate_checkpoints(root)


if __name__ == "__main__":
    if sys.argv[1] == "probe":
        cfg, offsets = json.load(sys.stdin)
        with tempfile.TemporaryDirectory(prefix="lulouchi-studio-probe-") as directory:
            folder = Path(directory)
            # Include native Metal diagnostics emitted on fd 2 in the per-step guard.
            with (folder/"B.log").open("a", buffering=1) as log:
                original = os.dup(2)
                try:
                    os.dup2(log.fileno(), 2)
                    probe(cfg, folder, offsets)
                finally:
                    os.dup2(original, 2)
                    os.close(original)
                    for name in ("B.log", "A.log"):
                        path = folder/name
                        if path.exists():
                            sys.stderr.write(path.read_text(errors="replace"))
    elif sys.argv[1] == "run":
        run(Path(sys.argv[2]).resolve())
