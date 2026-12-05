"""Keep both Studios at 2,500 samples per update and measure a matching MacBook rank."""
from contextlib import closing
import hashlib
import json
import os
from pathlib import Path
import plistlib
import shlex
import statistics
import subprocess
import sys
import tempfile
import time

from examples.resnet50_match import case_nodes, read, samples, save
from lulouchi.ssh import ssh_args


STUDIO_LEVELS = (2500, 2250, 2000, 1750, 1500, 1250)


def lower_failed_batch(job, reason):
    cfg = read(job / "config.json")
    if "studio_batch_fallback" not in cfg:
        return False
    current = read(job / "plans/BA.json")["shards"][0]
    index = STUDIO_LEVELS.index(current)
    if index + 1 == len(STUDIO_LEVELS):
        return False
    signatures = ("out of memory", "node memory guard", "impacting interactivity", "metal reported",
                  "command buffer exited with error", "metal command buffer failed", "insufficient memory",
                  "sustained throughput regression", "critical thermal pressure")
    if not any(s in reason.lower() for s in signatures):
        return False
    root = job.parent.parent
    folder = job / "formal/BA"
    destination = job / "interrupted" / f"BA-{current}-{time.time_ns()}"
    destination.parent.mkdir(exist_ok=True)
    next_size = STUDIO_LEVELS[index+1]
    event = dict(at=time.time(), failed_size=current, next_size=next_size, reason=reason[-1600:],
                 archive=str(destination))
    save(job / "lower-batch.json", event)
    save(folder / "fallback.json", event)
    folder.rename(destination)
    with (root / "studio-fallback.jsonl").open("a") as log:
        log.write(json.dumps(event)+"\n")
    return True


def calibration_targets(root, micro):
    studios = samples(root / "formal/BA-5000")
    previous = samples(root / "formal/BMA")
    target = statistics.median(max(r["gradient_delivery_s"] for r in s["ranks"]) for s in studios)
    mac = [row["ranks"][1] for row in previous]
    compute = [r["loader_wait_s"] + r["mps_forward_s"] + r["mps_backward_s"] for r in mac]
    overhead = max(0, statistics.median(r["gradient_delivery_s"]-c for r,c in zip(mac,compute)))
    rate = statistics.median(r["count"]/c for r,c in zip(mac,compute))
    center = max(2, round((target-overhead)*rate/micro))
    studio_size = read(root / "plans/BA-5000.json")["shards"][0]
    return dict(target_s=target, studio_size=studio_size, network_and_staging_s=overhead, observed_mac_compute_rate=rate,
                candidates=[(center+i)*micro for i in (-1,0,1)], micro=micro)


def mac_probe(cfg, settings):
    import torch
    from examples import resnet50_fixed as spec
    from lulouchi.fixed_preflight import wait_for_clean_nodes
    from lulouchi.fixed_training import ActiveGroup
    from lulouchi.resource_probe import thermal_pressure
    cfg = dict(cfg, local_node="M", strict_memory=True)
    with tempfile.TemporaryDirectory(prefix="lulouchi-mac-probe-") as directory:
        path = Path(directory)
        clean = wait_for_clean_nodes(cfg, "M", path)
        # Start the probe budget once the machine passes its independent cleanup gate.
        start = time.monotonic()
        rows = []
        with closing(ActiveGroup(cfg, [], path)) as group:
            if group.members[0]["model"] != cfg["expected_initial_sha256"]:
                raise ValueError("Unexpected initial weights for the MacBook probe")
            initial = {k:v.detach().to("cpu", copy=True) for k,v in group.local.model.state_dict().items()}
            group.prime_loaders(32)
            for size in settings["candidates"]:
                group.clear_trial_cache()
                group.local.model.load_state_dict(initial)
                opt = spec.optimizer(group.local.params)
                group.configure([size], [settings["micro"]], size*4)
                steps = []
                for step in range(4):
                    thermal = thermal_pressure()
                    power = plistlib.loads(subprocess.check_output(["/usr/sbin/ioreg","-r","-c","AppleSmartBattery","-a"]))[0]
                    if thermal in ("serious","critical") or (power.get("AdapterDetails") or {}).get("Watts",0) < 60:
                        raise RuntimeError("MacBook needs cooling or adequate external power")
                    if time.monotonic()-start > 345:
                        raise TimeoutError("MacBook probe budget exhausted")
                    tick = time.monotonic()
                    opt.zero_grad(set_to_none=True)
                    row = group.backward()
                    opt.step()
                    torch.mps.synchronize()
                    rank = row["ranks"][0]
                    steps.append(dict(seconds=time.monotonic()-tick, compute_s=rank["gradient_delivery_s"],
                                      loader_s=rank["loader_wait_s"], forward_s=rank["mps_forward_s"],
                                      backward_s=rank["mps_backward_s"], read_decode_s=rank["read_decode_worker_s"],
                                      augment_s=rank["augment_worker_s"], pressure=rank["pressure"], thermal=thermal,
                                      peak_GiB=rank["system_peak_bytes"]/2**30, warmup=step==0))
                mean = statistics.mean(r["seconds"] for r in steps[1:])
                arrival = statistics.mean(r["compute_s"] for r in steps[1:]) + settings["network_and_staging_s"]
                rows.append(dict(size=size, steps=steps, solo_images_s=size/mean, projected_arrival_s=arrival,
                                 projected_group_images_s=(2*settings["studio_size"]+size)/max(settings["target_s"], arrival)))
        selected = max(rows, key=lambda row:row["projected_group_images_s"])
        return dict(settings=settings, trials=rows, selected=selected["size"], wall_s=time.monotonic()-start,
                    preflight=clean, method="Three measured solo updates per size after warmup; select by projected group throughput")


def variant_root(root, case):
    from examples.resnet50_local_run import source_bundle
    physical = case_nodes(case)
    cfg = read(root / "config.json")
    job = root / "variants" / case
    (job / "plans").mkdir(parents=True, exist_ok=True)
    (job / "formal").mkdir(exist_ok=True)
    inventory = job / "inventory"
    if not inventory.exists():
        inventory.symlink_to(root / "inventory", target_is_directory=True)
    bundle = job / "worker-source.tar"
    if not bundle.exists():
        encoded = source_bundle()
        tmp = bundle.with_suffix(".tmp")
        tmp.write_bytes(encoded)
        os.replace(tmp,bundle)
    data = bundle.read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    cfg.update(worker_source_sha256=digest, code_dir=".cache/lulouchi/fixed-training/"+digest)
    if case == "BA-5000":
        state = job / "lower-batch.json"
        size = read(state)["next_size"] if state.is_file() else 2500
        plan = dict(shards=[size,size], micro=[size//10]*2, selection="Largest Studio tier retained after safety checks")
        rates = sorted(sum(s["shards"])/s["step_s"] for s in samples(root/"formal/BA")[3:])
        cfg["studio_batch_fallback"] = dict(levels=STUDIO_LEVELS,
            rate_floor=min(rates[len(rates)//10], .9*statistics.median(rates)))
    else:
        m = cfg["nodes"]["M"]
        code = cfg["code_dir"]
        subprocess.run([*ssh_args(m), f"mkdir -p {code} && tar -xf - -C {code}"],
                       input=data, timeout=40, check=True)
        output = root / "mac-local-batch-probe.json"
        if not output.is_file():
            settings = calibration_targets(root, 140)
            cmd = shlex.join(["/usr/bin/caffeinate","-i",m["python"],"-m","examples.resnet50_local_batch","probe"])
            response = subprocess.run([*ssh_args(m), f"cd {code} && exec {cmd}"],
                                      input=json.dumps([cfg,settings]), text=True, capture_output=True, timeout=480)
            if response.returncode:
                raise RuntimeError("MacBook calibration failed: "+response.stderr[-1500:])
            save(output, json.loads(response.stdout))
        size = read(output)["selected"]
        studio_size = read(root/"plans/BA-5000.json")["shards"][0]
        plan = dict(shards=[studio_size,size,studio_size], micro=[studio_size//10,140,studio_size//10],
                    selection="Last completed Studio tier and measured MacBook rank",
                    probe="mac-local-batch-probe.json")
    cfg["global_batch"] = sum(plan["shards"])
    save(job / "config.json",cfg)
    save(job / "plans" / f"{physical}.json",plan)
    save(root / "plans" / f"{case}.json",plan)
    target = root / "formal" / case
    if not target.is_symlink() and not target.exists():
        target.symlink_to(job / "formal" / physical, target_is_directory=True)
    return job


if __name__ == "__main__" and sys.argv[1:] == ["probe"]:
    print(json.dumps(mac_probe(*json.load(sys.stdin)), allow_nan=False))
