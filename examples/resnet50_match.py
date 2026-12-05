"""Budgeted matching and four isolated fixed-topology training jobs."""
from contextlib import closing
import fcntl
import itertools
import json
import math
import os
from pathlib import Path
import plistlib
import random
import shlex
import signal
import statistics
import subprocess
import sys
import time

CASES = {"AM":"AM","AMB":"AMB","A":"A","AB":"AB"}
LOCAL_BATCH_CASES = {"BA-5000": "BA", "BMA-local": "BMA"}
BATCH, MICRO, LIMIT = 2000, 100, 100000


def case_nodes(case):
    return LOCAL_BATCH_CASES.get(case, case)


def final_shards(shards, remaining):
    batch = sum(shards)
    if remaining >= batch:
        return list(shards)
    sizes = [size * remaining // batch for size in shards]
    rank = sorted(range(len(shards)), key=lambda i: -(shards[i] * remaining % batch))
    for i in rank[:remaining - sum(sizes)]:
        sizes[i] += 1
    if min(sizes) < 1:
        raise ValueError("This final step is too small to use every replica")
    return sizes


def read(path):
    return json.loads(path.read_text())


def save(path,value):
    tmp=path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value,indent=2,allow_nan=False)+"\n")
    tmp.replace(path)


def parts(total,n,unit=MICRO):
    for cuts in itertools.combinations(range(1,total),n-1):
        edges=(0,*cuts,total)
        yield tuple((b-a)*unit for a,b in zip(edges,edges[1:]))


def mean_plan(rows,case):
    if len(rows)!=3:raise ValueError("Three real measurements required")
    mean=statistics.mean
    costs=[]
    for i,node in enumerate(case):
        ranks=[s["ranks"][i] for s in rows]
        sec_per_image=mean(max(r["mps_forward_s"]+r["mps_backward_s"]+r["loader_wait_s"],
                               (r["read_decode_worker_s"]+r["augment_worker_s"])/3)/r["count"] for r in ranks)
        fixed=mean(max(0,r.get("gradient_delivery_s",0)-r["mps_forward_s"]-r["mps_backward_s"]-r["loader_wait_s"])
                   for r in ranks)
        costs.append(dict(node=node,service_s_per_image=sec_per_image,fixed_delivery_s=fixed,
                          peak_pressure=max(r["pressure"] for r in ranks),
                          mean_mps_forward_s=mean(r["mps_forward_s"] for r in ranks),
                          mean_mps_backward_s=mean(r["mps_backward_s"] for r in ranks),
                          mean_loader_wait_s=mean(r["loader_wait_s"] for r in ranks),
                          mean_cpu_s=mean(r["loader_cpu_s"] for r in ranks),
                          mean_read_decode_worker_s=mean(r["read_decode_worker_s"] for r in ranks),
                          mean_augment_worker_s=mean(r["augment_worker_s"] for r in ranks),
                          mean_gradient_return_s=mean(r.get("gradient_return_s",0) for r in ranks)))
    if any(c["peak_pressure"]>=4 for c in costs):raise RuntimeError("Critical probe memory pressure")
    def predicted(candidate):
        return max(n*c["service_s_per_image"]+c["fixed_delivery_s"] for n,c in zip(candidate,costs))
    winner=min(parts(BATCH//MICRO,len(case)),key=predicted)
    return dict(shards=winner,micro=[MICRO]*len(winner),means=costs,
                probe_images_s=[sum(r['count'] for r in row['ranks'])/row['step_s'] for row in rows],
                predicted_step_s=predicted(winner),measured=True,replicates=3,
                selection="minimize predicted slowest gradient delivery using 3 equal-work real steps")


def stress_session(root):
    import torch
    from lulouchi.fixed_training import ActiveGroup
    from examples import resnet50_fixed as spec

    cfg=dict(read(root/"config.json"),probing=True)
    work=root/"pressure"
    work.mkdir(exist_ok=True)
    deadline=float(os.environ["LULOUCHI_PROBE_END"])
    with closing(ActiveGroup(cfg,[cfg["nodes"]["M"],cfg["nodes"]["B"]],work)) as group:
        links=dict(zip("MB",group.links))
        members=dict(zip("AMB",group.members))
        primed=group.prime_loaders(32)
        save(work/"initialization.json",dict(nodes=members,loader=dict(zip("AMB",primed))))
        opt=spec.optimizer(group.local.params)
        initial = None
        if cfg.get("probe_reference"):
            initial = {k: v.detach().to("cpu", copy=True) for k, v in group.local.model.state_dict().items()}
        full_trial={}
        hardware={}
        for key,member in members.items():
            hw=member["physical_bytes"]/2**30
            # Proven stable older microbatches. Stop earlier if current measured headroom requires it.
            historical={"A":225,"M":121,"B":241}[key]
            hardware[key]=dict(physical_GiB=hw,baseline_GiB=member["baseline_used"]/2**30,
                               historical_ceiling=historical,cap=historical)
        def record(case,folder,label,shards,micro,warm=1):
            nonlocal opt
            group.links=[links[node] for node in case[1:]]
            if initial is not None:
                if cfg.get("load_reference"):
                    group.clear_trial_cache()
                group.local.model.load_state_dict(initial)
                opt = spec.optimizer(group.local.params)
                torch.mps.synchronize()
            group.configure(shards,micro,(warm+3)*sum(shards))
            rows=[]
            with (folder/"steps.jsonl").open("a",buffering=1) as log:
                for i in range(warm+3):
                    start=time.monotonic()
                    opt.zero_grad(set_to_none=True)
                    row=group.backward()
                    opt.step()
                    torch.mps.synchronize()
                    row.update(at=time.time(),step=i+1,trial=label,warmup=i<warm,
                               micro=micro,shards=shards,step_s=time.monotonic()-start)
                    if initial is not None and "M" in case:
                        power = macbook_battery(cfg)
                        row["macbook_battery"] = power
                        if not power or not power["external"] or power["adapter_w"] < cfg["battery_guard"]["adequate_w"]:
                            raise RuntimeError("MacBook lost the external power required for the fresh probe")
                        if power["percent"] <= cfg["battery_guard"]["stop_percent"] and power["current_ma"] < 0:
                            raise RuntimeError("MacBook battery is low and discharging under probe load")
                    if max(r["pressure"] for r in row["ranks"])!=1:
                        raise RuntimeError("macOS memory pressure rose; stopping pressure probes")
                    log.write(json.dumps(row,allow_nan=False)+"\n")
                    if i>=warm:rows.append(row)
            return rows

        def allocation(case,micro,rows):
            plan=mean_plan(rows,case)
            def predicted(candidate):
                return max(n*c["service_s_per_image"]+c["fixed_delivery_s"]
                           for n,c in zip(candidate,plan["means"]))
            # Allow a final partial microbatch. Penalize tiny tails by rounding their
            # compute cost to at least a quarter microbatch.
            def cost(shards):
                effective=[n+max(0,.25*m-(n%m)) if n%m else n for n,m in zip(shards,micro)]
                return predicted(effective)
            winner=min(parts(BATCH//MICRO,len(case)),key=cost)
            return dict(plan,shards=winner,micro=micro,predicted_step_s=cost(winner))

        def check_capacity(nodes,rows,micro):
            for i,node in enumerate(nodes):
                h=hardware[node]
                peak=max(r["ranks"][i]["system_peak_bytes"]/2**30 for r in rows)
                actual=max(peak-h["baseline_GiB"],max(
                    r["ranks"][i]["memory"]["driver_bytes"]/2**30 for r in rows))
                headroom=.70*h["physical_GiB"]-h["baseline_GiB"]
                safe=int(micro[i]*headroom/max(actual*1.2,.01))
                h["cap"]=safe if cfg.get("load_reference") else min(h["historical_ceiling"],safe)
                h["last_system_peak_GiB"]=peak
                if h["cap"]<micro[i]:
                    raise RuntimeError("Insufficient reserved memory on "+node)

        def select(case,folder,options,deadline_for_case,second=True):
            ranked=sorted(options,key=lambda p:p["predicted_step_s"])
            chosen=[]
            for trial in ranked:
                if any(trial["shards"]==p["shards"] and trial["micro"]==p["micro"] for p in chosen):continue
                estimate=4*trial["predicted_step_s"]
                if chosen and (not second or time.time()+estimate+2>deadline_for_case):break
                rows=record(case,folder,"global-"+str(len(chosen)+1),trial["shards"],trial["micro"])
                check_capacity(case,rows,trial["micro"])
                avg=BATCH/statistics.mean(r["step_s"] for r in rows)
                chosen.append(dict(trial,whole_group_images_s=avg,
                    full_step_s=[r["step_s"] for r in rows],system_peaks_GiB=[
                        max(r["ranks"][i]["system_peak_bytes"] for r in rows)/2**30 for i in range(len(case))]))
                if len(chosen)>=2:break
            best=max(chosen,key=lambda p:p["whole_group_images_s"])
            plan=dict(best,full_candidates=chosen,replicates=3,
                      selection="best measured whole-group throughput over 3 warmed 2000-image steps",
                      capacity={k:hardware[k].copy() for k in case})
            save(root/"plans"/(case+".json"),plan)
            print("selected",case,plan["shards"],plan["micro"],plan["whole_group_images_s"],flush=True)
            return plan

        if cfg.get("load_reference"):
            from examples.resnet50_load_probe import compare_load
            compare_load(root, cfg, record, check_capacity, hardware, deadline)
            return
        if initial is not None:
            from examples.resnet50_powered_probe import rematch
            rematch(root, cfg, record, check_capacity, hardware, deadline)
            return

        for case in ("AM","AMB","AB"):
            folder=work/case;folder.mkdir()
            if case=="AB":
                # Both Studios already have three warmed measurements at every safe explored tier.
                triple=read(work/"AMB"/"tiers.json")
                options=[]
                for t in triple:
                    projected=[dict(r,ranks=[r["ranks"][0],r["ranks"][2]]) for r in t["rows"]]
                    options.append(allocation(case,[t["micro"][0],t["micro"][2]],projected))
                full_trial[case]=select(case,folder,options,deadline-2)
                continue

            # Preserve time for the remaining full group measurements and teardown.
            case_end=deadline-(112 if case=="AM" else 34)
            options=[]; tiers=[]
            for level,fraction in enumerate((.45,.89,1.0)):
                micros=[min(hardware[k]["cap"],max(1,round(hardware[k]["historical_ceiling"]*fraction/5)*5))
                        for k in case]
                if tiers and micros==tiers[-1]["micro"]:continue
                if level==2 and time.time()+4*sum(tiers[-1]["micro"])/max(1,tiers[-1]["rate"])+32>case_end:break
                rows=record(case,folder,"pressure-"+str(level+1),micros,micros)
                check_capacity(case,rows,micros)
                rate=sum(micros)/statistics.mean(r["step_s"] for r in rows)
                optn=allocation(case,micros,rows)
                options.append(optn)
                tiers.append(dict(micro=micros,rate=rate,rows=rows))
                save(folder/"tiers.json",tiers)
            full_trial[case]=select(case,folder,options,case_end)
        # A control uses the same A microbatch as its matched pair.
        save(root/"plans/A.json",dict(shards=[BATCH],micro=[full_trial["AM"]["micro"][0]],basis="A microbatch from matched AM"))


def cfg_budget(root):
    return read(root/"config.json").get("probe_budget_s",120)


def match(root):
    ledger_path=root/"probe-budget.json"
    ledger=read(ledger_path) if ledger_path.exists() else {}
    if "pressure_session" in ledger:
        return
    budget=cfg_budget(root)-1-sum(ledger.values())
    if budget<=0:raise RuntimeError("Probe budget exhausted")
    ledger["pressure_session"]=budget
    save(ledger_path,ledger)
    out=root/"probe"
    out.mkdir(exist_ok=True)
    with (out/"pressure.log").open("x") as log:
        start=time.monotonic()
        p=subprocess.Popen([sys.executable,"-u","-m","examples.resnet50_match","probe",str(root)],
                           stdout=log,stderr=subprocess.STDOUT,start_new_session=True,
                           env=dict(os.environ,LULOUCHI_PROBE_END=str(time.time()+budget)))
        try:rc=p.wait(timeout=max(.01,budget-(time.monotonic()-start)))
        except subprocess.TimeoutExpired:
            os.killpg(p.pid,signal.SIGKILL)
            rc=p.wait()
    ledger["pressure_session"]=time.monotonic()-start
    save(ledger_path,ledger)
    if rc and rc!=-signal.SIGKILL:raise RuntimeError((out/"pressure.log").read_text()[-1200:])


def queue_settings(root):
    path = root / "queue-order.json"
    if not path.is_file():
        return list(CASES), []
    settings = read(path)
    order = settings["order"]
    before_mac = settings.get("before_macbook", [])
    if settings.get("experiment") == "studio_hub_mac_probe" and order == ["BA", "BAM"] and not before_mac and not settings.get("after"):
        return order, []
    if settings.get("experiment") == "studio_pair_balance":
        if order != ["BA-5000", "BA"] or before_mac or settings.get("after"):
            raise ValueError("Invalid Studio pair comparison")
        return order, []
    allowed = {"A", "B", "AM", "BM", "AB", "BA", "AMB", "BMA", *LOCAL_BATCH_CASES}
    if (not set(order) <= allowed or not {"A", "AM"} <= set(order)
            or len(set(order) & {"AB", "BA"}) != 1 or len(set(order) & {"AMB", "BMA"}) != 1
            or len(set(order)) != len(order)
            or any(c not in order or "M" in case_nodes(c) for c in before_mac)):
        raise ValueError("Invalid fixed-group queue order")
    for case, prerequisites in settings.get("after", {}).items():
        if case not in order or any(prior not in order[:order.index(case)] for prior in prerequisites):
            raise ValueError("A queue dependency must refer to an earlier group")
    return order, before_mac


def report_cases(root):
    order, _ = queue_settings(root)
    return [case for case in ("A", "B", "AM", "BM", "AB", "BA", "BA-5000", "AMB", "BMA", "BAM", "BMA-local") if case in order]


def may_start(root, case, before_mac):
    path = root / "queue-order.json"
    required = list(read(path).get("after", {}).get(case, [])) if path.exists() else []
    if "M" in case:
        required.extend(before_mac)
    return all(successful(root / "formal" / c) for c in required)


def child(root,case,mode):
    folder = root / mode / case
    _, before_mac = queue_settings(root)
    if not may_start(root, case, before_mac):
        save(folder / "deferred.json", dict(at=time.time(), before_macbook=before_mac))
        print("Deferred before initializing any replica; the Studios run first", flush=True)
        raise SystemExit(75)
    with (folder / "worker.lock").open("a") as lease:
        fcntl.flock(lease, fcntl.LOCK_EX)
        train(root, case, folder)


def train(root, case, folder):
    import socket
    import torch
    from examples import resnet50_fixed as spec
    from examples.resnet50_local_run import metal_failures
    from lulouchi.fixed_training import ActiveGroup
    from lulouchi.awake import prevent_idle_sleep
    cfg=read(root/"config.json")
    if case[0] != cfg.get("local_node", "A"):
        raise ValueError("Training must start on the first node of the requested group")
    inventory = root / "inventory" / (case[0] + ".json")
    if inventory.exists() and socket.gethostname() != read(inventory)["host"]:
        raise ValueError("Local training host differs from the recorded inventory")
    limit = cfg.get("training_images", LIMIT)
    batch = cfg.get("global_batch", BATCH)
    nodes=[cfg["nodes"][name] for name in case[1:]]
    metal_error = metal_failures([folder / "run.log", *(folder / (n["name"] + ".log") for n in nodes)])
    with prevent_idle_sleep(), closing(ActiveGroup(cfg,nodes,folder)) as group:
        if cfg.get("expected_initial_sha256", group.members[0]["model"]) != group.members[0]["model"]:
            raise ValueError("Initial model differs from the reference jobs")
        plan=read(root/"plans"/(case+".json"))
        shards=tuple(plan["shards"])
        if sum(shards) != batch or min(shards) < 1 or limit < batch:
            raise ValueError("Global batch must match the positive per-node plan")
        workers=plan["micro"]
        primed=group.prime_loaders(32)
        save(folder/"initialization.json",dict(nodes=group.members,loader=primed))
        save(folder/"setup.json",dict(case=case,mode="formal",nodes=group.members,seed=197,
             batch=batch,micro=workers,shards=shards,offset=0,training_images=limit,optimizer="SGD(lr=.05,momentum=.9,weight_decay=.0001)",
             fresh_optimizer=True,model="torchvision.resnet50(weights=None,num_classes=10000)"))
        opt=spec.optimizer(group.local.params)
        offset=0; step=0; total_loss=0.; start=None
        recent_rates=[]
        with (folder/"steps.jsonl").open("x",buffering=1) as log:
            group.configure(shards,workers,limit - limit % batch)
            while offset<limit:
                current = final_shards(shards, limit-offset)
                actual = sum(current)
                if actual < batch:
                    group.configure(current, workers, actual, offset=offset)
                begin=time.monotonic()
                if start is None:start=begin
                opt.zero_grad(set_to_none=True)
                row=group.backward()
                opt_start=time.monotonic()
                opt.step()
                torch.mps.synchronize()
                end=time.monotonic()
                if failed_log := metal_error():
                    raise RuntimeError(f"Metal reported a failed command buffer in {failed_log}")
                offset+=actual; step+=1
                total_loss+=row["loss"]*actual
                row.update(step=step,offset=offset,shards=current,micro=workers,step_s=end-begin,
                           begin=begin,end=end,optimizer_s=end-opt_start,at=time.time())
                log.write(json.dumps(row,allow_nan=False)+"\n")
                save(folder/"progress.json",dict(images=offset,step=step,train_s=end-start,
                     images_s=offset/(end-start),loss=total_loss/offset,at=time.time()))
                guard = cfg.get("studio_batch_fallback")
                if guard and step > 3 and actual == batch:
                    recent_rates = (recent_rates + [actual/(end-begin)])[-6:]
                    if (len(recent_rates)==6 and max(statistics.mean(recent_rates[:3]),
                            statistics.mean(recent_rates[3:])) < guard["rate_floor"]):
                        raise RuntimeError(f"Sustained throughput regression: {recent_rates} below {guard['rate_floor']}")
                if offset // 50_000 > (offset-actual) // 50_000 or offset == limit:
                    temp=folder/"checkpoint.tmp"
                    torch.save(dict(model=group.local.model.state_dict(),optimizer=opt.state_dict(),
                        initial_sha256=group.members[0]["model"],manifest_sha256=cfg["manifest"],
                        seed=197,shards=shards,micro=workers,offset=offset,step=step),temp)
                    os.replace(temp,folder/"last.pt")
                    print(case,offset,round(offset/(end-start),2),round(total_loss/offset,5),flush=True)
        save(folder/"result.json",dict(images=offset,training_s=end-start,
             images_s=offset/(end-start),train_loss=total_loss/offset,last_batch_loss=row["loss"]))


def samples(folder):
    p=folder/"steps.jsonl"
    if not p.exists():return []
    # A deadline can terminate a probe while its last log line is being written.
    return [json.loads(line) for line in p.read_bytes().splitlines(keepends=True) if line.endswith(b"\n")]


def node_thermals(cfg, nodes):
    from concurrent.futures import ThreadPoolExecutor
    from lulouchi.resource_probe import thermal_pressure
    from lulouchi.ssh import ssh_args

    def check(key):
        if key == cfg.get("local_node", "A"):
            return thermal_pressure()
        node = cfg["nodes"][key]
        script = "from lulouchi.resource_probe import thermal_pressure; print(thermal_pressure())"
        run = shlex.join([node["python"], "-c", script])
        args = [*ssh_args(node), f"cd {shlex.quote(cfg['code_dir'])} && exec {run}"]
        try:
            result = subprocess.run(args, capture_output=True, text=True, timeout=15, check=True)
        except (OSError, subprocess.SubprocessError):
            return "unreachable"
        return result.stdout.strip()

    with ThreadPoolExecutor(max_workers=len(nodes)) as pool:
        return dict(zip(nodes, pool.map(check, nodes)))


def macbook_battery(cfg):
    from lulouchi.ssh import ssh_args
    try:
        raw = subprocess.check_output([*ssh_args(cfg["nodes"]["M"]), "/usr/sbin/ioreg -r -c AppleSmartBattery -a"],
                                      stderr=subprocess.DEVNULL, timeout=10)
        battery = plistlib.loads(raw)[0]
        current = battery["InstantAmperage"]
        if current > 2**63:
            current -= 2**64
        return dict(percent=battery["CurrentCapacity"], current_ma=current,
                    adapter_w=(battery.get("AdapterDetails") or {}).get("Watts", 0),
                    external=bool(battery.get("ExternalConnected")))
    except (OSError, KeyError, IndexError, ValueError, subprocess.SubprocessError):
        return {}


def weak_supply(power, guard):
    return not power["external"] or power["adapter_w"] < guard["adequate_w"]


def launch(root,case,mode):
    folder=root/mode/case
    folder.mkdir(parents=True,exist_ok=False)
    cfg = read(root / "config.json")
    clean = None
    if mode == "formal" and cfg.get("clean_between_jobs"):
        from lulouchi.fixed_preflight import wait_for_clean_nodes
        clean = wait_for_clean_nodes(cfg, case, folder)
    cmd=[sys.executable,"-u","-m","examples.resnet50_match","child",str(root),case,mode]
    with (folder/"run.log").open("x") as f:
        start=time.monotonic()
        proc = subprocess.Popen(cmd, stdout=f, stderr=subprocess.STDOUT, start_new_session=True)
        interrupted = False
        low_battery = False
        while True:
            try:
                proc.wait(timeout=45)
                break
            except subprocess.TimeoutExpired:
                try:
                    states = node_thermals(cfg, case)
                except (OSError, subprocess.SubprocessError):
                    continue
                with (folder / "thermal.jsonl").open("a") as log:
                    log.write(json.dumps(dict(at=time.time(), states=states)) + "\n")
                guard = cfg.get("battery_guard")
                if guard and "M" in case:
                    power = macbook_battery(cfg)
                    if power:
                        with (folder / "battery.jsonl").open("a") as log:
                            log.write(json.dumps(dict(at=time.time(), **power)) + "\n")
                        low_battery = power["current_ma"] < 0 and power["percent"] <= guard["stop_percent"]
                        if low_battery:
                            save(root / "power-hold.json", power)
                if "critical" in states.values() or low_battery:
                    interrupted = True
                    proc.send_signal(signal.SIGINT)
                    try:
                        proc.wait(timeout=80)
                    except subprocess.TimeoutExpired:
                        proc.terminate()
                        proc.wait(timeout=20)
                    break
    elapsed=time.monotonic()-start
    save(folder/"timing.json",dict(process_s=elapsed,preflight_s=clean["seconds"] if clean else None,
                                   preflight_and_process_s=elapsed+clean["seconds"] if clean else None,exit_code=proc.returncode,
                                   thermal_stop=interrupted and not low_battery, power_stop=low_battery))
    if interrupted:
        return
    if proc.returncode == 75 and (folder / "deferred.json").is_file():
        return
    if proc.returncode:
        raise RuntimeError(f"{case} {mode} exited {proc.returncode}: "+(folder/"run.log").read_text()[-1300:])
    return elapsed


def studio_control_plan(root):
    """Recover the control from completed Studio measurements at the time limit."""
    control = samples(root / "pressure" / "AB")
    if not control:
        raise RuntimeError("No pair-control candidate was exercised on the actual link")
    first = control[0]
    shards, micro = first["shards"], first["micro"]
    triple = read(root / "pressure" / "AMB" / "tiers.json")
    tier = next(t for t in triple if [t["micro"][0], t["micro"][2]] == micro)
    studio_rows = [dict(r, ranks=[r["ranks"][0], r["ranks"][2]]) for r in tier["rows"]]
    plan = mean_plan(studio_rows, "AB")
    steps = [r["step_s"] for r in control if not r["warmup"] and r["shards"] == shards and r["micro"] == micro]
    plan.update(shards=shards, micro=micro, full_step_s=steps, full_batch_replicates=len(steps),
                selection="Three warmed capacity measurements of A and B from the triple; "
                          "use the pair candidate exercised before the shared deadline",
                pressure_source="pressure/AMB/tiers.json")
    save(root / "plans" / "AB.json", plan)


def matrix(root, wait_previous=False):
    root.mkdir(parents=True,exist_ok=True)
    lock=(root/"matrix.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX if wait_previous else fcntl.LOCK_EX | fcntl.LOCK_NB)
    (root/"plans").mkdir(exist_ok=True)
    cfg=read(root/"config.json")
    reports=[read(root/"inventory"/(node+".json")) for node in "AMB"]
    if any(r["sha256"]!=cfg["manifest"] or not r["mps"] for r in reports):
        raise ValueError("MPS or dataset mismatch before matching")
    if not cfg.get("plan_source"):
        match(root)
    if not (root/"plans/AB.json").exists() and (root/"plans/AMB.json").exists():
        studio_control_plan(root)
    for case in ("AM","AMB","AB"):
        if not (root/"plans"/(case+".json")).exists():
            raise RuntimeError(f"Missing three probe measurements for {case}")
    if not (root/"plans/A.json").exists():
        save(root/"plans/A.json",dict(shards=[BATCH],micro=[read(root/"plans/AM.json")["micro"][0]]))
    if "B" in report_cases(root):
        a_plan = read(root / "plans/A.json")
        b_path = root / "plans/B.json"
        if not b_path.exists():
            save(b_path, dict(shards=a_plan["shards"], micro=a_plan["micro"],
                              selection="Matched Studio A single-node batch and microbatch"))
        b_plan = read(b_path)
        if any(b_plan[key] != a_plan[key] for key in ("shards", "micro")):
            raise ValueError("Studio A and B single-node controls require identical batch settings")
    for case, reference in (("BA", "AB"), ("BM", "AM"), ("BMA", "AMB")):
        if case in report_cases(root):
            reference_plan = read(root / "plans" / f"{reference}.json")
            path = root / "plans" / f"{case}.json"
            if not path.exists():
                save(path, dict(shards=reference_plan["shards"], micro=reference_plan["micro"],
                                reference=reference, selection="Reuse the same coordinator and worker role sizes"))
    while True:
        order, before_mac = queue_settings(root)
        pending = [case for case in order if not successful(root / "formal" / case)]
        if not pending:
            break
        eligible = [case for case in pending if may_start(root, case, before_mac)]
        nodes = list(dict.fromkeys("".join(case_nodes(c) for c in eligible)))
        states = node_thermals(cfg, nodes)
        available = [case for case in eligible if all(states[n] in ("nominal", "fair") for n in case_nodes(case))]
        unavailable = [key for key in nodes if states[key] not in ("nominal", "fair")]
        power = {}
        power_wait = False
        guard = cfg.get("battery_guard")
        if guard and "M" in nodes and states["M"] in ("nominal", "fair"):
            power = macbook_battery(cfg)
            hold = root / "power-hold.json"
            if power:
                power_wait = weak_supply(power, guard) and (
                    power["percent"] <= guard["stop_percent"] or
                    (hold.exists() and power["percent"] < guard["resume_percent"]))
                if power_wait:
                    if not hold.exists():
                        save(hold, power)
                    available = [case for case in available if "M" not in case]
                elif hold.exists():
                    hold.unlink()
            elif hold.exists():
                power_wait = True
                available = [case for case in available if "M" not in case]
        scheduler = root / "scheduler.json"
        snapshot = dict(states=states, awaiting=unavailable, pending=pending, power_wait=power_wait,
                        running=available[0] if available else None)
        old = read(scheduler) if scheduler.exists() else {}
        at = time.time()
        changed = any(old.get(key) != value for key, value in snapshot.items())
        snapshot.update(at=at, since=at if changed else old.get("since", at))
        if power:
            snapshot["macbook_battery"] = power
        save(scheduler, snapshot)
        if changed:
            with (root / "scheduler.jsonl").open("a") as stream:
                stream.write(json.dumps(snapshot) + "\n")
        if not available:
            time.sleep(45)
            continue
        case = available[0]
        link_request = root / "link-check-request.json"
        if (link_request.is_file() and not (root / "network-path.json").is_file()
                and case == read(link_request).get("before", "AMB")
                and all(successful(root / "formal" / prior) for prior in read(link_request).get("after", []))):
            from examples.tb_path_compare import compare_paths
            try:
                compare_paths(root)
            except (OSError, RuntimeError, ValueError, subprocess.SubprocessError) as exc:
                save(root / "network-path-error.json", dict(at=time.time(), error=str(exc)))
        folder = root / "formal" / case
        if case.startswith("B"):
            from examples.resnet50_remote_group import run_remote_group
            if case in LOCAL_BATCH_CASES:
                from examples.resnet50_local_batch import variant_root
                job_root = variant_root(root, case)
            else:
                job_root = root
            run_remote_group(job_root, case_nodes(case))
            report(root, partial=True)
            continue
        if folder.exists():
            # A detached worker can outlive its launcher. Let it release the GPU before retrying.
            with (folder / "worker.lock").open("a") as lease:
                fcntl.flock(lease, fcntl.LOCK_EX)
                archive = "deferred" if (folder / "deferred.json").is_file() else "interrupted"
                previous = root / archive / f"{case}-{time.time_ns()}"
                previous.parent.mkdir(exist_ok=True)
                folder.rename(previous)
        launch(root,case,"formal")
        report(root, partial=True)
    report(root)
    verify(root)
    save(root / "scheduler.json", dict(at=time.time(), states={}, awaiting=[], pending=[], running=None))


def successful(folder):
    timing = folder / "timing.json"
    return timing.exists() and read(timing)["exit_code"] == 0


def report(root, partial=False):
    from lulouchi.fixed_dashboard import milestones
    cfg = read(root / "config.json")
    limit = cfg.get("training_images", LIMIT)
    batch = cfg.get("global_batch", BATCH)
    block_images = cfg.get("report_block_images", math.lcm(10_000, batch))
    per_block = block_images // batch
    rows={}
    blocks={}
    for case in report_cases(root):
        folder=root/"formal"/case
        if partial and not successful(folder):
            continue
        rr=samples(folder)
        result=read(folder/"result.json")
        group_batch = sum(rr[0]["shards"])
        if len(rr) != math.ceil(limit / group_batch) or result["images"] != limit:
            raise ValueError(f"{case}: incomplete run")
        save(folder / "milestones-50k.json", milestones(rr))
        groups=[]
        previous_end = boundary_time = rr[0]["begin"]
        previous_images = 0
        boundary = block_images
        for row in rr:
            while boundary <= row["offset"]:
                fraction = (boundary - previous_images) / (row["offset"] - previous_images)
                end = previous_end + fraction * (row["end"] - previous_end)
                groups.append(end - boundary_time)
                boundary_time = end
                boundary += block_images
            previous_end, previous_images = row["end"], row["offset"]
        blocks[case]=groups
        timing = read(folder/"timing.json")
        rows[case]=dict(**result,process_s=timing["process_s"],preflight_s=timing.get("preflight_s"),
              preflight_and_process_s=timing.get("preflight_and_process_s"),
              shards=rr[0]["shards"],micro=rr[0]["micro"],
              sync_wait_s=sum(r["sync_wait_s"] for r in rr),
              global_batch=group_batch, updates=len(rr),
              peaks_GiB=[max(r["ranks"][i]["system_peak_bytes"] for r in rr)/2**30 for i in range(len(case_nodes(case)))],
              process_peaks_GiB=[max(r["ranks"][i]["memory"]["process_peak_bytes"] for r in rr)/2**30
                                 for i in range(len(case_nodes(case)))],
              block_seconds=groups)
        if all("delivery_spread_s" in r for r in rr):
            gaps = sorted(r["delivery_spread_s"] for r in rr)
            rows[case].update(mean_delivery_spread_s=statistics.mean(gaps),
                              p95_delivery_spread_s=gaps[math.ceil(.95 * len(gaps)) - 1],
                              rank_wait_s={key: sum(r["ranks"][i]["wait_after_delivery_s"] for r in rr)
                                           for i, key in enumerate(case_nodes(case))})
    rng=random.Random(197)
    gains={}
    pairs = (("B","A"),("AM","A"),("BM","B"),("AMB","AB"),("BMA","BA"),
                         ("BA-5000","BA"),("BMA-local","BA-5000"))
    if cfg.get("experiment") == "studio_pair_balance":
        pairs = (("BA", "BA-5000"),)
    if cfg.get("experiment") == "studio_hub_mac_probe":
        pairs = (("BAM", "BA"),)
    for case, control in pairs:
        if case not in rows or control not in rows:
            continue
        def ratio(a,b):return sum(a)/sum(b)-1
        boot=[]
        for _ in range(10000):
            nblocks = len(blocks[control])
            indexes=rng.choices(range(nblocks),k=nblocks)
            boot.append(ratio([blocks[control][i] for i in indexes],[blocks[case][i] for i in indexes]))
        boot.sort()
        gains[case]=dict(relative_to=control,gain=ratio(blocks[control],blocks[case]),
                ci95=[boot[249],boot[9749]],block_images=block_images,note="paired contiguous blocks; within-run variation only")
    probe_s = sum(read(root/"probe-budget.json").values())
    destination = "interim.json" if partial else "comparison.json"
    comparison = dict(groups=rows, gains=gains, probe_s=probe_s)
    if (root / "mac-local-batch-probe.json").is_file():
        probe = read(root / "mac-local-batch-probe.json")
        comparison["mac_probe_s"] = probe["wall_s"]
        comparison["mac_local_batch"] = probe["selected"]
    if (root / "validation.json").is_file():
        comparison["validation"] = read(root / "validation.json")
    save(root/destination,comparison)
    write_summary(root, rows, gains, probe_s, partial=partial)
    print(json.dumps(gains),flush=True)


def write_summary(root, rows, gains, probe_s, partial=False):
    cfg = read(root / "config.json")
    limit = cfg.get("training_images", LIMIT)
    batch = cfg.get("global_batch", BATCH)
    block_images = cfg.get("report_block_images", math.lcm(10_000, batch))
    names = {"A": "Studio A", "B": "Studio B", "AM": "A + MacBook", "BM": "B + MacBook",
             "AB": "A + B", "BA": "B + A", "BAM": "B + A + MacBook", "AMB": "A + MacBook + B", "BMA": "B + MacBook + A",
             "BA-5000": "B + A（Local batch）", "BMA-local": "B + MacBook + A（Local batch）"}
    if cfg.get("experiment") == "studio_pair_balance":
        names.update({"BA": "Two Studios, larger coordinator shard", "BA-5000": "Two Studios, equal-shard baseline"})
    lines = [
        "# Fixed-pool training allocation" + (" interim results" if partial else " results"), "",
        f"ResNet-50 trained from scratch on iNaturalist 2021 mini. Each topology trains on {limit:,} images starting at sample 0. "
        "Shards, physical microbatch and memory follow the topology order. The effective batch is the sum of the shards.", "",
        "| Topology | Shards | Microbatch | First to last update (s) | End to end (s) | images/s | Coordinator sync wait (s) | Peak system memory by node (GiB) | Tail loss | Cumulative loss |",
        "|---|---|---|---:|---:|---:|---:|---|---:|---:|",
    ]
    for key in report_cases(root):
        if key not in rows:
            plan = read(root / "plans" / (key + ".json"))
            fields = [names[key] + " (pending)", " / ".join(map(str, plan["shards"])),
                      " / ".join(map(str, plan["micro"])), *(["—"] * 7)]
            lines.append("| " + " | ".join(fields) + " |")
            continue
        r = rows[key]
        fields = [names[key], " / ".join(map(str, r["shards"])), " / ".join(map(str, r["micro"])),
                  f"{r['training_s']:.1f}", f"{r['process_s']:.1f}", f"{r['images_s']:.2f}",
                  f"{r['sync_wait_s']:.1f}", " / ".join(f"{x:.1f}" for x in r["peaks_GiB"]),
                  f"{r['last_batch_loss']:.4f}", f"{r['train_loss']:.4f}"]
        lines.append("| " + " | ".join(fields) + " |")
    lines.append("")
    for key, r in rows.items():
        lines.append(f"- {names[key]}: effective batch {r['global_batch']:,}, {r['updates']} optimizer updates.")
    for key, gain in gains.items():
        lo, hi = gain["ci95"]
        outcome = "outside the observed variation" if lo > 0 or hi < 0 else "inconclusive"
        lines.append(f"- {names[key]} compared with {names[gain['relative_to']]}, throughput change {gain['gain']:+.2%}, "
                     f"paired-segment 95% interval [{lo:+.2%}, {hi:+.2%}], {outcome}.")
    lines.extend(["", f"Each completed topology ran once. The intervals use paired resampling over {limit // block_images} consecutive segments of {block_images:,} images from the same sample sequence. "
                  "Memory reports sampled peak system usage. End-to-end time covers startup, warm-up, final checkpoint and shutdown. "
                  "The update window includes intermediate checkpoints every 50,000 images. When an update crosses a segment boundary, its time is allocated proportionally to its sample counts.", "",
                  "Reused the verified shards and microbatches. No probe time was charged to this run." if cfg.get("plan_source") else
                  f"The prior fixed-pool probe took {probe_s:.1f} s."])
    if (root / "mac-local-batch-probe.json").is_file():
        probe = read(root / "mac-local-batch-probe.json")
        lines.append(f"The separate MacBook probe took {probe['wall_s']:.1f} s, with three measurements per setting after warm-up. "
                     f"Selected {probe['selected']:,} images per update and physical microbatch {probe['settings']['micro']}.")
    cleaned = [(names[k], r["preflight_s"]) for k, r in rows.items() if r.get("preflight_s") is not None]
    if cleaned:
        lines.extend(["", "The separate cleanup preflight is timed independently. Three samples check memory pressure, swap-outs and free capacity. "
                      "A short-lived process checks that MPS test tensors are released.",
                      "、".join(f"{name} {seconds:.1f} s" for name,seconds in cleaned)+"."])
    if cfg.get("experiment") == "studio_hub_mac_probe":
        lines.extend(["", "## Studio 2 links and MacBook shards", "",
                      "| Path | Idle RTT median / p95 (ms) | Loaded RTT median / p95 (ms) |",
                      "|---|---:|---:|"])
        for edge,label in (("BA","Studio 2 ↔ Studio 1"), ("BM","Studio 2 ↔ MacBook"), ("AM","Studio 1 ↔ MacBook")):
            cells=[label]
            for phase in ("idle","loaded"):
                path=root/(phase+"-rtt.json")
                stats=read(path)["paths"][edge] if path.exists() else None
                cells.append(f"{stats['median_ms']:.3f} / {stats['p95_ms']:.3f}（{stats['received']}/{stats['sent']}）" if stats else "—")
            lines.append("| "+" | ".join(cells)+" |")
        lines.extend(["", "| B / A / MacBook Shards | Timed updates | Pool images/s | Gradient arrival (s) | B Wait (s/step) |",
                      "|---|---:|---:|---|---:|"])
        for t in read(root/"probe-summary.json")["trials"]:
            parts=" / ".join(map(str,t["shards"]))
            arrival=" / ".join(f"{v:.3f}" for v in t["arrival_s"])
            lines.append(f"| {parts} | {t['steps']} | {t['rate']:.2f} | {arrival} | {t['root_wait_s']:.3f} |")
        lines.append("Idle and loaded RTT use 20 packets each. Probe throughput includes parameter delivery, gradient return, aggregation and the optimizer update. Warm-up is separate. "
                     "The full-epoch pair reuses the earlier 2,600 / 2,400 split. Both configurations process the same samples. Update count depends on effective batch.")
    if cfg.get("experiment") == "studio_pair_balance" and "BA" in rows:
        measured = [row for row in samples(root / "pressure" / "BA") if not row["warmup"]]
        lines.extend(["", "## Two-Studio shard probe", "",
                      "The table excludes the warm-up for each setting. A positive gap means B finished delivering gradients first.", "",
                      "| B / A Shards | Timed updates | Pool images/s | A − B Mean arrival gap (s) |",
                      "|---|---:|---:|---:|"])
        for partition in sorted({tuple(row["shards"]) for row in measured}):
            trial = [row for row in measured if tuple(row["shards"]) == partition]
            rate = len(trial)*sum(partition)/sum(row["step_s"] for row in trial)
            gap = statistics.mean(row["ranks"][1]["gradient_delivery_s"] -
                                  row["ranks"][0]["gradient_delivery_s"] for row in trial)
            lines.append(f"| {partition[0]} / {partition[1]} | {len(trial)} | {rate:.2f} | {gap:+.3f} |")
        epoch = samples(root / "formal" / "BA")
        gaps = [row["ranks"][1]["gradient_delivery_s"] - row["ranks"][0]["gradient_delivery_s"] for row in epoch]
        lines.extend(["", f"B finished first in {sum(gap > 0 for gap in gaps)} of {len(epoch)} updates. "
                      f"Its mean lead was {statistics.mean(gaps):.3f} s. Short probes share a measurement window. The equal-shard full-epoch baseline comes from an earlier run."])
    if (root / "network-path.json").is_file():
        network = read(root / "network-path.json")
        medians = {k:statistics.median(1000*(s["upload_s"]+s["download_s"])
                       for s in network["trials"] if s["origin"]==k) for k in ("A","B")}
        lines.extend(["", f"The separate TCP test sent {network['payload_bytes']:,} bytes in each direction, three times per path. "
                      f"Median send-plus-receive time from A through B to the MacBook was {medians['A']:.1f} ms. "
                      f"The direct path from B to the MacBook measured {medians['B']:.1f} ms. The Studios differed across paths. "
                      "The cable effect has yet to be tested on a single matched topology."])
    ab_path = root / "plans" / "AB.json"
    ab = read(ab_path) if ab_path.is_file() else {}
    if not cfg.get("plan_source") and ab.get("full_batch_replicates", 3) < 3:
        lines.append(f"The A+B baseline scheduled three measurements. Before the deadline it completed {ab['full_batch_replicates']} post-warm-up repetitions of "
                     "the full 2,000-image check.")
    if partial and (root / "scheduler.json").exists():
        scheduler = read(root / "scheduler.json")
        if scheduler.get("awaiting"):
            blocked = "、".join(f"{node} ({scheduler['states'][node]})" for node in scheduler["awaiting"])
            lines.extend(["", f"At report time the scheduler was waiting for {blocked}. After the nodes return to nominal or fair thermal pressure, "
                          "the queue restarts pending jobs from sample 0 using the original shards."])
    if (root / "validation.json").is_file():
        validated = read(root / "validation.json")
        lines.extend(["", "On Studio A, all final checkpoints are evaluated against the same validation split. Validation time is reported separately.", "",
                      "| Topology | Validation images | Validation loss | Top-1 | Top-5 | Validation time (s) |",
                      "|---|---:|---:|---:|---:|---:|"])
        for case in report_cases(root):
            v = validated[case]
            lines.append(f"| {names[case]} | {v['val_images']:,} | {v['val_loss']:.4f} | "
                         f"{v['top1']:.2%} | {v['top5']:.2%} | {v['seconds']:.1f} |")
    (root / ("interim.md" if partial else "summary.md")).write_text("\n".join(lines) + "\n")


def verify(root, partial=False):
    """Audit the four finished jobs and deserialize each saved model on the CPU."""
    import torch
    torch.set_num_threads(2)
    cfg = read(root / "config.json")
    limit = cfg.get("training_images", LIMIT)
    batch = cfg.get("global_batch", BATCH)
    initial_hashes = set()
    hosts = {}
    checked = {}
    for case in report_cases(root):
        folder = root / "formal" / case
        if partial and not successful(folder):
            continue
        setup = read(folder / "setup.json")
        plan = read(root / "plans" / f"{case}.json")
        steps = samples(folder)
        result = read(folder / "result.json")
        timing = read(folder / "timing.json")
        batch = sum(plan["shards"])
        if len(steps) != math.ceil(limit / batch) or result["images"] != limit or timing["exit_code"] != 0:
            raise ValueError(f"{case}: incomplete job")
        if setup["offset"] != 0 or setup["seed"] != 197 or setup["batch"] != batch or not setup["fresh_optimizer"]:
            raise ValueError(f"{case}: initial state changed")
        for key, node in zip(case_nodes(case), setup["nodes"], strict=True):
            inventory = read(root / "inventory" / f"{key}.json")
            if (node["host"] != inventory["host"] or node["host"] != hosts.setdefault(key, node["host"])
                    or node["manifest"] != cfg["manifest"]):
                raise ValueError(f"{case}: node identity or manifest changed")
            initial_hashes.add(node["model"])
        for i, row in enumerate(steps, 1):
            counts = [rank["count"] for rank in row["ranks"]]
            expected = final_shards(plan["shards"], limit - (i-1) * batch)
            if (row["step"] != i or row["offset"] != min(i * batch, limit)
                    or counts != expected or row["shards"] != expected or row["micro"] != plan["micro"]
                    or not math.isfinite(row["loss"])):
                raise ValueError(f"{case}: inconsistent step {i}")
            for node, micro in zip(case_nodes(case), row["micro"], strict=True):
                if micro > cfg.get("micro_limits", {}).get(node, micro):
                    raise ValueError(f"{case}: microbatch exceeded the safety limit on {node}")
        errors = ("command buffer exited with error", "impacting interactivity", "metal command buffer failed")
        for log in folder.glob("*.log"):
            if any(error in log.read_text(errors="replace").lower() for error in errors):
                raise ValueError(f"{case}: a Metal error was reported in {log.name}")
        state = torch.load(folder / "last.pt", map_location="cpu", weights_only=True)
        if (state["step"] != len(steps) or state["offset"] != limit or state["seed"] != setup["seed"]
                or state["initial_sha256"] != setup["nodes"][0]["model"] or state["manifest_sha256"] != cfg["manifest"]
                or list(state["shards"]) != plan["shards"] or state["micro"] != plan["micro"]):
            raise ValueError(f"{case}: checkpoint metadata does not match the completed job")
        group, = state["optimizer"]["param_groups"]
        if ((group["lr"], group["momentum"], group["weight_decay"]) != (.05, .9, .0001)
                or set(group["params"]) != set(state["optimizer"]["state"])):
            raise ValueError(f"{case}: optimizer state does not match")
        if list(state["model"]["fc.weight"].shape) != [10_000, 2048]:
            raise ValueError(f"{case}: incorrect classification head")
        tensors = [*state["model"].values(), *(v["momentum_buffer"] for v in state["optimizer"]["state"].values())]
        if any(t.is_floating_point() and not torch.isfinite(t).all().item() for t in tensors):
            raise ValueError(f"{case}: non-finite saved tensor")
        checked[case] = dict(steps=len(steps), images=limit, checkpoint_bytes=(folder / "last.pt").stat().st_size,
                             peak_pressure=max(rank["pressure"] for step in steps for rank in step["ranks"]))
        del state, tensors
    expected_hosts = {node for case in report_cases(root) for node in case_nodes(case)}
    if len(initial_hashes) != 1 or len(set(hosts.values())) != len(hosts) or (not partial and set(hosts) != expected_hosts):
        raise ValueError("The four jobs did not use consistent initial weights and host identities")
    name = "interim-verification.json" if partial else "verification.json"
    save(root / name, dict(hosts=hosts, initial_sha256=initial_hashes.pop(),
                           manifest_sha256=cfg["manifest"], groups=checked))
    print(f"Verified {limit:,}-image jobs and checkpoints:", ", ".join(checked), flush=True)


if __name__=="__main__":
    action=sys.argv[1]; root=Path(sys.argv[2]).resolve()
    if action=="child":child(root,sys.argv[3],sys.argv[4])
    elif action=="probe":stress_session(root)
    elif action=="matrix":matrix(root)
    elif action=="full-epoch":
        if read(root/"config.json").get("training_images") != 500_000:
            raise ValueError("The full-epoch workflow requires a 500,000-image manifest")
        matrix(root, wait_previous="--wait-previous" in sys.argv[3:])
        from examples.resnet50_fixed_validation import validate_checkpoints
        validate_checkpoints(root)
    elif action=="report":report(root)
    elif action=="partial":report(root, partial=True)
    elif action=="verify":verify(root)
    elif action=="verify-finished":verify(root, partial=True)
    else:raise SystemExit("expected child, probe, matrix, report or verify")
