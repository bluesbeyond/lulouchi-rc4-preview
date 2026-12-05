"""Measure the Thunderbolt links and size a MacBook shard with Studio B coordinating."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
import json
import math
import os
from pathlib import Path
import re
import shlex
import signal
import statistics
import subprocess
import sys
import time
import uuid

from examples.resnet50_match import macbook_battery, node_thermals, read, samples, save
from lulouchi.ssh import ssh_args
from lulouchi.probe_metrics import trial_summary


def measure_links(root, phase):
    cfg = read(root / "config.json")
    nodes = cfg["nodes"]
    ips = {"B": nodes["B"]["host"], "A": nodes["B"]["bind_address"], "M": nodes["M"]["host"]}
    def origin(key, *args):
        command = [*ssh_args(nodes[key]), shlex.join(args)] if key != "A" else list(args)
        return subprocess.check_output(command, text=True, timeout=45)
    def link(edge):
        src, dest = edge
        route = origin(src, "/sbin/route", "-n", "get", ips[dest])
        output = origin(src, "/sbin/ping", "-n", "-S", ips[src], "-c", "20", "-i", "0.25", "-W", "1000", ips[dest])
        times = sorted(float(x) for x in re.findall(r'time[=<]([\d.]+) ms', output))
        if not times:
            raise ValueError(f"No echo replies on {edge}")
        return dict(source=ips[src], destination=ips[dest], interface=re.search(r'interface: (\S+)',route)[1],
                    sent=20, received=len(times), median_ms=statistics.median(times),
                    p95_ms=times[math.ceil(.95*len(times))-1], max_ms=max(times), raw=output)
    edges = ("BA","BM","AM")
    hosts={key:origin(key,"/bin/hostname").strip() for key in ips}
    if any(host != read(root/"inventory"/(key+".json"))["host"] for key,host in hosts.items()):
        raise RuntimeError(f"Unexpected hosts {hosts}")
    with ThreadPoolExecutor(max_workers=len(edges)) as pool:
        latency = dict(zip(edges, pool.map(link, edges)))
    save(root/(phase+"-rtt.json"), dict(at=time.time(), hosts=hosts, paths=latency, power=macbook_battery(cfg)))


if __name__ == "__main__" and sys.argv[1] == "rtt":
    measure_links(Path(sys.argv[2]), sys.argv[3])


def extra_size(trials):
    lo = [t for t in trials if t["mac_gap_s"] <= -.12]
    hi = [t for t in trials if t["mac_gap_s"] > -.12]
    if not hi:
        return max(t["shards"][-1] for t in lo)+140
    if not lo:
        return max(140,min(t["shards"][-1] for t in hi)-140)
    a, b = max(lo,key=lambda t:t["mac_gap_s"]), min(hi,key=lambda t:t["mac_gap_s"])
    cross = a["shards"][-1]+(-.12-a["mac_gap_s"])*(b["shards"][-1]-a["shards"][-1])/(b["mac_gap_s"]-a["mac_gap_s"])
    return int(round(cross/35)*35)


def event(kind, data):
    print(json.dumps([kind,data],allow_nan=False),flush=True)


def native(cfg, nodes, sizes, folder, budget, hosts):
    from lulouchi.fixed_preflight import wait_for_clean_nodes
    case = "B"+"".join(n["name"] for n in nodes)
    cfg = dict(cfg, local_node="B", nodes={n["name"]:n for n in nodes})
    clean = wait_for_clean_nodes(cfg,case,folder)
    event("preflight", clean)
    start = time.monotonic()
    errors = [folder/(n+".log") for n in case]
    def expired(*_):
        raise TimeoutError("Probe budget elapsed")
    signal.signal(signal.SIGALRM, expired)
    signal.setitimer(signal.ITIMER_REAL,budget)
    try:
        import torch
        from examples.resnet50_fixed import optimizer
        from examples.resnet50_local_run import metal_failures
        from lulouchi.fixed_training import ActiveGroup
        detect=metal_failures(errors)
        with closing(ActiveGroup(cfg,nodes,folder)) as group:
            if ([n["host"] for n in group.members]!=[hosts[k] for k in case] or
                group.members[0]["model"]!=cfg["expected_initial_sha256"]):
                raise ValueError("Unexpected probe hosts or starting weights")
            event("loader",group.prime_loaders())
            initial={k:v.detach().to("cpu",copy=True) for k,v in group.local.model.state_dict().items()}
            results=[]
            for index,size in enumerate(sizes):
                if size == "refine":
                    if len(results)<2 or budget-(time.monotonic()-start)<55:
                        break
                    size=extra_size(results)
                states=node_thermals(cfg,case)
                if any(s not in ("nominal","fair") for s in states.values()):
                    raise RuntimeError(f"Node thermal state {states}")
                shards=[2600,2400]+([size] if size else [])
                micro=[250,250]+([140] if size else [])
                group.clear_trial_cache()
                group.local.model.load_state_dict(initial)
                opt=optimizer(group.local.params)
                group.configure(shards,micro,4*sum(shards))
                rows=[]
                for step in range(1,5):
                    power=macbook_battery(cfg) if size else {}
                    if size and (not power.get("external") or power.get("adapter_w",0)<60):
                        raise RuntimeError(f"MacBook external power unavailable: {power}")
                    begin=time.monotonic()
                    opt.zero_grad(set_to_none=True)
                    row=group.backward()
                    opt.step()
                    torch.mps.synchronize()
                    elapsed=time.monotonic()-begin
                    if detect() or any(rank["pressure"]!=1 for rank in row["ranks"]):
                        raise RuntimeError("Probe stopped by Metal or memory guard")
                    row.update(step=step,step_s=elapsed,at=time.time(),warmup=step==1,trial=f"{index+1} · "+" / ".join(map(str,shards)),
                               shards=shards,micro=micro,states=states,power=power)
                    event("step",row)
                    if step>1:
                        rows.append(row)
                results.append(trial_summary(rows))
                del opt
    except TimeoutError:
        event("deadline",True)
    finally:
        signal.setitimer(signal.ITIMER_REAL,0)
        event("seconds",time.monotonic()-start)


def run(root):
    from examples.resnet50_remote_group import stage, direct_worker, local_worker_source, worker_command, run_remote_group
    from examples.resnet50_match import successful, verify, report
    cfg=read(root/"config.json")
    if not (root/"idle-rtt.json").exists():
        measure_links(root,"idle")
    b=cfg["nodes"]["B"]
    stage_info=stage(root,"B")
    local_worker_source(root,cfg)
    a=dict(b,name="A",host=b["bind_address"],bind_address=b["host"])
    a.pop("ssh_config",None)
    hosts={k:read(root/"inventory"/(k+".json"))["host"] for k in "BAM"}
    plan=root/"plans/BAM.json"
    path=".cache/lulouchi/coordinator-jobs/"+uuid.uuid4().hex
    ledger_path=root/"probe-budget.json"
    ledger=read(ledger_path) if ledger_path.exists() else {}
    if not plan.exists():
        for case,sizes in (("BA",[0]),("BAM",[980,1120,1190,1260,"refine"])):
            if case in ledger:
                continue
            peers=[a]
            directory=root/"pressure"/case
            if case=="BAM":
                m,host=direct_worker(cfg,path)
                if host!=hosts["M"]:
                    raise RuntimeError("Incorrect MacBook at Thunderbolt endpoint")
                peers.append(m)
            try:
                budget=cfg["probe_budget_s"]-sum(ledger.values())
                if budget<42:
                    raise RuntimeError("Insufficient remaining probe budget")
                command=shlex.join([b["python"],"-u","-m","examples.resnet50_hub_probe","native"])
                with (directory/"remote.log").open("ab") as log,(directory/"steps.jsonl").open("x") as steps:
                    with subprocess.Popen([*ssh_args(b),f'cd {stage_info["code"]} && exec /usr/bin/caffeinate -i {command}'],
                                          stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=log,text=True) as proc:
                        proc.stdin.write(json.dumps([cfg,peers,sizes,budget,hosts]))
                        proc.stdin.close()
                        for line in proc.stdout:
                            kind,value=json.loads(line)
                            if kind=="step":
                                steps.write(json.dumps(value)+"\n")
                                steps.flush()
                                if case == "BAM" and not (root/"loaded-rtt.json").exists():
                                    measure_links(root, "loaded")
                            elif kind=="seconds":
                                ledger[case]=value
                                save(ledger_path,ledger)
                            else:
                                save(directory/(kind+".json"),value)
                        if proc.wait():
                            raise RuntimeError(f"{case} probe failed, see {directory}/remote.log")
            finally:
                if case=="BAM":
                    worker_command(cfg["nodes"]["M"],path,"stop")
        grouped={}
        for case in ("BA","BAM"):
            for row in samples(root/"pressure"/case):
                if not row["warmup"]:
                    grouped.setdefault(tuple(row["shards"]),[]).append(row)
        decisions=[trial_summary(rr[:len(rr)//3*3]) for rr in grouped.values() if len(rr)>=3]
        candidates=[d for d in decisions if len(d["shards"])==3]
        best=max(candidates,key=lambda d:d["rate"])
        # Prefer some headroom for the laptop when the measured rates overlap.
        def stderr(d):
            return statistics.stdev(d["rates"])/math.sqrt(len(d["rates"]))
        tied=[d for d in candidates if best["rate"]-d["rate"] <= math.hypot(stderr(best),stderr(d))]
        earlier=[d for d in tied if d["mac_last_steps"] < d["steps"]/2]
        selected=max(earlier or tied,key=lambda d:d["rate"])
        save(root/"probe-summary.json",dict(trials=decisions,selected=selected))
        save(plan,dict(shards=selected["shards"],micro=[250,250,140],selection="Measured throughput and MacBook arrival margin"))
    cfg["global_batch"]=sum(read(plan)["shards"])
    save(root/"config.json",cfg)
    if not successful(root/"formal/BAM"):
        save(root/"scheduler.json",dict(running="BAM",at=time.time()))
        run_remote_group(root,"BAM")
    if not successful(root/"formal/BAM"):
        raise RuntimeError("The three-node epoch did not complete")
    save(root/"scheduler.json",dict(running=None,at=time.time()))
    verify(root)
    report(root)
    from examples.resnet50_fixed_validation import validate_checkpoints
    validate_checkpoints(root)


if __name__=="__main__" and sys.argv[1]=="native":
    import tempfile
    cfg, peers, sizes, budget, hosts=json.load(sys.stdin)
    with tempfile.TemporaryDirectory(prefix="lulouchi-hub-probe-") as tmp:
        folder=Path(tmp)
        original=os.dup(2)
        try:
            with (folder/"B.log").open("a") as log:
                os.dup2(log.fileno(),2)
                native(cfg,peers,sizes,folder,budget,hosts)
        finally:
            os.dup2(original,2)
            os.close(original)
            for file in folder.glob("*.log"):
                sys.stderr.write(file.read_text(errors="replace"))
elif __name__=="__main__" and sys.argv[1]=="run":
    run(Path(sys.argv[2]).resolve())
