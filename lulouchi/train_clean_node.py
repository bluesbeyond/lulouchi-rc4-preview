"""Read-only macOS preflight. Executed locally or streamed to a paired worker."""
import hashlib
import json
import os
from pathlib import Path
import re
import socket
import subprocess
import sys
import time


def command(*args):
    return subprocess.check_output(args, text=True, errors="replace", timeout=12)


def role(executable, args):
    name = Path(executable).name.lower()
    if name == "powermetrics":
        return "power sampler", True
    if not re.fullmatch(r"python(?:[0-9.]+)?", name):
        return None, False
    words = args.split()
    while len(words) > 1 and words[1] in ("-u", "-B", "-I"):
        words.pop(1)
    if len(words)>1 and Path(words[1]).name == "asitop":
        return "asitop", True
    if (len(words)>=3 and words[-1] in ("caps","sample")
            and (words[1].endswith("/lulouchi/resource_probe.py") or words[1] == "-")):
        return "Lulouchi node telemetry", True
    if (len(words) >= 4 and "stream" in words[2:4] and
            (words[1].endswith("/lulouchi/resource_probe.py") or words[1] == "-")):
        return "Lulouchi run recorder", True
    args = words[3:] if words[1:3] == ["-m","lulouchi"] else words[2:] if len(words)>1 and Path(words[1]).name=="lulouchi" else []
    if args[:1] == ["monitor"] or args[:2] in (["train","ui"], ["train","monitor"]):
        return "Lulouchi telemetry", True
    if args[:2] in (["prepare","probe"], ["prepare","all"], ["train","fit"]):
        return "Lulouchi job supervisor", True
    if words[1:3] in (["-m", "examples.resnet50_memory_run"], ["-m", "examples.resnet50_timing"]):
        return "Lulouchi training scheduler", True
    if (words[1:4] in (["-m", "examples.resnet50_match", "full-epoch"],
                       ["-m", "examples.resnet50_match", "matrix"],
                       ["-m", "examples.resnet50_remote_group", "native"],
                       ["-m", "examples.resnet50_pair_balance", "run"],
                       ["-m", "examples.resnet50_hub_probe", "run"])
            or (len(words) >= 3 and Path(words[1]).name == "access.py"
                and "/.cache/lulouchi/" in words[1] and words[2] == "supervise")):
        return "Lulouchi job supervisor", True
    return "Python " + (Path(words[1]).name if len(words)>1 else "interpreter"), False


def reviewed_commands(observers):
    approved = set()
    for entry in observers:
        script = Path(entry["script"])
        cmd = entry["command"]
        # Match the reviewed script as an argument in the complete configured command.
        if not script.is_absolute() or f" {script} " not in f"{cmd} ":
            raise ValueError("observer script must be an absolute argument in its command")
        with script.open("rb") as source:
            if hashlib.sha256(source.read()).hexdigest() == entry["sha256"]:
                approved.add(cmd)
    return approved


def processes(ignore, observers=()):
    rows = command("/bin/ps","-axo","pid=,rss=,comm=").splitlines()
    commands = {}
    for line in command("/bin/ps","-axo","pid=,command=").splitlines():
        parts = line.strip().split(None,1)
        if len(parts)==2:
            commands[int(parts[0])] = parts[1]
    approved = reviewed_commands(observers)
    result=[]
    for line in rows:
        fields=line.strip().split(None,2)
        if len(fields)!=3:
            continue
        pid,rss,exe=fields
        if int(pid) in ignore or int(pid) not in commands:
            continue
        label,allowed=role(exe,commands[int(pid)])
        if label and not allowed and commands[int(pid)] in approved:
            label, allowed = "Reviewed observer", True
        if label:
            result.append(dict(pid=int(pid),role=label,rss_bytes=int(rss)*1024,allowed=allowed))
    return result


def snapshot(ignore, observers=()):
    vm=command("/usr/bin/vm_stat")
    page=int(re.search(r"page size of (\d+) bytes",vm)[1])
    counts={k:int(v) for k,v in re.findall(r"^([^:\n]+):\s*(\d+)\.",vm,re.M)}
    return dict(at=time.time(),pressure=int(command("/usr/sbin/sysctl","-n","kern.memorystatus_vm_pressure_level")),
                physical_free_bytes=counts["Pages free"]*page,
                available_estimate=(counts["Pages free"]+counts["Pages inactive"])*page,page_bytes=page,
                wired=counts["Pages wired down"]*page,compressed=counts["Pages occupied by compressor"]*page,
                swapins=counts["Swapins"],swapouts=counts["Swapouts"],swap=command("/usr/sbin/sysctl","-n","vm.swapusage").strip(),
                processes=processes(ignore, observers))


def idle_snapshot(app):
    from lulouchi.resource_probe import app_processes, cpu_ticks, registry, thermal_pressure

    stats = registry("AGXAccelerator").get("PerformanceStatistics", {})
    return dict(ticks=cpu_ticks(), gpu_pct=stats.get("Device Utilization %"),
                thermal=thermal_pressure(), app=app_processes(app) if app else {})


def idle_window(samples, physical, canary, app):
    reasons = []
    cpu = []
    app_cores = []
    for first, last in zip(samples, samples[1:]):
        a, b = first["idle"], last["idle"]
        if a["ticks"] and b["ticks"]:
            delta = [(y - x) % 2**32 for x, y in zip(a["ticks"], b["ticks"])]
            if sum(delta):
                cpu.append(100 * (1 - delta[2] / sum(delta)))
        elapsed = last["at"] - first["at"]
        if app and elapsed > 0:
            pids = a["app"].keys() & b["app"].keys()
            app_cores.append(sum(max(0., b["app"][p]["cpu_seconds"] - a["app"][p]["cpu_seconds"])
                                 for p in pids) / elapsed)
    gpu = [s["idle"]["gpu_pct"] for s in samples]
    if len(cpu) != len(samples) - 1 or max(cpu, default=100) > 15:
        reasons.append("system CPU utilization unavailable or above 15% during idle check")
    if any(v is None or v > 10 for v in gpu):
        reasons.append("system GPU utilization unavailable or above 10% during idle check")
    if any(s["idle"]["thermal"] != "nominal" for s in samples):
        reasons.append("thermal state unavailable or above nominal during idle check")
    free = [s["physical_free_bytes"] for s in samples]
    if max(free) - min(free) > .02 * physical:
        reasons.append("physical free memory varied by more than 2% of capacity")
    if canary["tensor_after"] != 0:
        reasons.append("MPS canary retained live tensors")
    return dict(system_cpu_pct=cpu, system_gpu_pct=gpu,
                observed_app=app, app_cpu_cores=app_cores,
                app_summed_rss_bytes=[sum(p["rss_bytes"] for p in s["idle"]["app"].values())
                                      for s in samples] if app else []), reasons


CANARY = """
import gc,json,torch
if not torch.backends.mps.is_available(): raise RuntimeError('MPS unavailable')
x=torch.ones((1024,1024),device='mps')
value=x.sum().item()
torch.mps.synchronize()
live=torch.mps.current_allocated_memory()
del x
gc.collect()
torch.mps.synchronize()
torch.mps.empty_cache()
assert value==1048576
print(json.dumps(dict(result=value,live=live,tensor_after=torch.mps.current_allocated_memory(),
                      driver_after=torch.mps.driver_allocated_memory())))
"""


def sample_node(required_gib, ignore, count, interval, observers=(), verify_idle=False, app=None, *,
                require_quiet=True):
    canary=json.loads(subprocess.check_output([sys.executable,"-c",CANARY],text=True,timeout=45))
    samples=[]
    for i in range(count):
        if i: time.sleep(interval)
        samples.append(snapshot({os.getpid(),ignore}, observers))
        if verify_idle:
            samples[-1]["idle"] = idle_snapshot(app)
    reasons=[]
    if require_quiet:
        for p in {p["pid"]:p for s in samples for p in s["processes"] if not p["allowed"]}.values():
            reasons.append(f"PID {p['pid']} {p['role']} present during sampling")
    if any(s["pressure"] != 1 for s in samples):
        reasons.append("macOS memory pressure not normal")
    if samples[-1]['swapouts']!=samples[0]['swapouts']:
        reasons.append("swap-outs increased during sampling")
    if min(s['available_estimate'] for s in samples) < required_gib*2**30:
        reasons.append(f"estimated available memory below {required_gib} GiB")
    physical = int(command("/usr/sbin/sysctl","-n","hw.memsize"))
    result = dict(host=socket.gethostname(), required_gib=required_gib, physical_bytes=physical,
                  require_quiet=require_quiet,
                  canary=canary, samples=samples)
    if verify_idle:
        result["idle_window"], extra = idle_window(samples, physical, canary, app)
        reasons.extend(extra)
    return dict(**result, reasons=reasons, ready=not reasons)


def fixed_preflight(ignore_parent=False):
    # Let managed workers and their DataLoaders drain before touching MPS.
    parent = os.getppid() if ignore_parent else 0
    active = [p for p in processes({os.getpid(), parent}) if not p["allowed"]]
    if active:
        return dict(host=socket.gethostname(), ready=False, processes=active,
                    reasons=[f"PID {p['pid']} {p['role']} still present" for p in active])
    physical = int(command("/usr/sbin/sysctl", "-n", "hw.memsize"))
    result = sample_node(.5 * physical / 2**30, parent, 3, 4)
    first, last = result["samples"][0], result["samples"][-1]
    if result["canary"]["tensor_after"] != 0:
        result["reasons"].append("MPS test tensors remained allocated after release")
    if last["compressed"] - first["compressed"] > 2**30:
        result["reasons"].append("Compressed memory grew by over 1 GiB during the idle window")
    result["ready"] = not result["reasons"]
    return result


if __name__=="__main__":
    if sys.argv[1:] in (["--fixed"], ["--fixed-parent"]):
        print(json.dumps(fixed_preflight(sys.argv[1] == "--fixed-parent")))
    else:
        args = sys.argv[1:]
        record_processes = "--record-processes" in args
        if record_processes:
            args.remove("--record-processes")
        print(json.dumps(sample_node(float(args[0]),int(args[1]),int(args[2]),float(args[3]),
                                     json.loads(args[4]) if len(args) > 4 else (),
                                     len(args) > 5 and args[5] == "idle",
                                     args[6] if len(args) > 6 else None,
                                     require_quiet=not record_processes)))
