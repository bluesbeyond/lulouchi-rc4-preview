"""Read fixed-group artifacts without importing Torch or touching a training process."""
import json
import time

from .train_dashboard import read


_file_rows = {}


def records(path):
    try:
        info = path.stat()
        version = (info.st_ino, info.st_size, info.st_mtime_ns)
        cached = _file_rows.get(path)
        if cached and cached[0] == version:
            return cached[1]
        with path.open("rb") as f:
            rows = [json.loads(line) for line in f if line.endswith(b"\n")]
        _file_rows[path] = version, rows
        return rows
    except (OSError,ValueError):
        return []


def milestones(rows):
    result = []
    if not rows:
        return result
    start = previous = rows[0]["begin"]
    loss_sum = 0.0
    previous_loss = 0.0
    previous_images = 0
    for row in rows:
        count = sum(row["shards"])
        loss_sum += count * row["loss"]
        images = row["offset"]
        if images // 50_000 > (images - count) // 50_000:
            elapsed = row["end"] - start
            segment = row["end"] - previous
            count_segment = images - previous_images
            result.append(dict(images=images, segment_s=row["end"] - previous, total_s=elapsed,
                               images_s=images / elapsed, loss=loss_sum / images,
                               segment_images_s=count_segment / segment,
                               segment_loss=(loss_sum - previous_loss) / count_segment))
            previous = row["end"]
            previous_loss, previous_images = loss_sum, images
    return result


def snapshot(root, *, include_followup=True):
    config = read(root / "config.json", {})
    scheduler = read(root / "scheduler.json", {})
    waiting = scheduler.get("awaiting", [])
    policy = read(root / "queue-order.json", {})
    order = policy.get("order", ["AM", "AMB", "A", "AB"])
    running = scheduler.get("running")
    display = list(dict.fromkeys(([running] if running else []) + order))
    prerequisites = policy.get("before_macbook", [])
    cooling = any(read(root / "formal" / c / "timing.json", {}).get("exit_code") != 0 for c in prerequisites)
    groups=[]
    for key in display:
        probe=root/"pressure"/key
        job=root/"formal"/key
        p_rows=records(probe/"steps.jsonl")
        f_rows=records(job/"steps.jsonl")
        rows=f_rows or p_rows
        progress=read(job/"progress.json",{})
        plan=read(root/"plans"/(key+".json"),{})
        end=read(job/"timing.json",{})
        preflight=read(job/"preflight.json",{})
        if job.is_dir():
            status=("Complete" if end.get("exit_code")==0 else "Interrupted") if end else "Training"
        elif plan:status="Waiting for training"
        elif probe.is_dir():status="Measuring allocations"
        else:status="Queued"
        if preflight and not preflight.get("ready") and not f_rows and not end:
            status="Waiting for the training process to exit and memory to stabilize"
        interrupted = end and end.get("exit_code") != 0
        if interrupted and key in scheduler.get("pending", []):
            status = "Waiting to restart from sample 0"
            progress = {}
        if key in scheduler.get("pending", []) and any(n in key for n in waiting) and not (end and end.get("exit_code") == 0):
            status = "Waiting for the node to cool down"
            if end:
                progress = {}
        if scheduler.get("power_wait") and "M" in key and key in scheduler.get("pending", []):
            status = "Waiting for AC power on the MacBook"
            if end:
                progress = {}
        if cooling and "M" in key and key != running and not (end and end.get("exit_code") == 0):
            status = "Waiting for the Studio baseline runs"
        trials=[]
        for r in p_rows:
            if r["warmup"]:continue
            trials.append(dict(step=r["step"]-1,name=r["trial"],step_s=r["step_s"],shards=r["shards"],
                               micro=r["micro"],images_s=sum(r["shards"])/r["step_s"],
                               rates=[v["count"]/(v["mps_forward_s"]+v["mps_backward_s"]+v["loader_wait_s"]) for v in r["ranks"]],
                               wait_s=r["sync_wait_s"],
                               peer_minus_root_s=(r["ranks"][1]["gradient_delivery_s"]-r["ranks"][0]["gradient_delivery_s"]
                                                  if config.get("experiment") == "studio_pair_balance" else None)))
        balance = {}
        if config.get("experiment") == "studio_pair_balance" and f_rows:
            elapsed = sum(r["sync_wait_s"] for r in f_rows)
            delivered = [r["ranks"][1]["gradient_delivery_s"] - r["ranks"][0]["gradient_delivery_s"] for r in f_rows]
            balance = dict(updates=len(delivered), root_wait_s=elapsed,
                           avg_gap_s=sum(delivered)/len(delivered), last_gap_s=delivered[-1],
                           root_first=sum(gap > 0 for gap in delivered),
                           worker_first=sum(gap < 0 for gap in delivered))
        groups.append(dict(case=key,balance=balance,status=status,plan=plan,progress=progress,preflight=preflight,last=rows[-1] if rows else {},
                           milestones=[] if interrupted else milestones(f_rows),
                           validation=read(job/"validation.json", {}),
                           trials=trials,result=read(job/"result.json",{}),timing=end,
                           source="Previous interrupted run" if interrupted else "Training" if f_rows else "Probe"))
    ledger=read(root/"probe-budget.json",{})
    if (root/"formal").is_dir():notice="The allocation is locked. Each topology starts at sample 0."
    else:notice="Separate DataLoader and MPS warm-up. Three measurements per setting. Effective batch 2,000."
    if config.get("plan_source"):
        notice="Reusing measured shards and microbatches. Each topology starts at sample 0."
    if config.get("load_reference") and not (root / "formal").is_dir():
        notice="Comparing effective batches 2,000, 2,500 and 3,125. Recording throughput, physical microbatches and peak memory."
        active = max((g for g in groups if g["last"]), key=lambda g: g["last"].get("at", 0), default=None)
        if active:
            active["status"] = "Batch-size probe"
    if config.get("experiment") == "studio_pair_balance":
        notice = "Two-Studio shard comparison. Effective batch 5,000 with 250-image microbatches. B coordinates."
    if scheduler.get("power_wait"):
        power = scheduler.get("macbook_battery", {})
        status_at = time.strftime("%H:%M", time.localtime(scheduler["at"]))
        notice = (f"MacBook power checked at {status_at}. Battery {power.get('percent', '—')}%, "
                  f"adapter {power.get('adapter_w', '—')} W. Available Studio topologies train first while it waits.")
    comparison=read(root/"comparison.json",{})
    if waiting:
        labels = {"A": "Studio A", "B": "Studio B", "M": "MacBook"}
        checks = ", ".join(labels[k] + " " + scheduler["states"][k] for k in waiting)
        notice = "At the last scheduling check: " + checks + ". Pending runs retain their logs and restart from sample 0."
        for node in waiting:
            hardware = records(root / "inventory" / (node + "-cooling-hardware.jsonl"))
            if hardware and "fans" in hardware[-1]:
                sample = hardware[-1]
                fans = sample["fans"]
                if "F0Ac" in fans and "F1Ac" in fans:
                    stamp = time.strftime("%H:%M:%S", time.localtime(sample["at"]))
                    notice += (f" {labels[node]} fan speed at {stamp}: "
                               f"{fans['F0Ac']:.0f} / {fans['F1Ac']:.0f} RPM.")
    if comparison:notice=f"{len(comparison['groups'])} training groups completed."
    else:comparison=read(root/"interim.json",{})
    if cooling:
        labels = {"A": "A solo", "B": "B solo", "AB": "A + B", "BA": "B + A", "BA-5000": "Two Studios, 2,500 each"}
        notice += " MacBook waiting for these topologies: " + ", ".join(labels[c] for c in prerequisites) + "."
    view = dict(groups=groups,now=time.time(),comparison=comparison,run=root.name,scheduler=scheduler,
                training_images=config.get("training_images", 100_000),
                global_batch=config.get("global_batch", 2_000), queue_order=order,
                micro_limits=config.get("micro_limits", {}), case_labels=policy.get("labels", {}),
                experiment=config.get("experiment"),
                validation=read(root/"validation-status.json", {}),
                budget=ledger,matching={"message":notice})

    pointer = read(root/"hub-followup.json", {}) if include_followup else {}
    if pointer:
        other = (root.parent / pointer["run"]).resolve()
        if other.parent == root.parent.resolve() and read(other/"config.json", {}).get("experiment") == "studio_hub_mac_probe":
            followup = snapshot(other, include_followup=False)
            triad = next(g for g in followup["groups"] if g["case"] == "BAM")
            view["groups"].insert(0, triad)
            view["case_labels"]["BAM"] = followup["case_labels"]["BAM"]
            view["comparison"].setdefault("gains", {}).update(followup["comparison"].get("gains", {}))
            validation = followup["validation"]
            view["validation"] = validation or {"complete": False}
            view["matching"]["message"] = ("The three-Mac run completed training and validation." if validation.get("complete") else
                "Studio 2 coordinates. Both workers send gradients directly to it.")
            view["hub"] = hub_details(other)
    return view


def hub_details(root):
    from .probe_metrics import trial_summary
    trials = []
    for group in ("BA", "BAM"):
        by_trial = {}
        for step in records(root/"pressure"/group/"steps.jsonl"):
            if not step["warmup"]:
                by_trial.setdefault(step["trial"], []).append(step)
        trials.extend(trial_summary(steps) for steps in by_trial.values())
    phases = {}
    for phase in ("idle", "loaded"):
        latency = read(root/(phase+"-rtt.json"), {})
        phases[phase] = {k:{field:v[field] for field in ("sent","received","median_ms","p95_ms")}
                         for k,v in latency.get("paths",{}).items()}
    return dict(trials=trials, rtt=phases, selected=read(root/"plans/BAM.json",{}).get("shards"))
