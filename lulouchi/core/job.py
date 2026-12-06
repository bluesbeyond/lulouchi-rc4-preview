"""Dataset-local training and measurement using the same native gradient exchange."""

from contextlib import closing
from pathlib import Path
import signal
import statistics
import sys
import time

import torch

from ..awake import prevent_idle_sleep
from ..fixed_training import ActiveGroup, ResourceGuardError
from ..monitoring.metrics_log import MetricsLog
from ..job_files import load, save
from .plan import refine, retune, sections, vector
from ..resource_probe import thermal_pressure


def update(group, opt, detect):
    begin = time.perf_counter()
    opt.zero_grad(set_to_none=True)
    row = group.backward()
    group.local.coordinator_memory("after_gradient_merge", row["ranks"][0])
    opt.step()
    torch.mps.synchronize()
    group.local.coordinator_memory("after_optimizer_before_publication", row["ranks"][0])
    if failed := detect():
        raise RuntimeError(f"Metal command buffer failure in {failed}")
    row.update(
        step_s=time.perf_counter() - begin, at=time.time(), shards=list(group.shards), micro=group.micro
    )
    return row


def select_probe_plan(trials, min_gain):
    if not min_gain:
        return max(trials, key=lambda row: row["images_s"])
    baseline, *alternatives = trials
    threshold = baseline["observed_rate_range"][1] * (1 + min_gain)
    eligible = [row for row in alternatives if row["observed_rate_range"][0] > threshold]
    return max(eligible, key=lambda row: row["images_s"], default=baseline)


def select_workload_plan(trials, cfg):
    settings = cfg["probe"]
    target = cfg.get("physical_memory_target")
    min_gain = settings.get("min_gain", 0)
    if min_gain:
        selected = select_probe_plan(trials, min_gain)
        return dict(selected, selection_reason="retained_start" if selected is trials[0] else "repeatable_gain")
    if target is None:
        return dict(select_probe_plan(trials, 0), selection_reason="measured_throughput")
    nearby = [row for row in trials if row.get("physical_used_fraction")
              and all(abs(value - target) <= .05 for value in row["physical_used_fraction"])]
    if nearby:
        selected = min(nearby, key=lambda row: (row["arrival_gap_s"], row["root_wait_s"], -row["images_s"]))
    else:
        selected = select_probe_plan(trials, 0)
    return dict(selected, selection_reason="memory_and_arrival" if nearby else "throughput_outside_target")


def probe_memory(rows, ranks):
    """Return the per-rank mean and maximum of the timed physical peaks."""
    averages, maximums = [], []
    for rank in range(ranks):
        peaks = []
        for row in rows:
            reading = row["ranks"][rank]
            samples = [reading.get("memory", {}), *reading.get("samples", [])]
            fractions = [sample["physical_free_fraction"] for sample in samples
                         if "physical_free_fraction" in sample]
            if not fractions:
                return None
            peaks.append(1 - min(fractions))
        averages.append(statistics.mean(peaks))
        maximums.append(max(peaks))
    return averages, maximums


def probe(group, cfg, store, detect):
    settings = cfg["probe"]
    sizes = cfg["initial_shards"]
    micros = cfg["initial_micro"]
    n = len(sizes)
    required = cfg.get("require_shard_probe", False)
    choices = [dict(shards=sizes, microbatches=micros), *settings.get("candidates", [])]
    auto = len(choices) == 1
    refinements = settings.get("refinements", 0)
    samples = group.members[0]["samples"]
    repeat = required and "sample_offsets" not in settings and samples >= 8 * sum(sizes)
    windows = settings.get("windows", 2 if repeat else 1)
    min_gain = settings.get("min_gain", 0)
    offsets = settings.get("sample_offsets", [0, samples // 2] if repeat and windows == 2 else None)
    if type(refinements) is not int or not 0 <= refinements <= 8:
        raise ValueError("Probe refinements must be an integer between 0 and 8")
    if type(windows) is not int or not 1 <= windows <= 3:
        raise ValueError("Probe windows must be an integer between 1 and 3")
    if type(min_gain) not in (int, float) or not 0 <= min_gain < 1:
        raise ValueError("Probe min_gain must be in [0, 1)")
    if offsets is not None and (not isinstance(offsets, list) or len(offsets) != windows
                                or any(type(offset) is not int or offset < 0 for offset in offsets)):
        raise ValueError("Probe sample_offsets requires a nonnegative offset per window")
    starts = offsets if offsets is not None else [0] * windows
    for c in choices:
        vector(c["shards"], n, "probe shards")
        vector(c["microbatches"], n, "probe microbatches")
        if any(m > cap for m, cap in zip(c["microbatches"], cfg["micro_limits"].values())):
            raise ValueError("Candidate exceeds a configured microbatch limit")
        span = 4 * sum(c["shards"])
        if max(starts) + span > samples:
            raise ValueError("The current dataset must cover four complete probe batches")
        if offsets is not None and any(right - left < span for left, right in zip(starts, starts[1:])):
            raise ValueError("Probe sample_offsets must select ordered, disjoint sample windows")
        if (required or refinements or min_gain) and sum(c["shards"]) != sum(sizes):
            raise ValueError("Shard comparisons require the same effective batch for every candidate")
    if required and sum(sizes) > n and all(c["shards"] == sizes for c in choices):
        donor = max(range(n), key=sizes.__getitem__)
        receiver = min((i for i in range(n) if i != donor), key=sizes.__getitem__)
        alternative = list(sizes)
        moved = max(1, sizes[donor] // 16)
        alternative[donor] -= moved
        alternative[receiver] += moved
        choices.append(dict(shards=alternative,
                            microbatches=[min(m, s) for m, s in zip(micros, alternative)],
                            origin="estimated"))
    initial = {k: v.detach().to("cpu", copy=True) for k, v in group.local.model.state_dict().items()}
    seen = set()
    position = 0
    remaining = refinements
    best = None
    best_rows = None
    measured = []
    while position < len(choices) or remaining:
        if position == len(choices):
            proposal = refine(best_rows, best, seen)
            if proposal is None:
                break
            choices.append(proposal)
            remaining -= 1
        candidate = choices[position]
        position += 1
        shards, micro = candidate["shards"], candidate["microbatches"]
        key = tuple(shards), tuple(micro)
        if key in seen:
            continue
        seen.add(key)
        rr = []
        repeats = []
        for window, offset in enumerate(starts, 1):
            receipts = group.clear_trial_cache(cfg.get("seed", 197))
            store.append("mps-cleanup", dict(reason="probe_window", trial=len(seen), window=window, ranks=receipts))
            group.local.model.load_state_dict(initial)
            opt = group.local.spec.optimizer(group.local.params)
            group.configure(shards, micro, 4 * sum(shards), offset=offset)
            for step in range(4):
                row = update(group, opt, detect)
                store.append("probe-step", dict(row, warmup=step == 0, trial=len(seen), window=window,
                                                sample_offset=offset))
                if step:
                    rr.append(row)
            del opt
            repeats.append(3 * sum(shards) / sum(r["step_s"] for r in rr[-3:]))
        rate = len(rr) * sum(shards) / sum(r["step_s"] for r in rr)
        record = dict(
            shards=shards,
            microbatches=micro,
            images_s=rate,
            replicates=len(rr),
            root_wait_s=statistics.mean(r["sync_wait_s"] for r in rr),
            arrival_s=[
                statistics.mean(r["ranks"][i]["gradient_delivery_s"] for r in rr) for i in range(n)
            ],
            peak_bytes=[max(r["ranks"][i]["system_peak_bytes"] for r in rr) for i in range(n)],
        )
        arrivals = [[rank["gradient_delivery_s"] for rank in row["ranks"]] for row in rr]
        record["arrival_gap_s"] = statistics.mean(max(rank) - min(rank) for rank in arrivals)
        if memory := probe_memory(rr, n):
            record["physical_used_fraction"], record["max_physical_used_fraction"] = memory
        if refinements:
            record["origin"] = candidate.get("origin", "seed")
        record.update(window_images_s=repeats, observed_rate_range=[min(repeats), max(repeats)])
        store.append("trials", record)
        measured.append(record)
        if best is None or record["images_s"] > best["images_s"]:
            best, best_rows = record, rr
        if auto and len(seen) == 1:
            balanced = retune(rr, shards)
            choices.append(dict(shards=balanced, microbatches=micro, origin="estimated"))
            target_micro = micro
            while True:
                larger = [
                    min(cap, shard, max(old + 1, round(1.5 * old)))
                    for cap, shard, old in zip(cfg["micro_limits"].values(), balanced, target_micro)
                ]
                if larger == target_micro:
                    break
                choices.append(dict(shards=balanced, microbatches=larger, origin="estimated"))
                target_micro = larger
    selected = select_workload_plan(measured, cfg)
    if min_gain:
        store.append("probe-verdict", dict(min_gain=min_gain, measured_candidates=len(measured),
                                         kept_baseline=selected["selection_reason"] == "retained_start",
                                         shards=selected["shards"]))
    return selected


def fit(group, cfg, store, folder, detect, *, resume=False):
    from .balance import Balance
    from .fixed_resume import FitCheckpoints

    probe_plan = cfg["plan"]
    active = dict(probe_plan)
    opt = group.local.spec.optimizer(group.local.params)
    total = group.members[0]["samples"]
    step = cursor = loss_units = 0
    loss_sum = 0.0
    prior_time = elapsed = last_milestone = 0.0
    checkpoints = FitCheckpoints(folder, cfg, group, opt, store)
    if resume:
        saved = checkpoints.restore()
        step, cursor, active = saved["step"], saved["cursor"], saved["plan"]
        loss_sum, loss_units = saved["loss_sum"], saved["loss_units"]
        prior_time = elapsed = saved["train_s"]
        last_milestone = saved["last_milestone"]

    def save_checkpoint():
        stable = active
        if balance and balance.trial:
            stable = dict(probe_plan, shards=balance.trial["shards"], microbatches=balance.trial["microbatches"])
        checkpoints.commit(dict(step=step, cursor=cursor, loss_sum=loss_sum, loss_units=loss_units,
                                train_s=elapsed, last_milestone=last_milestone), stable)

    policy = cfg.get("dynamic_balance")
    balance = Balance(policy, cfg.get("physical_memory_target", .60), active["shards"],
                      active["microbatches"]) if policy else None
    if not resume:
        save_checkpoint()
    count = 0
    begin = time.monotonic()
    while cursor < total:
        if count == 0:
            shards, count = next(sections(total - cursor, active["shards"]))
            micros = [min(m, s) for m, s in zip(active["microbatches"], shards, strict=True)]
            group.configure(shards, micros, count * sum(shards), offset=cursor)
        row = update(group, opt, detect)
        start = cursor
        step += 1
        cursor += sum(shards)
        count -= 1
        units = row.get("loss_units", sum(shards))
        loss_units += units
        loss_sum += row["loss"] * units
        elapsed = prior_time + time.monotonic() - begin
        row.update(step=step, images=cursor, sample_start=start, sample_stop=cursor,
                   train_s=elapsed, images_s=cursor / elapsed, train_loss=loss_sum / loss_units)
        store.append("steps", row)
        if balance and shards == active["shards"]:
            for event in balance.observe(row, allow_change=total - cursor >= sum(shards)):
                store.append("balance", dict(event, after_step=step, next_sample=cursor))
            if (balance.shards, balance.micros) != (active["shards"], active["microbatches"]):
                active = dict(probe_plan, shards=balance.shards, microbatches=balance.micros)
                count = 0
        milestone = cursor == total or cursor // 50_000 != start // 50_000
        if milestone:
            store.append("milestones", dict(step=step, images=cursor, train_s=elapsed,
                                           segment_s=elapsed - last_milestone, train_loss=loss_sum / loss_units))
            last_milestone = elapsed
        if milestone or step % cfg.get("checkpoint_steps", 25) == 0:
            save_checkpoint()
    return dict(
        images=cursor,
        steps=step,
        train_loss=loss_sum / loss_units,
        train_s=elapsed,
        images_s=cursor / elapsed,
    )


def run(action, folder, *, resume=False):
    from ..monitoring.run_resources import recording
    from ..pool_config import read_config

    cfg = load(folder / "session.json")
    nodes = cfg["peers"]
    if "elastic" in cfg:
        nodes = read_config(cfg["elastic"]["pool"], all_workers=True)["cluster"]["workers"]
    from contextlib import nullcontext
    from .fixed_resume import fit_lock

    lease = fit_lock(folder) if action == "fit" else nullcontext()
    with lease, recording(folder, nodes, cfg.get("monitoring")):
        return _run(action, folder, cfg, resume=resume)


def _run(action, folder, cfg, *, resume=False):
    start = time.monotonic()
    store = MetricsLog(folder / "training.sqlite3")
    store.append("state", dict(phase="starting", action=action, resume=resume))
    try:
        from ..train_preflight import check

        pool = folder / "preflight-pool.json"
        save(pool, dict(cluster=dict(workers=cfg["peers"])))
        preflight = cfg.get("preflight", {})
        check(pool, preflight.get("required_free_gib"), folder / "preflight.json",
              observer_commands=preflight.get("observer_commands"),
              require_quiet=preflight.get("require_quiet", True))
        if action == "probe":

            def timeout(*_):
                raise TimeoutError("Dataset probe reached its wall-time budget")

            seconds = cfg["probe"].get("seconds", 360)
            if type(seconds) not in (float, int) or not 0 < seconds <= 600:
                raise ValueError("Probe seconds must be in (0, 600]")
            signal.signal(signal.SIGALRM, timeout)
            signal.setitimer(signal.ITIMER_REAL, seconds)
            cfg["probing"] = True
            cfg["probe_only"] = True
        elif action == "fit":
            cfg["audit_positions"] = True
        if thermal_pressure() in ("serious", "critical"):
            raise RuntimeError("Local thermal pressure is too high for training")
        from ..metal import metal_failures

        detect = metal_failures(
            [folder / "coordinator.log", *(folder / (n["name"] + ".log") for n in cfg["peers"])]
        )
        with prevent_idle_sleep(), closing(ActiveGroup(cfg, cfg["peers"], folder)) as group:
            if "mps_cleanup" in cfg and any(m.get("mps_cleanup") != cfg["mps_cleanup"] for m in group.members):
                raise ValueError("All participating ranks must support the selected MPS cleanup policy")
            if qualified := cfg.get("qualification"):
                from ..prepare.qualification import verify_members
                verify_members(cfg["names"], group.members, qualified)
            size = group.members[0]["samples"]
            if size < max(3, len(group.members)):
                raise ValueError("Dataset is too small for the configured pool")
            store.append(
                "setup", dict(members=group.members, loaders=group.prime_loaders(min(32, size // 3)))
            )
            store.append("state", dict(action=action, phase="running"))
            timed_out = False
            if action == "probe":
                try:
                    best = probe(group, cfg, store, detect)
                except TimeoutError:
                    timed_out = True
                    completed = store.latest("trials")
                    if not completed:
                        raise
                    best = select_workload_plan(completed, cfg)
                finally:
                    signal.setitimer(signal.ITIMER_REAL, 0)
                if cfg.get("require_shard_probe"):
                    from ..prepare.qualification import measured_shards
                    candidates = store.latest("trials", 10_000)
                    splits = sorted({tuple(row["shards"]) for row in candidates})
                    best = dict(best, shard_probe=dict(splits=[list(split) for split in splits],
                                                      candidates=candidates, timed_out=timed_out))
                    if not measured_shards(cfg, best):
                        raise RuntimeError("Short probe did not finish the required measured shard comparison")
                save(folder / "selection.json", best)
            elif "elastic" in cfg:
                from .elastic import fit_elastic
                result = fit_elastic(group, cfg, store, folder, detect)
            else:
                result = fit(group, cfg, store, folder, detect, resume=resume)
            if cfg.get("mps_cleanup") == "benchmark":
                from ..mps_cleanup import record_job_finish
                record_job_finish(group, store, timed_out=timed_out)
        store.append(
            "state",
            dict(
                phase="complete",
                action=action,
                process_s=time.monotonic() - start,
                result=best if action == "probe" else result,
            ),
        )
    except BaseException as exc:
        phase = "interrupted" if isinstance(exc, KeyboardInterrupt) else "failed"
        if isinstance(exc, (EOFError, ConnectionError, TimeoutError)):
            kind = "link"
        elif isinstance(exc, (ResourceGuardError, torch.OutOfMemoryError)):
            kind = "resource"
        else:
            kind = "training"
        store.append("state", dict(phase=phase, action=action, error=str(exc), failure_kind=kind))
        raise
    finally:
        if action == "probe":
            signal.setitimer(signal.ITIMER_REAL, 0)


if __name__ == "__main__":
    run(sys.argv[1], Path(sys.argv[2]), resume="--resume" in sys.argv[3:])
