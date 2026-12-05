"""Dataset-local training and measurement using the same native gradient exchange."""

from contextlib import closing
from pathlib import Path
import signal
import statistics
import sys
import time

import torch

from ..awake import prevent_idle_sleep
from ..fixed_training import ActiveGroup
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


def probe(group, cfg, store, detect):
    settings = cfg["probe"]
    sizes = cfg["initial_shards"]
    micros = cfg["initial_micro"]
    n = len(sizes)
    choices = [dict(shards=sizes, microbatches=micros), *settings.get("candidates", [])]
    refinements = settings.get("refinements", 0)
    windows = settings.get("windows", 1)
    min_gain = settings.get("min_gain", 0)
    offsets = settings.get("sample_offsets")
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
        if max(starts) + span > group.members[0]["samples"]:
            raise ValueError("The current dataset must cover four complete probe batches")
        if offsets is not None and any(right - left < span for left, right in zip(starts, starts[1:])):
            raise ValueError("Probe sample_offsets must select ordered, disjoint sample windows")
        if (refinements or min_gain) and sum(c["shards"]) != sum(sizes):
            raise ValueError("Probe refinement and gain thresholds require the same effective batch for every candidate")
    initial = {k: v.detach().to("cpu", copy=True) for k, v in group.local.model.state_dict().items()}
    seen = set()
    auto = len(choices) == 1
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
        if refinements:
            record["origin"] = candidate.get("origin", "seed")
        if windows > 1 or min_gain:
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
    selected = select_probe_plan(measured, min_gain)
    if min_gain:
        store.append("probe-verdict", dict(min_gain=min_gain, measured_candidates=len(measured),
                                         kept_baseline=selected is measured[0], shards=selected["shards"]))
    return selected


def fit(group, cfg, store, folder, detect):
    plan = cfg["plan"]
    opt = group.local.spec.optimizer(group.local.params)
    total = group.members[0]["samples"]
    offset = step = 0
    loss_sum = 0.0
    loss_units = 0
    begin = None
    last_milestone = 0.0
    for shards, count in sections(total, plan["shards"]):
        group.configure(shards, plan["microbatches"], count * sum(shards), offset=offset)
        for _ in range(count):
            if begin is None:
                begin = time.monotonic()
            row = update(group, opt, detect)
            step += 1
            offset += sum(shards)
            units = row.get("loss_units", sum(shards))
            loss_units += units
            loss_sum += row["loss"] * units
            elapsed = time.monotonic() - begin
            row.update(
                step=step,
                images=offset,
                train_s=elapsed,
                images_s=offset / elapsed,
                train_loss=loss_sum / loss_units,
            )
            store.append("steps", row)
            if offset == total or offset // 50_000 != (offset - sum(shards)) // 50_000:
                tmp = folder / "checkpoint.tmp"
                torch.save(
                    dict(
                        model=group.local.model.state_dict(),
                        optimizer=opt.state_dict(),
                        images=offset,
                        step=step,
                        plan=plan,
                        manifest=cfg["manifest"],
                        initial=group.members[0]["model"],
                    ),
                    tmp,
                )
                tmp.replace(folder / "last.pt")
                store.append(
                    "milestones",
                    dict(
                        images=offset,
                        train_s=elapsed,
                        segment_s=elapsed - last_milestone,
                        train_loss=loss_sum / loss_units,
                    ),
                )
                last_milestone = elapsed
    return dict(
        images=offset,
        steps=step,
        train_loss=loss_sum / loss_units,
        train_s=elapsed,
        images_s=offset / elapsed,
    )


def run(action, folder):
    from ..monitoring.run_resources import recording
    from ..pool_config import read_config

    cfg = load(folder / "session.json")
    nodes = cfg["peers"]
    if "elastic" in cfg:
        nodes = read_config(cfg["elastic"]["pool"], all_workers=True)["cluster"]["workers"]
    with recording(folder, nodes, cfg.get("monitoring")):
        return _run(action, folder, cfg)


def _run(action, folder, cfg):
    start = time.monotonic()
    store = MetricsLog(folder / "training.sqlite3")
    store.append("state", dict(phase="starting", action=action))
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
                    best = select_probe_plan(completed, cfg["probe"].get("min_gain", 0))
                finally:
                    signal.setitimer(signal.ITIMER_REAL, 0)
                save(folder / "selection.json", best)
            elif "elastic" in cfg:
                from .elastic import fit_elastic
                result = fit_elastic(group, cfg, store, folder, detect)
            else:
                result = fit(group, cfg, store, folder, detect)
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
        store.append("state", dict(phase="failed", action=action, error=str(exc)))
        raise
    finally:
        if action == "probe":
            signal.setitimer(signal.ITIMER_REAL, 0)


if __name__ == "__main__":
    run(sys.argv[1], Path(sys.argv[2]))
