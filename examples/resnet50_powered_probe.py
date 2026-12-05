"""Re-match fixed groups on external power with direct full-step partition comparisons."""
import statistics
import time

from examples.resnet50_match import BATCH, mean_plan, node_thermals, parts, read, save


def compare_partitions(case, baseline, micros, rows):
    """Rank distinct neighbouring partitions from the measured service and delivery times."""
    costs = mean_plan(rows, case)["means"]

    def finish(shards):
        times = []
        for count, micro, cost in zip(shards, micros, costs, strict=True):
            tail = count % micro
            effective = count + max(0, .25 * micro - tail) if tail else count
            times.append(effective * cost["service_s_per_image"] + cost["fixed_delivery_s"])
        return max(times)

    choices = [p for p in parts(BATCH // 50, len(case), 50) if list(p) != list(baseline)]
    return sorted(choices, key=finish)


def rematch(root, cfg, record, check_capacity, hardware, deadline):
    # Reserve time for the controls and remote worker teardown.
    reserve = {"AM": 170, "AMB": 95, "AB": 42, "A": 2}
    counts = {"AM": 4, "AMB": 3, "AB": 2, "A": 1}
    for case in ("AM", "AMB", "AB", "A"):
        folder = root / "pressure" / case
        folder.mkdir()
        reference = read(root / "reference-plans" / (case + ".json"))
        micro, baseline = reference["micro"], reference["shards"]
        if any(state not in ("nominal", "fair") for state in node_thermals(cfg, case).values()):
            raise RuntimeError(f"Node thermal state unsuitable for {case} matching")
        if "M" in case:
            tiers = []
            for fraction in (.5, 1.0):
                shape = [max(1, round(n*fraction)) for n in micro]
                pressure = record(case, folder, f"pressure-{len(tiers)+1}", shape, shape)
                check_capacity(case, pressure, shape)
                tiers.append(dict(micro=shape, rows=pressure,
                                  rate=sum(shape) / statistics.mean(r["step_s"] for r in pressure)))
                save(folder / "tiers.json", tiers)

        tested = []
        candidates = [tuple(baseline)]
        while candidates and len(tested) < counts[case]:
            if tested:
                estimate = 4 * max(tested[0]["full_step_s"]) + 3
                if time.time() + estimate > deadline - reserve[case]:
                    break
            shards = list(candidates.pop(0))
            rows = record(case, folder, f"global-{len(tested)+1}", shards, micro)
            check_capacity(case, rows, micro)
            durations = [row["step_s"] for row in rows]
            trial = dict(shards=shards, micro=micro, full_step_s=durations,
                         whole_group_images_s=BATCH / statistics.mean(durations),
                         means=mean_plan(rows, case)["means"], replicates=len(rows),
                         sync_wait_s=[r["sync_wait_s"] for r in rows],
                         system_peaks_GiB=[max(r["ranks"][i]["system_peak_bytes"] for r in rows)/2**30
                                           for i in range(len(case))])
            tested.append(trial)
            if len(tested) == 1:
                candidates = compare_partitions(case, baseline, micro, rows)
            best = max(tested, key=lambda candidate: candidate["whole_group_images_s"])
            save(root / "plans" / (case + ".json"), dict(
                best, full_candidates=tested, original_shards=baseline, reference=cfg["probe_reference"],
                selection="Highest aggregate throughput of three timed full steps at identical microbatch sizes",
                capacity={k: hardware[k].copy() for k in case}))
            print(case, "tested", shards, micro, round(trial["whole_group_images_s"], 2),
                  "images/s", flush=True)
