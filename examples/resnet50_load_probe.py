"""Compare common global batches across the four fixed training topologies."""
import math
import statistics
import time

from examples.resnet50_match import node_thermals, read, save


def repartition(shards, batch):
    weights = [n * batch / sum(shards) for n in shards]
    counts = [math.floor(n) for n in weights]
    order = sorted(range(len(counts)), key=lambda i: weights[i] - counts[i], reverse=True)
    for i in order[:batch - sum(counts)]:
        counts[i] += 1
    return counts


def larger_micro(micros, factor):
    return [max(1, round(m * factor / 5) * 5) for m in micros]


def compare_load(root, cfg, record, check_capacity, hardware, deadline):
    cases = ("AM", "AMB", "AB", "A")
    reference = {case: read(root / "reference-plans" / f"{case}.json") for case in cases}
    trials = {case: [] for case in cases}
    folders = {case: root / "pressure" / case for case in cases}
    for case in cases:
        folders[case].mkdir()
        plan = reference[case]
        trials[case].append(dict(batch=sum(plan["shards"]), shards=plan["shards"], micro=plan["micro"],
                                 images_s=plan["whole_group_images_s"], full_step_s=plan["full_step_s"],
                                 peaks_GiB=plan["system_peaks_GiB"], source="immediately preceding powered probe"))

    def choose_common():
        complete = set.intersection(*[{t["batch"] for t in group} for group in trials.values()])
        comparisons = []
        for batch in sorted(complete):
            chosen = {case: max((t for t in trials[case] if t["batch"] == batch),
                                key=lambda t: t["images_s"]) for case in cases}
            projected = sum(cfg["training_images"] / t["images_s"] for t in chosen.values())
            repeats = [sum(cfg["training_images"] * t["full_step_s"][i] / batch for t in chosen.values())
                       for i in range(3)]
            comparisons.append(dict(batch=batch, epoch_sum_s=projected, repeats_s=repeats, cases=chosen))
        best = min(comparisons, key=lambda c: c["epoch_sum_s"])
        for case, t in best["cases"].items():
            save(root / "plans" / f"{case}.json", dict(shards=t["shards"], micro=t["micro"],
                 whole_group_images_s=t["images_s"], full_step_s=t["full_step_s"], replicates=3,
                 system_peaks_GiB=t["peaks_GiB"],selection="Lowest combined projected epoch time at one common tested batch"))
        formal_cfg = read(root / "config.json")
        formal_cfg["global_batch"] = best["batch"]
        save(root / "config.json", formal_cfg)
        save(root / "load-sweep.json", dict(trials=trials, common=comparisons, selected=best["batch"]))

    def measure(case, batch, micro, label):
        shards = repartition(reference[case]["shards"], batch)
        if any(s not in ("nominal", "fair") for s in node_thermals(cfg, case).values()):
            raise RuntimeError("Thermal guard stopped the load sweep on " + case)
        rows = record(case, folders[case], label, shards, micro)
        check_capacity(case, rows, micro)
        times = [r["step_s"] for r in rows]
        trial = dict(batch=batch, shards=shards, micro=micro, full_step_s=times,
                     images_s=batch / statistics.mean(times), sync_wait_s=[r["sync_wait_s"] for r in rows],
                     peaks_GiB=[max(r["ranks"][i]["system_peak_bytes"] for r in rows) / 2**30
                                for i in range(len(case))], source=label)
        trials[case].append(trial)
        print(case, label, batch, shards, micro, round(trial["images_s"],2), "images/s", flush=True)
        choose_common()
        return trial

    choose_common()
    # First isolate the global-batch effect on the heterogeneous pair. Then test
    # the same global batch with a physical microbatch increase on every node.
    measure("AM", 2500, reference["AM"]["micro"], "global-2500-original-micro")
    for case in cases:
        measure(case, 2500, larger_micro(reference[case]["micro"], 1.25), "global-2500-larger-micro")

    # Both sizes divide 50,000 exactly, including all milestone samples in time and loss.
    for case in cases:
        previous = max((t for t in trials[case] if t["batch"] == 2500), key=lambda t: t["images_s"])
        estimate = 4 * max(previous["full_step_s"]) * 3125 / 2500
        if time.time() + estimate + 8 >= deadline:
            return
        measure(case, 3125, previous["micro"], "global-3125")

    for case in cases:
        previous = trials[case][-1]
        estimate = 4 * max(previous["full_step_s"])
        if time.time() + estimate + 12 >= deadline:
            return
        micro = larger_micro(reference[case]["micro"], 1.5)
        if all(m <= hardware[k]["cap"] for k, m in zip(case, micro, strict=True)):
            measure(case, 3125, micro, "global-3125-physical-1.5x")
