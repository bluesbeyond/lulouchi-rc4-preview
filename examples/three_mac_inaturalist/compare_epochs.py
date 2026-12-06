"""Compare four completed prepared iNaturalist runs without exposing machine details."""

import argparse
import json
from pathlib import Path

from inspect_run import fixed, fixed_rows


def measure(run, expected):
    plan = json.loads((run / "session.json").read_text())
    timing = json.loads((run / "timing.json").read_text())
    result = fixed(run)
    steps = [row for _, row in fixed_rows(run, "steps")]
    checkpoints = [row for _, row in fixed_rows(run, "checkpoints")]
    if (result["phase"] != "complete" or result["samples"] != expected or timing.get("exit_code") != 0
            or not checkpoints or checkpoints[-1]["cursor"] != expected
            or checkpoints[-1]["sha256"] != result["checkpoint_sha256"]):
        raise ValueError(f"{run.name} has no complete verified epoch")
    if timing.get("attempts", 1) != 1:
        raise ValueError(f"{run.name} includes recovery. Compare it separately from uninterrupted epochs.")
    setup = fixed_rows(run, "setup")[0][1]
    members = [entry["probe_fingerprint"] for entry in setup["members"]]
    contract = [plan[key] for key in ("manifest", "code_digest", "seed", "workload", "env_key")]
    contract.extend((plan["loader_workers"], setup["members"][0]["model"], sum(plan["plan"]["shards"])))
    wall = timing["process_s"]
    return contract, members, dict(samples=expected, updates=result["updates"],
                                   effective_batch=sum(plan["plan"]["shards"]),
                                   train_images_s=result["images_per_second"], elapsed_s=wall,
                                   epoch_images_s=expected / wall, last_loss=steps[-1]["loss"],
                                   checkpoint_sha256=result["checkpoint_sha256"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("solo-a", "solo-b", "pair-a", "pair-b"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--expect-samples", type=int, required=True)
    args = parser.parse_args()
    runs = [measure(path, args.expect_samples) for path in (args.solo_a, args.solo_b, args.pair_a, args.pair_b)]
    if any(contract != runs[0][0] for contract, _, _ in runs):
        parser.error("Use the same data, initial model, loader settings, software and effective batch")
    (_, first, _), (_, second, _) = runs[:2]
    roles = [members for _, members, _ in runs]
    if len(first) != 1 or len(second) != 1 or first == second or roles[2:] != [first + second, second + first]:
        parser.error("Supply both solo runs and pair runs with the corresponding Macs as coordinator")
    totals = [result for _, _, result in runs]
    if len({row["updates"] for row in totals}) != 1:
        parser.error("The epoch comparisons must perform the same number of updates")
    solo_time = min(row["elapsed_s"] for row in totals[:2])
    solo_rate = max(row["train_images_s"] for row in totals[:2])
    for pair in totals[2:]:
        pair.update(elapsed_saved_pct=100 * (1 - pair["elapsed_s"] / solo_time),
                    training_throughput_gain_pct=100 * (pair["train_images_s"] / solo_rate - 1))
    print(json.dumps(dict(zip(("solo_a", "solo_b", "pair_a", "pair_b"), totals, strict=True)), indent=2))


if __name__ == "__main__":
    main()
