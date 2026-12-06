"""Export a path-free, read-only receipt for the Studio2 exercise."""

import argparse
from contextlib import closing
from datetime import datetime, timezone
from hashlib import file_digest
from html import escape
import json
from pathlib import Path
import sqlite3
from statistics import mean


LABELS = {"local": "Studio2", "Studio1": "Studio1", "Studio2": "Studio2", "MacBook": "MacBook"}


def records(path, query, values=()):
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as database:
        return [(stamp, json.loads(payload)) for stamp, payload in database.execute(query, values)]


def fixed_rows(run, stream):
    return records(run / "training.sqlite3", "SELECT at,payload FROM records WHERE stream=? ORDER BY id", (stream,))


def verify_ranges(rows, first, stop):
    cursor = 0
    for step, row in enumerate(rows, start=1):
        if (row["step"], row[first]) != (step, cursor) or row[stop] <= cursor:
            raise ValueError(f"Duplicate or missing committed range at step {step}")
        ranks = row.get("ranks", [])
        if ranks and sum(rank["count"] for rank in ranks) != row[stop] - cursor:
            raise ValueError(f"Rank counts mismatch at step {step}")
        ranked_positions = ranks if ranks and "sample_start" in ranks[0] else []
        for rank in ranked_positions:
            if rank["sample_start"] != cursor:
                raise ValueError(f"Rank coverage mismatch at step {step}")
            cursor = rank["sample_stop"]
        if ranked_positions and cursor != row[stop]:
            raise ValueError(f"Rank coverage mismatch at step {step}")
        cursor = row[stop]
    return cursor


def digest(path):
    with path.open("rb") as source:
        return file_digest(source, "sha256").hexdigest()


def adaptive(run):
    status = json.loads((run / "adaptive-status.json").read_text())
    generations = json.loads((run / "checkpoints.json").read_text())["generations"]
    active = generations[0]
    rows = [row for _, row in records(run / "adaptive-steps.sqlite3", "SELECT step, record FROM steps ORDER BY step")]
    cursor = verify_ranges(rows, "first", "stop")
    if (len(rows), cursor) != (active["step"], active["cursor"]):
        raise ValueError("Latest generation and committed ledger disagree")
    for entry in generations:
        if digest(run / f"checkpoint-{entry['slot']}.pt") != entry["sha256"]:
            raise ValueError(f"Checkpoint digest mismatch at step {entry['step']}")
    events = run / "adaptive-events.jsonl"
    history = [json.loads(line) for line in events.read_text().splitlines()] if events.exists() else []
    return dict(phase=status["phase"], samples=cursor, updates=len(rows), checkpoint_sha256=active["sha256"],
                checkpoint_steps=[entry["step"] for entry in generations],
                effective_batches=sorted({row["effective_batch"] for row in rows}),
                physical_batches=sorted({row["physical_batch"] for row in rows}),
                events=[{key: event[key] for key in ("action", "kind", "step", "cursor", "attempt") if key in event}
                        for event in history])


def fixed(run):
    steps = fixed_rows(run, "steps")
    rows = [row for _, row in steps]
    exact = bool(rows) and "sample_start" in rows[0]
    for row in rows:
        if "sample_start" not in row:
            row["sample_start"] = row["images"] - sum(row["shards"])
            row["sample_stop"] = row["images"]
        if row["images"] != row["sample_stop"]:
            raise ValueError("Cumulative image count disagrees with the committed range")
    cursor = verify_ranges(rows, "sample_start", "sample_stop")
    stamp, status = fixed_rows(run, "state")[-1]
    result = status.get("result", {})
    checkpoint = run / "last.pt"
    return dict(phase=status["phase"], samples=cursor, updates=len(rows),
                coverage="rank_positions" if exact else "committed_counts",
                start_utc=utc(steps[0][0] - rows[0]["step_s"]) if steps else None, end_utc=utc(stamp),
                train_seconds=result.get("train_s"), images_per_second=result.get("images_s"),
                checkpoint_sha256=digest(checkpoint) if checkpoint.is_file() else None,
                events=[{key: event[key] for key in ("phase", "after_step", "next_sample", "shards", "gain", "noise")
                         if key in event} for _, event in fixed_rows(run, "elastic")])


def utc(stamp):
    return datetime.fromtimestamp(stamp, timezone.utc).isoformat(timespec="seconds")


def resources(path):
    rows = records(path, "SELECT at,payload FROM records WHERE stream='resources' ORDER BY id DESC LIMIT 12")
    return [dict(at_utc=utc(stamp), nodes=[
        dict(node=LABELS.get(node.get("name"), "Studio2" if node.get("role") == "controller" else f"Worker {index}"),
             **{key: node[key] for key in ("online", "mps_ready", "memory_available", "gpu_pct", "cpu_pct", "thermal_pressure")
                if key in node}) for index, node in enumerate(row["nodes"])
    ]) for stamp, row in reversed(rows)]


def probe(run):
    session = json.loads((run / "session.json").read_text())
    setup = fixed_rows(run, "setup")[-1][1]
    selection = json.loads((run / "selection.json").read_text())
    # The published plan adds qualification metadata to the measured trial.
    measured_selection = {key: value for key, value in selection.items()
                          if key not in ("selection_reason", "shard_probe")}
    timed = [row for _, row in fixed_rows(run, "probe-step") if not row["warmup"]]
    trials = []
    for trial, (_, row) in enumerate(fixed_rows(run, "trials"), start=1):
        steps = [step for step in timed if step["trial"] == trial]
        batch = sum(row["shards"])
        if len(steps) != row["replicates"] or any(step["shards"] != row["shards"] for step in steps):
            raise ValueError("Probe step ledger and candidate summary disagree")
        rates = [batch / step["step_s"] for step in steps]
        rank_measurements = []
        physical = row.get("physical_used_fraction")
        for index, (count, micro) in enumerate(zip(row["shards"], row["microbatches"], strict=True)):
            ranks = [step["ranks"][index] for step in steps]
            stats = dict(samples=count, share_pct=100 * count / batch, microbatch=micro,
                         load_wait_s=mean(rank["loader_wait_s"] for rank in ranks),
                         mps_compute_s=mean(rank["mps_forward_s"] + rank["mps_backward_s"] for rank in ranks),
                         gradient_arrival_s=mean(rank["gradient_delivery_s"] for rank in ranks))
            if physical is not None:
                stats["physical_peak_pct"] = 100 * physical[index]
            for counter in ("request_bytes", "response_bytes"):
                values = [rank[counter] for rank in ranks if counter in rank]
                if values:
                    stats[counter] = round(mean(values))
            rank_measurements.append(stats)
        trials.append(dict(shards=row["shards"], microbatches=row["microbatches"], effective_batch=batch,
                           images_per_second=row["images_s"], timed_updates=len(steps),
                           observed_rate_range=row.get("observed_rate_range", [min(rates), max(rates)]),
                           rate_scope="window" if "observed_rate_range" in row else "update",
                           coordinator_wait_s=row["root_wait_s"],
                           arrival_gap_s=row.get("arrival_gap_s"),
                           ranks=rank_measurements, selected=row == measured_selection, origin=row.get("origin")))
    if sum(trial["selected"] for trial in trials) != 1:
        raise ValueError("Expected one published selection in the probe ledger")
    return dict(nodes=len(selection["shards"]), manifest=session["manifest"], code_digest=session["code_digest"],
                env_key=session["env_key"], seed=session["seed"], initial_model=setup["members"][0]["model"],
                selection_reason=selection.get("selection_reason"), trials=trials)


def compare(runs, min_gain):
    measurements = [probe(run) for run in runs]
    if sorted(row["nodes"] for row in measurements) != [1, 2, 3]:
        raise ValueError("Supply one single-, one pair-, and one three-Mac probe")
    identities = {tuple(row[key] for key in ("manifest", "code_digest", "env_key", "seed", "initial_model")) for row in measurements}
    batches = {trial["effective_batch"] for row in measurements for trial in row["trials"]}
    if len(identities) != 1 or len(batches) != 1:
        raise ValueError("Compare only an identical dataset, model, seed, code, environment and effective batch")
    winners = {row["nodes"]: next(trial for trial in row["trials"] if trial["selected"]) for row in measurements}
    incumbent = 1
    for nodes in (2, 3):
        lower = winners[nodes]["observed_rate_range"][0]
        upper = winners[incumbent]["observed_rate_range"][1]
        if lower > upper * (1 + min_gain):
            incumbent = nodes
    return dict(recommended_nodes=incumbent, min_gain=min_gain, effective_batch=batches.pop(),
                measured_winners=winners, note="Short-probe recommendation. Confirm with repeated end-to-end fits.")


def probe_html(result):
    if "measured_winners" in result:
        count = result["recommended_nodes"]
        title = "Short-probe recommendation"
        trials = result["measured_winners"].values()
        note = result["note"]
    else:
        count = result["nodes"]
        title = "Short probe"
        trials = result["trials"]
        note = "Each window starts from the same initial model, with one warmup and three timed updates."
        reasons = {
            "memory_and_arrival": "The selected layout was near the configured memory target and minimized gradient arrival spread.",
            "throughput_outside_target": "No layout met the memory target band on every rank. The displayed selection had the highest measured throughput.",
            "repeatable_gain": "The selected layout cleared the configured repeatable gain threshold.",
            "retained_start": "The starting layout was retained because no alternative cleared the configured gain threshold.",
            "measured_throughput": "The selected layout had the highest measured throughput.",
        }
        if reason := reasons.get(result.get("selection_reason")):
            note = f"{note} {reason}"
    heading = f"{title} · {count} {'Mac' if count == 1 else 'Macs'}"
    cards = []
    for trial in trials:
        share = "".join(f'<span style="flex:{rank["samples"]}">{rank["share_pct"]:.3g}%</span>' for rank in trial["ranks"])
        memory = [f"{rank['physical_peak_pct']:.1f}%" if "physical_peak_pct" in rank else "Unavailable"
                  for rank in trial["ranks"]]
        ranks = "".join(
            f"<tr><th>{'Coordinator' if index == 0 else f'Worker {index}'}</th>"
            f"<td>{rank['samples']}</td><td>{rank['microbatch']}</td><td>{memory[index]}</td><td>{rank['load_wait_s']:.3f}</td>"
            f"<td>{rank['mps_compute_s']:.3f}</td><td>{rank['gradient_arrival_s']:.3f}</td></tr>"
            for index, rank in enumerate(trial["ranks"])
        )
        lower, upper = trial["observed_rate_range"]
        label = " + ".join(str(value) for value in trial["shards"])
        badge = '<span class="pick">Selected within this topology</span>' if trial["selected"] else ""
        origin = f" · {escape(trial['origin'])}" if trial.get("origin") else ""
        gap = trial.get("arrival_gap_s")
        arrival = f" · arrival gap {gap:.3f} s/update" if gap is not None else ""
        cards.append(
            f"<section><h2>{label} samples{origin} {badge}</h2>"
            f"<div class='share-label'>Sample share by rank</div><div class='share'>{share}</div>"
            f"<p><strong>{trial['images_per_second']:.3f} images/s</strong> · {trial['rate_scope']} range {lower:.3f}–{upper:.3f}"
            f" · coordinator wait {trial['coordinator_wait_s']:.3f} s/update{arrival}</p>"
            "<table><thead><tr><th>Rank</th><th>Samples</th><th>Microbatch</th><th>Mean physical peak</th>"
            f"<th>Load wait (s)</th><th>MPS compute (s)</th><th>Gradient arrival (s)</th></tr></thead><tbody>{ranks}</tbody></table></section>"
        )
    return f"""<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>{escape(heading)}</title><style>
*{{box-sizing:border-box}} body{{margin:0;background:#eef3ef;color:#142621;font:16px system-ui}}
main{{max-width:1020px;margin:auto;padding:28px 24px}} h1,h2{{margin:0}} p{{color:#405550}}
section{{border:1px solid #ccdcd4;border-radius:10px;background:#fff;padding:14px 20px;margin-top:12px}}
.share{{display:flex;overflow:hidden;border-radius:4px;margin:8px 0;font-size:12px;color:#fff;text-align:center}}
.share-label{{margin-top:8px;font-size:12px;color:#405550}}
.share span{{padding:3px;background:#216752}} .share span:nth-child(2){{background:#315f8d}}
.share span:nth-child(3){{background:#75533c}} .pick{{color:#216752;font-size:13px;font-weight:600}}
table{{width:100%;border-collapse:collapse;text-align:left;font-variant-numeric:tabular-nums}}
td,th{{padding:4px;border-bottom:1px solid #e1e9e4}} table thead{{font-size:13px}}
</style><main><h1>{escape(heading)}</h1><p>{escape(note)}</p>{''.join(cards)}</main></html>"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kind", choices=("fixed", "adaptive", "resources", "probe", "compare"))
    parser.add_argument("paths", type=Path, nargs="+")
    parser.add_argument("--expect-samples", type=int)
    parser.add_argument("--min-gain", type=float, default=0.05)
    parser.add_argument("--html", type=Path, help="Write a browser report for probe or compare")
    args = parser.parse_args()
    if not 0 <= args.min_gain < 1:
        parser.error("--min-gain must be in [0, 1)")
    if args.kind == "compare":
        result = compare(args.paths, args.min_gain)
    else:
        if len(args.paths) != 1:
            parser.error("Supply one run directory or resource database")
        reader = {"fixed": fixed, "adaptive": adaptive, "resources": resources, "probe": probe}
        result = reader[args.kind](args.paths[0])
    if args.expect_samples is not None and (result.get("samples") != args.expect_samples or result.get("phase") != "complete"):
        raise SystemExit("Run did not complete at the expected sample count")
    if args.html:
        if args.kind not in ("probe", "compare"):
            parser.error("--html is available for probe and compare")
        args.html.write_text(probe_html(result), encoding="utf-8")
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
