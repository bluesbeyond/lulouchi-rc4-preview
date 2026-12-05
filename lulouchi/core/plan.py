"""Validate and size fixed-membership gradient partitions."""

import math
import statistics


def vector(values, n, label):
    if not isinstance(values, list) or len(values) != n or any(type(v) != int or v < 1 for v in values):
        raise ValueError(f"{label} requires one positive integer per Mac (coordinator first)")
    return values


def distribute(total, weights):
    # Reserve one sample per rank, then distribute by largest remainder.
    if total < len(weights):
        raise ValueError("Too few samples to engage every node")
    rest = total - len(weights)
    scaled = [rest * w / sum(weights) for w in weights]
    sizes = [1 + math.floor(v) for v in scaled]
    for i in sorted(range(len(weights)), key=lambda i: scaled[i] - math.floor(scaled[i]), reverse=True)[
        : total - sum(sizes)
    ]:
        sizes[i] += 1
    return sizes


def sections(samples, shards):
    total = sum(shards)
    steps, tail = divmod(samples, total)
    if tail and tail < len(shards) and steps:
        steps -= 1
        tail += total
    if steps:
        yield shards, steps
    if tail > total:
        yield distribute(tail - len(shards), shards), 1
        yield [1] * len(shards), 1
    elif tail:
        yield distribute(tail, shards), 1


def retune(rows, shards):
    ranks = list(zip(*(r["ranks"] for r in rows)))
    arrivals = [statistics.mean(v["gradient_delivery_s"] for v in rank) for rank in ranks]
    slopes = [
        statistics.mean(
            (v["mps_forward_s"] + v["mps_backward_s"] + v["loader_wait_s"]) / v["count"] for v in rank
        )
        for rank in ranks
    ]
    slopes = [max(1e-8, s) for s in slopes]
    target = sum(a / s for a, s in zip(arrivals, slopes)) / sum(1 / s for s in slopes)
    return distribute(
        sum(shards), [max(1, n + (target - a) / s) for n, a, s in zip(shards, arrivals, slopes)]
    )


def refine(rows, trial, seen):
    """Suggest an unmeasured fixed-batch split around the measured winner."""
    shards, micro = trial["shards"], trial["microbatches"]

    def candidate(split):
        sizes = [min(count, size) for count, size in zip(split, micro, strict=True)]
        if (tuple(split), tuple(sizes)) not in seen:
            return dict(shards=split, microbatches=sizes, origin="refinement")
        return None

    estimated = candidate(retune(rows, shards))
    if estimated:
        return estimated
    fastest_first = sorted(range(len(shards)), key=trial["arrival_s"].__getitem__)
    for moved in range(1, max(shards)):
        for donor in reversed(fastest_first):
            for receiver in fastest_first:
                if receiver == donor or shards[donor] <= moved:
                    continue
                split = list(shards)
                split[donor] -= moved
                split[receiver] += moved
                if proposal := candidate(split):
                    return proposal
    return None


def microbatch_layout(plan, count):
    """Assign the real batch to one or two ranks, including a smaller tail."""
    batch, requested, shares = plan["batch"], plan["micro"], plan["shares"]
    if (type(batch) is not int or batch <= 0 or not isinstance(shares, (list, tuple))
            or not 1 <= len(shares) <= 2 or any(type(size) is not int or size <= 0 for size in shares)
            or sum(shares) != batch):
        raise ValueError("Expected a positive effective batch and one or two shards that sum to it")
    micros = [requested] * len(shares) if type(requested) is int else requested
    if (not isinstance(micros, (list, tuple)) or len(micros) != len(shares)
            or any(type(m) is not int or m < 1 for m in micros)):
        raise ValueError("Specify a positive microbatch size for each active rank")
    if type(count) is not int or not 0 < count <= batch:
        raise ValueError("The actual batch must be within the effective batch")
    align = plan.get("align_micro", False)
    common = micros[0]
    if align and (len(set(micros)) != 1 or any(s % common for s in shares[:-1])):
        raise ValueError("Each rank boundary must coincide with the common native microbatch boundary")
    if count == batch:
        sizes = list(shares)
    elif len(shares) == 1 or count == 1 or (align and count <= common):
        sizes = [count]
    else:
        cut = max(1, min(count - 1, round(count * shares[0] / batch)))
        if align:
            cut = max(common, min((count-1)//common * common, round(cut/common)*common))
        sizes = [cut, count-cut]
    return sizes, [min(m, size) for m, size in zip(micros, sizes)]
