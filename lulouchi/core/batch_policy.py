"""Memory hysteresis and conservative, measured admission of larger physical batches."""
import math
import statistics


def validate(cfg):
    sizes = cfg["batch_sizes"]
    if (not isinstance(sizes, list) or not sizes or any(type(x) is not int or x < 1 for x in sizes)
            or sizes != sorted(set(sizes))):
        raise ValueError("batch_sizes must be strictly increasing positive integers")
    if type(cfg.get("initial_batch", sizes[0])) is not int or cfg.get("initial_batch", sizes[0]) not in sizes:
        raise ValueError("initial_batch must be a candidate batch size")
    effective = cfg["global_batch"]
    if effective != "adaptive" and (type(effective) is not int or effective < sizes[-1]):
        raise ValueError("global_batch must cover the largest physical batch or be 'adaptive'")
    for key in ("samples_per_epoch", "epochs", "checkpoint_steps", "stable_windows"):
        if type(cfg[key]) is not int or cfg[key] < 1:
            raise ValueError(f"{key} must be a positive integer")
    if type(cfg["max_retries"]) is not int or cfg["max_retries"] < 0:
        raise ValueError("max_retries must be a nonnegative integer")
    if not 0 <= cfg["stop_free"] < cfg["shrink_free"] < cfg["grow_free"] < 1:
        raise ValueError("Require stop_free < shrink_free < grow_free, as fractions of physical memory")
    if not 0 <= cfg["min_gain"] < 1:
        raise ValueError("min_gain must be a fraction between 0 and 1")
    clip = cfg.get("clip_grad_norm")
    if clip is not None and (type(clip) not in (float,int) or not math.isfinite(clip) or clip <= 0):
        raise ValueError("clip_grad_norm must be finite and positive")


def initial_policy(cfg):
    index = cfg["batch_sizes"].index(cfg.get("initial_batch", cfg["batch_sizes"][0]))
    return dict(index=index, ceiling=len(cfg["batch_sizes"])-1, stable=[], trial=None)


def measure(times):
    # Each entry is time per sample, so different effective batches can be compared.
    return dict(n=len(times), mean=statistics.mean(times), variance=statistics.variance(times))


def combine(windows):
    count = sum(w["n"] for w in windows)
    mean = sum(w["mean"] * w["n"] for w in windows) / count
    ss = sum((w["n"] - 1) * w["variance"] + w["n"] * (w["mean"] - mean)**2 for w in windows)
    return mean, math.sqrt(ss / ((count-1) * count))


def shrink(policy, *, cap):
    old = policy["index"]
    if cap:
        policy["ceiling"] = min(policy["ceiling"], old - 1)
    policy.update(index=max(0,old-1), stable=[], trial=None)


def observe(policy, cfg, free, samples):
    """Run only at a successful update boundary; record one decision with each checkpoint."""
    if free < cfg["shrink_free"]:
        if policy["index"]:
            shrink(policy, cap=False)
            return "memory_decrease"
        policy.update(stable=[], trial=None)
        return "hold_minimum"
    if len(samples) < 3 or free < cfg["grow_free"]:
        policy["stable"] = []
        return "hold"
    summary = measure(samples)
    trial = policy["trial"]
    if trial:
        trial["observations"].append(summary)
        if len(trial["observations"]) < cfg["stable_windows"]:
            return "measuring"
        baseline, se0 = combine(trial["baseline"])
        candidate, se1 = combine(trial["observations"])
        gain = baseline / candidate - 1
        noise = 2 * math.hypot(se0/baseline, se1/candidate)
        if gain <= max(cfg["min_gain"], noise):
            shrink(policy, cap=True)
            return "throughput_revert"
        policy.update(stable=[], trial=None)
        return "admitted"
    if policy["index"] == policy["ceiling"]:
        return "hold"
    policy["stable"].append(summary)
    if len(policy["stable"]) >= cfg["stable_windows"]:
        policy["trial"] = dict(baseline=policy["stable"], observations=[])
        policy.update(stable=[], index=policy["index"]+1)
        return "trial_increase"
    return "observing"
