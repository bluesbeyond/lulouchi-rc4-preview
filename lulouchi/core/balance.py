"""Trial and verify small changes to a synchronous, fixed-membership plan."""

from collections import deque
from statistics import median


def balance_settings(value):
    if value is False:
        return None
    defaults = dict(window=5, excess_updates=3, excess_seconds=15, recovery_margin=0.02)
    if value is True:
        return defaults
    if not isinstance(value, dict) or set(value) - defaults.keys():
        raise ValueError("training.dynamic_balance must be a boolean or a table of balance settings")
    settings = defaults | value
    window, count = settings["window"], settings["excess_updates"]
    seconds, margin = settings["excess_seconds"], settings["recovery_margin"]
    if (type(window) is not int or not 3 <= window <= 30 or type(count) is not int
            or not 2 <= count <= window or type(seconds) not in (int, float) or not 0 < seconds <= 600
            or type(margin) not in (int, float) or not 0 < margin < .1):
        raise ValueError("Invalid duration, frequency, or recovery margin in training.dynamic_balance")
    return settings


def readings(row, line, since):
    peaks, warnings, durations = [], [], []
    for i, rank in enumerate(row["ranks"]):
        capture = sorted([rank["memory"], *rank["samples"]], key=lambda reading: reading["at"])
        occupy = [1 - reading["physical_free_fraction"] for reading in capture]
        high = [used >= line or reading["pressure"] == 2 for used, reading in zip(occupy, capture)]
        for reading, over in zip(capture, high):
            if not over:
                since[i] = None
            elif since[i] is None or reading["at"] < since[i]:
                since[i] = reading["at"]
        peaks.append(max(occupy))
        warnings.append(any(high))
        durations.append(0. if since[i] is None else capture[-1]["at"] - since[i])
    return peaks, warnings, durations


def summarize(rows):
    rank_count = len(rows[0]["peaks"])
    return dict(
        peak=[median(row["peaks"][i] for row in rows) for i in range(rank_count)],
        high=[sum(row["warnings"][i] for row in rows) for i in range(rank_count)],
        latest=max(range(rank_count), key=lambda i: median(row["arrivals"][i] for row in rows)),
        arrivals=[median(row["arrivals"][i] for row in rows) for i in range(rank_count)],
        coordinator_wait=median(row["coordinator_wait"] for row in rows),
        arrival_gap=median(row["arrival_gap"] for row in rows),
        transfer=[median(row["transfer"][i] for row in rows) for i in range(rank_count)],
        step_seconds=median(row["step_seconds"] for row in rows),
    )


class Balance:
    def __init__(self, settings, target, shards, micros):
        self.window = settings["window"]
        self.frequency = settings["excess_updates"]
        self.duration = settings["excess_seconds"]
        self.line = min(.99, target + .05)
        self.recovery_line = self.line - settings["recovery_margin"]
        self.shards = list(shards)
        self.micros = list(micros)
        self.rows = deque(maxlen=self.window)
        self.high_since = [None] * len(shards)
        self.recovering = set()
        self.trial = None
        self.rejected = set()

    def _try_plan(self, donor, before, reason):
        shards, micros = self.shards.copy(), self.micros.copy()
        options = []
        available = [i for i, peak in enumerate(before["peak"]) if i != donor
                     and peak < self.recovery_line and not before["high"][i]]
        if available and shards[donor] > 1:
            peer = min(available, key=before["arrivals"].__getitem__)
            moved = min(shards[donor] - 1, max(1, shards[donor] // 16))
            shifted = shards.copy()
            shifted[donor] -= moved
            shifted[peer] += moved
            options.append((shifted, [min(m, s) for m, s in zip(micros, shifted)]))
        if reason == "memory" and micros[donor] > 1:
            smaller = micros.copy()
            smaller[donor] -= max(1, micros[donor] // 8)
            options.append((shards, smaller))
        for proposed, physical in options:
            key = tuple(proposed), tuple(physical)
            if key not in self.rejected:
                self.trial = dict(shards=shards, microbatches=micros, before=before, donor=donor, reason=reason)
                self.shards, self.micros = proposed, physical
                self.rows.clear()
                return dict(action="trial", **self.trial, next_shards=proposed, next_microbatches=physical)
        return None

    def _finish_trial(self, after):
        trial = self.trial
        before, donor, reason = trial["before"], trial["donor"], trial["reason"]
        pressure_moved = any(new > old and new >= self.frequency for i, (new, old) in
                             enumerate(zip(after["high"], before["high"])) if i != donor or reason != "memory")
        if reason == "memory":
            improved = (after["high"][donor] < before["high"][donor]
                        or after["peak"][donor] < before["peak"][donor] - .005)
        else:
            wait = before["coordinator_wait"]
            improved = ((wait >= .05 and after["coordinator_wait"] < .95 * wait)
                        or (wait < .05 and after["arrival_gap"] < .95 * before["arrival_gap"]))
            improved = improved and after["step_seconds"] <= 1.02 * before["step_seconds"]
        if improved and not pressure_moved:
            action = "accept"
            self.rejected.clear()
        else:
            action = "rollback"
            self.rejected.add((tuple(self.shards), tuple(self.micros)))
            self.shards, self.micros = trial["shards"], trial["microbatches"]
        self.rows.clear()
        self.trial = None
        return dict(action=action, **trial, after=after, next_shards=self.shards, next_microbatches=self.micros)

    def observe(self, row, *, allow_change):
        peaks, warnings, durations = readings(row, self.line, self.high_since)
        self.rows.append(dict(
            peaks=peaks, warnings=warnings, arrivals=[rank["gradient_delivery_s"] for rank in row["ranks"]],
            coordinator_wait=row["sync_wait_s"], arrival_gap=row["delivery_spread_s"],
            transfer=[rank.get("weight_send_s", 0.) + rank.get("gradient_return_s", 0.) for rank in row["ranks"]],
            step_seconds=row["step_s"],
        ))
        hot, events = [], []
        for i, (peak, warning, elapsed) in enumerate(zip(peaks, warnings, durations)):
            frequency = sum(item["warnings"][i] for item in self.rows)
            if warning:
                events.append(dict(action="pressure_observed", rank=i, peak=peak, sustained_seconds=elapsed,
                                   recent_updates=frequency, window=self.window, line=self.line))
            if warning and (elapsed >= self.duration or frequency >= self.frequency):
                self.recovering.add(i)
                hot.append(i)
            if frequency == 0 and peak < self.recovery_line:
                if i in self.recovering:
                    events.append(dict(action="pressure_recovered", rank=i, peak=peak))
                self.recovering.discard(i)
        if not allow_change or len(self.rows) < self.window:
            return events
        before = summarize(self.rows)
        if self.trial:
            return [*events, self._finish_trial(before)]
        if hot:
            change = self._try_plan(max(hot, key=peaks.__getitem__), before, "memory")
        elif (not self.recovering and not any(before["high"])
              and max(before["coordinator_wait"], before["arrival_gap"]) > max(.05, before["step_seconds"] * .08)):
            change = self._try_plan(before["latest"], before, "wait")
        else:
            change = None
        return [*events, change] if change else events
