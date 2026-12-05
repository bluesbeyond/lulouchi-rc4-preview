"""Gate a resumable run on consecutive fresh resource samples from its participating hosts."""
import math
from numbers import Real


class AdmissionWindow:
    def __init__(self, hosts, *, min_free, consecutive=3, max_age=10):
        self.hosts = tuple(hosts)
        if not self.hosts or len(set(self.hosts)) != len(self.hosts):
            raise ValueError("Expected distinct participating hosts")
        if not 0 <= min_free < 1 or consecutive < 1 or max_age <= 0:
            raise ValueError("Invalid resource admission settings")
        self.min_free = min_free
        self.consecutive = consecutive
        self.max_age = max_age
        self.reset()

    def reset(self):
        self.clean = 0
        self.previous = {}

    def observe(self, rows, now):
        """Return an auditable admission decision from sample_host-style records."""
        current = {r.get("host"): r for r in rows}
        reasons = []
        if len(rows) != len(self.hosts) or set(current) != set(self.hosts):
            self.reset()
            return dict(admitted=False, clean=0, reasons=["participant_set"])
        history = {}
        for host in self.hosts:
            row = current[host]
            at, free = row.get("at"), row.get("free_fraction")
            previous = self.previous.get(host)
            if not isinstance(at, Real) or not math.isfinite(at) or not 0 <= now-at <= self.max_age:
                reasons.append(f"{host}:stale")
            elif previous and at <= previous[0]:
                reasons.append(f"{host}:repeated")
            if not isinstance(free, Real) or not self.min_free < free <= 1:
                reasons.append(f"{host}:free_memory")
            if row.get("pressure") != 1:
                reasons.append(f"{host}:pressure")
            if row.get("thermal") != "nominal":
                reasons.append(f"{host}:thermal")
            swap = (row.get("swapins"), row.get("swapouts"))
            if any(type(v) is not int or v < 0 for v in swap) or previous and swap != previous[1]:
                reasons.append(f"{host}:swap")
            if isinstance(at, Real) and math.isfinite(at):
                history[host] = (at, swap)
        self.previous = history
        self.clean = 0 if reasons else self.clean+1
        return dict(admitted=self.clean >= self.consecutive, clean=self.clean, reasons=reasons)
