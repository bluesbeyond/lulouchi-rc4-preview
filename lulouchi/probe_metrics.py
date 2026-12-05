"""Arrival and throughput statistics for completed measured steps."""
import statistics


def trial_summary(rows):
    seconds = [r["step_s"] for r in rows]
    gap = [r["ranks"][-1]["gradient_delivery_s"]-max(v["gradient_delivery_s"] for v in r["ranks"][:2])
           for r in rows]
    counts = rows[0]["shards"]
    return dict(shards=counts, steps=len(rows), rate=sum(counts)*len(rows)/sum(seconds),
                rates=[sum(counts)/x for x in seconds],
                arrival_s=[statistics.mean(r["ranks"][i]["gradient_delivery_s"] for r in rows)
                           for i in range(len(counts))],
                root_wait_s=statistics.mean(r["sync_wait_s"] for r in rows),
                mac_gap_s=statistics.mean(gap) if len(counts)==3 else None,
                mac_last_steps=sum(g>0 for g in gap) if len(counts)==3 else None,
                memory_GiB=[max(r["ranks"][i]["system_peak_bytes"] for r in rows)/2**30 for i in range(len(counts))])
