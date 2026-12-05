"""One prepared worker can rejoin a live node-local MPS training job."""
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
import math
from pathlib import Path
import random
import statistics
import subprocess
import threading
import time

import torch

from ..fixed_training import Link
from ..metal import metal_failures
from ..pool_config import allocation, read_config
from ..ssh import ssh_args
from .plan import distribute


def window(rows):
    times = [r["step_s"] for r in rows]
    return dict(steps=len(rows), first_step=rows[0]["step"], last_step=rows[-1]["step"],
                images_s=sum(sum(r["shards"]) for r in rows) / sum(times),
                wait_s=statistics.mean(r["sync_wait_s"] for r in rows),
                relative_se=statistics.stdev(times) / math.sqrt(len(times)) / statistics.mean(times))


def admission(before, after):
    gain = after["images_s"] / before["images_s"] - 1
    noise = 2 * math.hypot(before["relative_se"], after["relative_se"])
    return gain > noise, gain, noise


def propose(rows, candidate_rows):
    # Estimate a fixed transfer time and a per-sample cost for each rank.
    by_rank = list(zip(*(r["ranks"] for r in rows), strict=True)) + [candidate_rows]
    costs, overhead = [], []
    for rank in by_rank:
        compute = [v["loader_wait_s"] + v["mps_forward_s"] + v["mps_backward_s"] for v in rank]
        costs.append(max(1e-8, sum(compute) / sum(v["count"] for v in rank)))
        overhead.append(max(0., statistics.mean(v["gradient_delivery_s"] - c for v, c in zip(rank, compute))))
    total = sum(rows[-1]["shards"])
    low, high = 0., max(overhead) + total * max(costs)
    for _ in range(40):
        mid = (low + high) / 2
        if sum(max(0., (mid - h) / c) for h, c in zip(overhead, costs)) < total:
            low = mid
        else:
            high = mid
    return distribute(total, [max(0., (high - h) / c) for h, c in zip(overhead, costs)])


def validate(settings, batch, samples):
    for key in ("candidate", "pool"):
        if not isinstance(settings.get(key), str) or not settings[key]:
            raise ValueError(f"elastic.{key} is required")
    for key in ("microbatch", "probe_samples", "window", "probe_seconds"):
        if type(settings.get(key)) is not int or settings[key] < 1:
            raise ValueError(f"elastic.{key} requires a positive integer")
    if settings["window"] < 3 or 4 * settings["probe_samples"] > samples:
        raise ValueError("Use at least three measured steps and four probe batches within the dataset")
    if type(settings.get("max_steps", 1)) is not int or settings.get("max_steps", 1) < 1 or batch < 2:
        raise ValueError("Invalid training length or batch")
    if type(settings.get("live_membership", False)) is not bool:
        raise ValueError("elastic.live_membership must be a boolean")


class CandidateProbe:
    """The probe owns a separate remote replica and never advances the job's loader or optimizer."""
    def __init__(self, cfg, group, folder, store):
        self.cfg, self.group, self.folder, self.store = cfg, group, folder, store
        self.settings = cfg["elastic"]
        self.name = self.settings["candidate"]
        self.stop = threading.Event()
        self.probing = threading.Event()
        self.stack = ExitStack()
        self.thread = ThreadPoolExecutor(max_workers=1)
        self.future = None
        self.check_metal = lambda: None

    def emit(self, phase, **metrics):
        self.store.append("elastic", dict(candidate=self.name, phase=phase, at=time.time(), **metrics))

    def start(self):
        # Take a CPU snapshot on the training thread at a completed update. The background
        # worker can reuse these immutable weights while production updates continue.
        packet = self.group.model_packet(force=True)
        self.future = self.thread.submit(self.prepare, packet)

    def prepare(self, packet):
        s = self.settings
        while not self.stop.is_set():
            nodes = read_config(s["pool"])["cluster"]["workers"]
            node = next((n for n in nodes if (n.get("name") or n["host"]) == self.name), None)
            if node:
                # A manually listed Mac can still be asleep. Keep the original
                # group training until its existing SSH pairing actually answers.
                try:
                    reply = subprocess.run([*ssh_args(node), "true"], capture_output=True, timeout=6)
                    if reply.returncode == 0:
                        break
                except (OSError, subprocess.TimeoutExpired):
                    pass
            self.stop.wait(2)
        else:
            return None
        self.probing.set()
        begin = time.monotonic()
        self.emit("probing")
        log = self.stack.enter_context((self.folder / (self.name + ".log")).open("ab"))
        detect = metal_failures([self.folder / (self.name + ".log")])
        self.check_metal = detect
        link = Link(dict(node, name=self.name), self.cfg["code_dir"], log,
                    timeout=self.cfg.get("timeout_seconds"))
        self.stack.callback(link.close)
        timer = threading.Timer(s["probe_seconds"], link.proc.terminate)
        timer.start()
        try:
            identity = link.call(dict(self.cfg, probing=True))
            initial = self.group.members[0]
            if "mps_cleanup" in self.cfg and identity.get("mps_cleanup") != self.cfg["mps_cleanup"]:
                raise ValueError("Candidate MPS cleanup policy differs from the running group")
            if (any(identity[k] != initial[k] for k in ("manifest", "model", "samples", "torch"))
                    or identity["host"] in {r["host"] for r in self.group.members}):
                raise ValueError("Candidate identity, dataset or initial model mismatch")
            if qualified := self.cfg.get("qualification"):
                from ..prepare.qualification import verify_members
                verify_members([self.name], [identity], qualified)
            count, micro = s["probe_samples"], s["microbatch"]
            link.call(dict(op="prime_loader", count=min(32, count)))
            if self.cfg.get("mps_cleanup") == "benchmark":
                receipt = link.call(dict(op="clear_trial_cache", seed=self.cfg.get("seed", 197)))
                self.emit("probe_cleanup", receipt=receipt["cleanup"])
            link.call(dict(op="configure", plan=dict(shards=[count], rank=0, micro=micro,
                      limit=4*count, offset=initial["samples"]-4*count)))
            measured = []
            for i in range(4):
                if self.stop.is_set():
                    return None
                reply = link.step(dict(packet, op="step", total=count), time.perf_counter())
                row = reply["row"]
                if row["pressure"] != 1 or row["count"] != count or detect():
                    raise RuntimeError("Candidate probe failed its memory, Metal or sample-count check")
                if i:
                    measured.append(row)
                del reply
            # Refresh discovery after a longer probe even for CLI-only runs.
            selected = read_config(s["pool"])["cluster"]["workers"]
            if not any(n.get("name", n["host"]) == self.name and n["host"] == node["host"] for n in selected):
                raise RuntimeError("Candidate is no longer selected on its verified connection")
            self.emit("probe_ready", probe_s=time.monotonic()-begin, replicates=len(measured),
                      probe_samples=count, microbatch=micro)
            return link, identity, measured
        finally:
            timer.cancel()
            timer.join()

    def close(self):
        self.stop.set()
        self.thread.shutdown(wait=True)
        self.stack.close()


def candidate_transport_failure(error, link):
    cause = error.__cause__
    if isinstance(cause, TimeoutError):
        return "timeout"
    if not isinstance(cause, (ConnectionError, EOFError)):
        return None
    try:
        # A dead remote program can also cause EOF. OpenSSH reserves status 255 for
        # SSH errors, while a remote program's ordinary exit status passes through.
        if link.proc.wait(timeout=1) == 255:
            return "disconnect"
    except subprocess.TimeoutExpired:
        pass
    return None


def fit_elastic(group, cfg, store, folder, detect):
    from .job import update
    settings = cfg["elastic"]
    names = list(cfg["names"])
    base = list(cfg["plan"]["shards"])
    base_micro = list(cfg["plan"]["microbatches"])
    batch = sum(base)
    samples = group.members[0]["samples"]
    validate(settings, batch, samples)
    candidate = settings["candidate"]
    live_membership = settings.get("live_membership", False)
    width = settings["window"]
    if (candidate in names or Path(candidate).name != candidate or candidate in (".", "..")
            or batch < len(names) + 1 or settings["microbatch"] > cfg.get("micro_limits", {}).get(candidate, settings["microbatch"])):
        raise ValueError("Choose a new candidate and a microbatch within the configured limit")
    total = min(samples, batch * settings.get("max_steps", math.ceil(samples/batch)))
    full_end = total - total % batch
    opt = group.local.spec.optimizer(group.local.params)
    controller = CandidateProbe(cfg, group, folder, store)
    clean = deque(maxlen=width)
    trials = []
    phase = "baseline"
    before = None
    step = offset = 0
    cumulative_loss = 0.
    loss_units = 0
    previous_milestone = 0.
    active = list(names)
    group_links = list(group.links)

    def configure(shards, micros):
        group.configure(shards, micros, full_end-offset, offset=offset)

    def configure_tail(shards, micros):
        nonlocal active
        tail = total - offset
        count = min(tail, len(active))
        group.links = group.links[:count-1]
        active = active[:count]
        group.configure(distribute(tail, shards[:count]), micros[:count], tail, offset=offset)

    def candidate_enabled():
        return any(n["name"] == candidate and n.get("enabled", True)
                   for n in allocation(settings["pool"])["workers"])

    def return_to_base():
        nonlocal active
        group.links, active = list(group_links), list(names)
        group.trial_link = None
        if offset < full_end:
            configure(base, base_micro)
        else:
            configure_tail(base, base_micro)

    def reopen_candidate():
        nonlocal controller, phase
        controller.close()
        controller = CandidateProbe(cfg, group, folder, store)
        clean.clear()
        trials.clear()
        phase = "baseline"

    try:
        if full_end:
            configure(base, base_micro)
        else:
            configure_tail(base, base_micro)
        started = time.monotonic()
        controller.emit("baseline", active=active, shards=group.shards, global_batch=batch)
        while offset < total:
            start = offset
            # A candidate transport failure during backward precedes the optimizer step.
            # Earlier committed updates stay in the optimizer and telemetry.
            candidate_active = phase in ("trial", "admitted") and group.trial_link in group.links
            if live_membership and (candidate_active or phase in ("excluded", "reverted", "skipped")):
                enabled = candidate_enabled()
                if not enabled and candidate_active:
                    switch = time.perf_counter()
                    cpu, python = torch.get_rng_state(), random.getstate()
                    return_to_base()
                    torch.set_rng_state(cpu)
                    random.setstate(python)
                    controller.close()
                    controller.emit("removed", reason="Candidate disabled by operator", from_phase=phase,
                                    after_step=step, next_sample=offset, global_batch=batch, active=active,
                                    shards=group.shards, switch_s=time.perf_counter()-switch)
                    phase = "excluded"
                    candidate_active = False
                elif not enabled:
                    phase = "excluded"
                elif phase == "excluded" and full_end-offset >= batch * (2*width+2):
                    reopen_candidate()
            if candidate_active:
                buffers = {k: v.detach().clone() for k,v in group.local.model.named_buffers()}
                rng = torch.mps.get_rng_state(), torch.get_rng_state(), random.getstate()
            check = (lambda: detect() or controller.check_metal()) if candidate_active else detect
            try:
                row = update(group, opt, check)
            except CandidateLost as exc:
                if not candidate_active:
                    raise
                failure = candidate_transport_failure(exc, group.trial_link)
                if failure is None or check():
                    raise
                switch = time.perf_counter()
                with torch.no_grad():
                    for k,v in group.local.model.named_buffers():
                        v.copy_(buffers[k])
                return_to_base()
                # A new DataLoader iterator can consume the coordinator's CPU RNG.
                torch.mps.set_rng_state(rng[0])
                torch.set_rng_state(rng[1])
                random.setstate(rng[2])
                controller.stack.close()
                controller.emit("reverted", reason=str(exc), failure=failure, from_phase=phase,
                                after_step=step, next_sample=offset, global_batch=batch,
                                retry_samples=min(batch, total-offset), switch_s=time.perf_counter()-switch,
                                active=active, shards=group.shards)
                phase = "reverted"
                if live_membership and full_end-offset >= batch * (2*width+2):
                    reopen_candidate()
                continue
            step += 1
            offset += sum(row["shards"])
            if row["ranks"][0]["sample_start"] != start or row["ranks"][-1]["sample_stop"] != offset:
                raise RuntimeError("Committed manifest positions do not match the job cursor")
            elapsed = time.monotonic()-started
            units = row.get("loss_units", offset-start)
            loss_units += units
            cumulative_loss += row["loss"] * units
            row.update(step=step, images=offset, sample_start=start, sample_stop=offset, phase=phase,
                       names=list(active), train_s=elapsed, images_s=(offset-start)/row["step_s"],
                       train_loss=cumulative_loss/loss_units)
            store.append("steps", row)
            if offset == total or offset//50_000 != start//50_000:
                tmp = folder / "checkpoint.tmp"
                torch.save(dict(model=group.local.model.state_dict(), optimizer=opt.state_dict(),
                                images=offset, step=step, names=active, shards=group.shards,
                                micro=group.micro, manifest=cfg["manifest"]), tmp)
                tmp.replace(folder/"last.pt")
                store.append("milestones", dict(images=offset, train_s=elapsed,
                             segment_s=elapsed-previous_milestone, train_loss=cumulative_loss/loss_units))
                previous_milestone=elapsed
            if offset >= full_end:
                if offset < total:
                    configure_tail(group.shards, group.micro)
                continue
            if phase == "baseline":
                if step > 1 and not controller.probing.is_set():
                    clean.append(row)
                if controller.future is None and len(clean) == width:
                    controller.emit("waiting", before=window(clean), after_step=step, next_sample=offset)
                    controller.start()
                if controller.future is None or not controller.future.done():
                    continue
                try:
                    prepared = controller.future.result()
                except Exception as exc:
                    controller.emit("skipped", reason=str(exc))
                    controller.stack.close()
                    phase = "skipped"
                    continue
                eligible = any(n["name"] == candidate and n["selected"] for n in allocation(settings["pool"])["workers"])
                if not prepared or not eligible or full_end-offset < batch * (width+2):
                    controller.emit("skipped", reason="Candidate unavailable or too few full steps remain")
                    controller.stack.close()
                    phase = "skipped"
                    continue
                link, identity, measured = prepared
                before = window(clean)
                shards = propose(clean, measured)
                switch = time.perf_counter()
                group.links = [*group_links, link]
                group.trial_link = link
                active = [*names, candidate]
                try:
                    configure(shards, [*base_micro, settings["microbatch"]])
                except (OSError, EOFError, RuntimeError) as exc:
                    group.links, active = list(group_links), list(names)
                    group.trial_link = None
                    configure(base, base_micro)
                    controller.emit("reverted", reason=str(exc), after_step=step, next_sample=offset,
                                    switch_s=time.perf_counter()-switch, active=active, shards=base)
                    controller.stack.close()
                    phase = "reverted"
                    continue
                phase = "trial"
                controller.emit("trial", before=before, active=active, shards=shards, micro=group.micro,
                                candidate_identity=identity, after_step=step, next_sample=offset,
                                switch_s=time.perf_counter()-switch)
            elif phase == "trial":
                trials.append(row)
                if len(trials) == width + 1:
                    after = window(trials[1:])
                    keep, gain, noise = admission(before, after)
                    enabled = candidate_enabled()
                    keep = keep and enabled
                    phase = "admitted" if keep else "reverted"
                    switch = time.perf_counter()
                    if not keep:
                        group.links, active = list(group_links), list(names)
                        group.trial_link = None
                        configure(base, base_micro)
                    rollback_s = time.perf_counter()-switch if not keep else 0.
                    if not keep:
                        controller.stack.close()
                    controller.emit(phase, before=before, after=after, gain=gain, noise=noise,
                                    first_trial_step_s=trials[0]["step_s"],
                                    reason=None if enabled else "Candidate was excluded during the trial",
                                    active=active, shards=group.shards, micro=group.micro, after_step=step,
                                    next_sample=offset, switch_s=rollback_s)
                    if live_membership and not enabled:
                        phase = "excluded"
        if phase == "baseline":
            controller.emit("skipped", reason="No ready candidate before the end of the job")
        return dict(images=offset, steps=step, train_s=elapsed, images_s=offset/elapsed,
                    train_loss=cumulative_loss/loss_units, membership=phase, names=active)
    finally:
        group.links = group_links
        group.trial_link = None
        controller.close()


class CandidateLost(RuntimeError):
    """The added worker failed before the coordinator performed an update."""
