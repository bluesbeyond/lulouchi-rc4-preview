"""Checkpointed adaptive pooling for map-style, replayable training workloads."""
import math
import random
import runpy
import time

import torch

from ..job_files import load
from .batch_policy import initial_policy, observe
from .checkpoint import Checkpoints
from .adaptive_config import pause_requested, write_status
from .recovery_log import publish_steps, save_block, event
from .torch import open_pool
from .workload import require_independent_forward


def rng_state(device):
    state = dict(cpu=torch.get_rng_state(), python=random.getstate())
    if device.type == "mps":
        state["mps"] = torch.mps.get_rng_state()
    return state


def restore_rng(state):
    torch.set_rng_state(state["cpu"])
    random.setstate(state["python"])
    if "mps" in state:
        torch.mps.set_rng_state(state["mps"])


def oom_or_link(exc):
    if isinstance(exc, torch.OutOfMemoryError):
        return "oom"
    text = str(exc).strip()
    last = text.splitlines()[-1].lower() if text else ""
    if isinstance(exc, RuntimeError) and ("mps backend out of memory" in last or
                                         "torch.outofmemoryerror:" in last):
        return "oom"
    if isinstance(exc, TimeoutError) and "worker exceeded" in last and "timeout" in last:
        return "link"
    if isinstance(exc, RuntimeError) and last.endswith(": worker connection failed"):
        return "link"
    return None


class Recoverable(Exception):
    def __init__(self, kind, index, message):
        super().__init__(message)
        self.kind, self.index = kind, index


class PressureRecycle(RuntimeError):
    """A recoverable memory condition at an optimizer boundary."""


def health(pool, cfg, *, release_cache=False):
    strict_thermal = cfg.get("require_nominal_thermal", False)
    options = {}
    if strict_thermal:
        options["include_thermal"] = True
    if release_cache:
        options["release_cache"] = True
    rows = pool.memory_stats(**options)
    if not rows or len(rows) != len(pool.nodes):
        raise RuntimeError("Missing resource data for a participating Mac")
    fractions, reasons, recycle = [], [], []
    soft = cfg.get("recycle_free") if cfg.get("mps_pressure_recovery") else None
    for rank, row in enumerate(rows):
        host = row.get("host") or f"rank {rank}"
        free = row.get("physical_free_fraction")
        pressure = row.get("pressure")
        thermal = row.get("thermal")
        safe_free = type(free) in (int, float) and cfg["stop_free"] < free <= 1
        if not safe_free:
            reasons.append(f"{host}: physical_free_fraction={free!r} (minimum {cfg['stop_free']})")
        warning = soft is not None and type(pressure) is int and pressure == 2
        if pressure != 1 and not warning:
            reasons.append(f"{host}: pressure={pressure!r}")
        if strict_thermal and thermal != "nominal":
            reasons.append(f"{host}: thermal={thermal!r}")
        if soft is not None and safe_free and (free <= soft or warning):
            recycle.append(f"{host}: physical_free_fraction={free}, pressure={pressure}, recycle_free={soft}")
        fractions.append(free)
    if reasons:
        raise RuntimeError("Node resource guard stopped adaptive training: " + ", ".join(reasons))
    if recycle:
        raise PressureRecycle("; ".join(recycle))
    return min(fractions)


def update(pool, opt, task, epoch, first, count, physical, clip):
    if physical < count:
        require_independent_forward(pool.module)
    opt.zero_grad(set_to_none=True)
    loss_sum = 0.
    for offset in range(0, count, physical):
        width = min(physical, count-offset)
        loss = task["mean_loss"](pool, epoch, first+offset, width)
        if not isinstance(loss, torch.Tensor) or loss.ndim or not torch.isfinite(loss):
            raise ValueError("mean_loss must return a finite scalar mean over the requested samples")
        (loss*(width/count)).backward()
        loss_sum += float(loss.detach())*width
    torch.nn.utils.clip_grad_norm_(pool.parameters(), math.inf if clip is None else clip, error_if_nonfinite=True)
    opt.step()
    if pool.device.type == "mps":
        torch.mps.synchronize()
    return loss_sum/count


def train_attempt(cfg, identity, folder, *, open_model=open_pool, task=None, session=None):
    checkpoints = Checkpoints(folder, identity)
    state, skipped = checkpoints.read()
    if checkpoints.repaired_from and not skipped:
        event(folder, "manifest_repaired", source=checkpoints.repaired_from, step=state["step"], cursor=state["cursor"])
    if skipped:
        event(folder, "fallback_generation", skipped_steps=skipped, step=state["step"], cursor=state["cursor"])
        write_status(folder, phase="checkpoint_fallback", skipped_steps=skipped, step=state["step"])
        print(f"Recovered step {state['step']} after invalid checkpoint(s) {skipped}", flush=True)
    limit = cfg["samples_per_epoch"]*cfg["epochs"]
    if state is not None:
        publish_steps(folder, checkpoints.valid, state.get("recent_steps", []), state.get("journal_head"), resume=True)
    if state is not None and state["cursor"] == limit:
        write_status(folder, phase="complete", cursor=limit, step=state["step"])
        return
    if task is None:
        task = runpy.run_path(cfg["workload"])
    if not state:
        random.seed(cfg.get("seed", 0))
        torch.manual_seed(cfg.get("seed", 0))
        state = dict(identity=identity, step=0, cursor=0, policy=initial_policy(cfg), loss_sum=0.)
    policy = state["policy"]
    recovery = load(folder/"retry.json") if (folder/"retry.json").exists() else {}
    if recovery.get("generation") == (checkpoints.valid or {}).get("sha256", "initial"):
        if "ceiling" in recovery:
            policy.update(index=min(policy["index"], recovery["ceiling"]),
                          ceiling=min(policy["ceiling"], recovery["ceiling"]), stable=[], trial=None)
    try:
        pool = open_model(cfg["pool"])
    except Exception as exc:
        kind = oom_or_link(exc)
        if kind:
            raise Recoverable(kind, policy["index"], str(exc)) from exc
        raise
    with pool:
        opt = task["optimizer"](pool.parameters())
        if "model" in state:
            pool.module.load_state_dict(state.pop("model"))
            opt.load_state_dict(state.pop("optimizer"))
            restore_rng(state.pop("rng"))
        recent = []
        def commit():
            state["journal_head"] = save_block(folder,state.get("journal_head"),recent)
            saved = dict(state, model=pool.module.state_dict(), optimizer=opt.state_dict(),
                         rng=rng_state(pool.device), recent_steps=recent)
            record = checkpoints.commit(saved)
            publish_steps(folder, record, recent, state["journal_head"])
            recent.clear()
        if checkpoints.valid is None:
            commit()
        times = []
        worst_free = 1.
        while state["cursor"] < limit:
            if pause_requested(folder,session):
                if recent:
                    commit()
                write_status(folder, phase="paused", step=state["step"], cursor=state["cursor"])
                event(folder,"paused",step=state["step"],cursor=state["cursor"])
                return
            epoch, position = divmod(state["cursor"], cfg["samples_per_epoch"])
            physical = cfg["batch_sizes"][policy["index"]]
            target = physical if cfg["global_batch"] == "adaptive" else cfg["global_batch"]
            count = min(target, cfg["samples_per_epoch"]-position)
            try:
                released = False
                try:
                    free = health(pool,cfg)
                except PressureRecycle as exc:
                    release_started = time.perf_counter()
                    free = health(pool,cfg,release_cache=True)
                    event(folder, "pressure_cache_cleared", step=state["step"], cursor=state["cursor"],
                          free=free, elapsed_s=time.perf_counter()-release_started, reason=str(exc))
                    released = True
                if not released and free < cfg["shrink_free"] and policy["index"]:
                    # Change before the next device allocation, at the last optimizer boundary.
                    decision = observe(policy,cfg,free,[])
                    commit()
                    event(folder, decision, step=state["step"], cursor=state["cursor"],
                          batch=physical, next_batch=cfg["batch_sizes"][policy["index"]], free=free)
                    write_status(folder, phase="running", decision=decision, cursor=state["cursor"],
                                 step=state["step"], next_batch=cfg["batch_sizes"][policy["index"]])
                    times, worst_free = [], 1.
                    continue
                started = time.perf_counter()
                loss = update(pool,opt,task,epoch,position,count,physical,cfg.get("clip_grad_norm"))
                elapsed = time.perf_counter()-started
            except PressureRecycle as exc:
                # Health is checked at the update boundary, before the next step.
                if recent:
                    commit()
                event(folder, "pressure_recycle", step=state["step"], cursor=state["cursor"],
                      batch=physical, reason=str(exc))
                raise Recoverable("pressure", policy["index"], str(exc)) from exc
            except Exception as exc:
                kind = oom_or_link(exc)
                if kind:
                    raise Recoverable(kind,policy["index"],str(exc)) from exc
                raise
            state["cursor"] += count
            state["step"] += 1
            state["loss_sum"] += loss*count
            recent.append(dict(step=state["step"], first=state["cursor"]-count, stop=state["cursor"],
                               epoch=epoch+1, physical_batch=physical, effective_batch=count,
                               loss=loss, seconds=elapsed, free=free))
            worst_free = min(worst_free,free)
            if count == target:
                times.append(elapsed/count)
            end_epoch = position + count == cfg["samples_per_epoch"]
            if state["step"] % cfg["checkpoint_steps"] and not end_epoch:
                continue
            decision = observe(policy,cfg,worst_free,times[1:])
            state["latest"] = dict(decision=decision, batch=physical, next_batch=cfg["batch_sizes"][policy["index"]],
                                   loss=loss, step_seconds=elapsed, worst_free=worst_free)
            commit()
            if decision not in ("hold", "observing", "measuring"):
                event(folder,decision,step=state["step"],cursor=state["cursor"],batch=physical,
                      next_batch=state["latest"]["next_batch"],free=worst_free)
            write_status(folder, phase="complete" if state["cursor"]==limit else "running",
                         step=state["step"], cursor=state["cursor"], epoch=epoch+1, **state["latest"])
            times, worst_free = [], 1.
