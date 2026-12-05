import math
import os
import runpy
import sys
import time
import weakref
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from pathlib import Path

import torch
from torch.autograd.function import once_differentiable

from ..batch_tree import TensorTree, vector_jacobian
from ..peer import Peer, bundle
from ..awake import prevent_idle_sleep
from ..pool_config import read_config
from .workload import require_independent_forward
from ..wire import node_info, pack_tensors, signature, unpack_tensors


class _BatchResult(torch.autograd.Function):
    """Launch all remote VJPs before computing the local VJP on MPS."""

    @staticmethod
    def forward(ctx, owner, graph, remotes, sizes, outputs, active, input_count, *sources):
        ctx.owner = owner
        ctx.profile = owner.profile_steps
        ctx.timings = owner.last_timings
        ctx.graph = graph
        ctx.remotes = remotes
        ctx.sizes = sizes
        ctx.input_count = input_count
        ctx.save_for_backward(*sources)
        ctx.set_materialize_grads(False)
        ctx.mark_non_differentiable(*(y for y, used in zip(outputs, active) if not used))
        ctx.releases = [weakref.finalize(ctx, peer.garbage.put, ticket)
                        for peer, ticket in remotes if ticket is not None]
        return tuple(outputs)

    @staticmethod
    @once_differentiable
    def backward(ctx, *gradients):
        if ctx.graph is None:
            raise RuntimeError("Each pooled forward supports one backward pass")
        sources = ctx.saved_tensors
        pieces = [g.split(ctx.sizes) if g is not None else [None] * len(ctx.sizes) for g in gradients]
        seeds = list(zip(*pieces, strict=True))
        try:
            futures = []
            for (peer, ticket), upstream in zip(ctx.remotes, seeds[1:], strict=True):
                if ticket is None:
                    futures.append(None)
                else:
                    request = {"op": "backward", "ticket": ticket, "gradients": pack_tensors(upstream),
                               "profile": ctx.profile}
                    futures.append(ctx.owner._executor.submit(peer.call, request))
            if ctx.profile:
                started = time.perf_counter()
            outputs, local_sources = ctx.graph
            local = vector_jacobian(outputs, local_sources, seeds[0])
            if ctx.profile:
                torch.mps.synchronize()
                ctx.timings["local_backward_s"] = time.perf_counter() - started
            n = ctx.input_count
            input_grads = [[g] for g in local[:n]]
            parameters = local[n:]
            for future in futures:
                if future is None:
                    remote = [None] * len(sources)
                else:
                    if ctx.profile:
                        started = time.perf_counter()
                    reply = future.result()
                    if ctx.profile:
                        ctx.timings["backward_join_s"] += time.perf_counter() - started
                        ctx.timings["remote_backward_s"].append(reply["compute_s"])
                    remote = unpack_tensors(reply["gradients"], len(sources), ctx.owner.device)
                for parts, grad in zip(input_grads, remote[:n], strict=True):
                    parts.append(grad)
                for i, grad in enumerate(remote[n:]):
                    if grad is not None:
                        parameters[i] = grad if parameters[i] is None else parameters[i] + grad
            inputs = []
            for x, parts in zip(sources[:n], input_grads, strict=True):
                if any(g is not None for g in parts):
                    inputs.append(torch.cat([g if g is not None else x.new_zeros((size, *x.shape[1:]))
                                             for size, g in zip(ctx.sizes, parts, strict=True)]))
                else:
                    inputs.append(None)
            for release in ctx.releases:
                release.detach()
            ctx.graph = None
            return (None,) * 7 + tuple(inputs + parameters)
        except BaseException:
            ctx.owner.close()
            raise


def _version(parameter):
    if parameter.is_inference():
        return object()
    return (id(parameter), parameter._version)


def split_batch(x, count, weights):
    if weights is None:
        return torch.tensor_split(x, count, dim=0)
    active = weights[:count]
    total, batch = sum(active), x.size(0)
    bounds = [0]
    partial = 0
    for i, weight in enumerate(active[:-1], 1):
        partial += weight
        cut = (batch * partial + total // 2) // total
        bounds.append(min(batch - count + i, max(bounds[-1] + 1, cut)))
    bounds.append(batch)
    return x.split([b-a for a, b in zip(bounds, bounds[1:])], dim=0)


class _ParallelModel(torch.nn.Module):
    def __init__(self, module, path, options, *, factory=None):
        super().__init__()
        if not isinstance(module, torch.nn.Module):
            raise TypeError("parallelize expects an instance of torch.nn.Module")
        policy = options.get("training", {}).get("preflight", {})
        if policy.get("enabled"):
            from ..train_preflight import check
            check(path, policy.get("required_free_gib"), policy.get("report"),
                  require_quiet=policy.get("require_quiet", True))
        if not torch.backends.mps.is_available():
            raise RuntimeError("MPS is unavailable on the controller")
        self.device = torch.device("mps")
        self.module = module.to(self.device)
        self.training = module.training
        self._peers = []
        self._closed = False
        self._lifetime = ExitStack()
        self._executor = None
        self.profile_steps = False
        self.last_timings = {}
        nodes = options["cluster"]["workers"]
        self.shard_weights = options["cluster"].get("shard_weights")
        if self.shard_weights is not None and (len(self.shard_weights) != len(nodes) + 1 or
                any(type(n) is not int or n < 1 for n in self.shard_weights)):
            raise ValueError("cluster.shard_weights requires one positive integer per participating Mac")
        timeout = options["cluster"].get("timeout_seconds", 120)
        if not math.isfinite(timeout) or timeout <= 0:
            raise ValueError("timeout_seconds must be finite and positive")
        hosts = [node["host"] for node in nodes]
        if len(hosts) != len(set(hosts)):
            raise ValueError("Each worker host must appear once")
        self.nodes = [node_info()]
        if nodes:
            if factory is None:
                code = bundle(module=self.module)
                setup = {"instance": True, "python": sys.version.split()[0]}
            else:
                code = bundle(path.parent / factory["file"])
                setup = {"factory": factory["factory"], "kwargs": factory.get("kwargs", {})}
            self._signature = signature(self.module)
            self._executor = ThreadPoolExecutor(max_workers=len(nodes))
            try:
                for node in nodes:
                    peer = Peer(node, code, setup, timeout)
                    self._peers.append(peer)
                    if peer.info["signature"] != self._signature:
                        raise ValueError(f"{peer.host}: remote factory and controller model differ in structure or dtype")
                    if factory is None:
                        peer.versions = tuple(_version(p) for p in self.module.parameters())
                    self.nodes.append({k: v for k, v in peer.info.items() if k != "signature"})
            except BaseException:
                self.close()
                raise
        try:
            self._lifetime.enter_context(prevent_idle_sleep())
            if folder := os.environ.get("LULOUCHI_RUN_DIR"):
                from ..monitoring.metrics_log import MetricsLog

                MetricsLog(Path(folder) / "training.sqlite3").append(
                    "setup", {"model_class": type(module).__qualname__, "members": self.nodes}
                )
        except BaseException:
            self.close()
            raise

    def forward(self, *args, **kwargs):
        if self._closed:
            raise RuntimeError("This lulouchi session has closed")
        call = TensorTree((args, kwargs))
        batch = call.batch_size()
        count = min(len(self.nodes), batch)
        self.last_timings = {}
        inputs = [x.to(self.device) if x.requires_grad else x for x in call.tensors]
        shards = list(zip(*(split_batch(x, count, self.shard_weights) for x in inputs), strict=True))
        sizes = [part[0].size(0) for part in shards]
        peers = self._peers[:count - 1]
        params = dict(self.module.named_parameters())
        futures = []
        self.last_shard_sizes = tuple(sizes)
        if peers:
            require_independent_forward(self.module)
            if signature(self.module) != self._signature:
                raise ValueError("Model structure or dtype changed. Open a new session for the updated model.")
            if torch.is_autocast_enabled("mps"):
                raise ValueError("This version supports distributed execution without MPS autocast")
            versions = tuple(_version(p) for p in params.values())
            weights = pack_tensors(params.values()) if any(p.versions != versions for p in peers) else None
            if self.profile_steps:
                self.last_timings = dict(forward_join_s=0., backward_join_s=0., remote_forward_s=[], remote_backward_s=[])
            request = {
                "op": "forward", "grad": torch.is_grad_enabled(),
                "profile": self.profile_steps,
                "input_grad": [x.requires_grad for x in inputs],
                "inference": torch.is_inference_mode_enabled(),
                "trainable": [p.requires_grad for p in params.values()],
                "modes": [m.training for m in self.module.modules()],
                "buffers": {name: b.detach().cpu() for name, b in self.module.named_buffers()},
            }
            for peer, part in zip(peers, shards[1:], strict=True):
                packet = dict(request, call=call.rebuild(x.detach().cpu().contiguous() for x in part))
                if peer.versions != versions:
                    packet["weights"] = weights
                futures.append(self._executor.submit(peer.call, packet))
        try:
            if peers and self.profile_steps:
                started = time.perf_counter()
            local_inputs = [x.to(self.device) for x in shards[0]]
            if peers and torch.is_grad_enabled():
                local_inputs = [x.detach().requires_grad_(x.requires_grad) for x in local_inputs]
                local_params = {name: p.detach().requires_grad_(p.requires_grad) for name, p in params.items()}
                args, kwargs = call.rebuild(local_inputs)
                value = torch.func.functional_call(self.module, local_params, args, kwargs)
            else:
                args, kwargs = call.rebuild(local_inputs)
                value = self.module(*args, **kwargs)
            result = TensorTree(value)
            result.batch_size(sizes[0])
            if not peers:
                return value
            if self.profile_steps:
                torch.mps.synchronize()
                self.last_timings["local_forward_s"] = time.perf_counter() - started
            pieces = [[y.detach()] for y in result.tensors]
            active = [y.requires_grad for y in result.tensors]
            remotes = []
            for peer, future, size in zip(peers, futures, sizes[1:], strict=True):
                if self.profile_steps:
                    started = time.perf_counter()
                reply = future.result()
                if self.profile_steps:
                    self.last_timings["forward_join_s"] += time.perf_counter() - started
                    self.last_timings["remote_forward_s"].append(reply["compute_s"])
                peer.versions = versions
                remote = TensorTree(reply["output"])
                remote.batch_size(size)
                if remote.spec != result.spec or remote.constants != result.constants:
                    raise ValueError("All replicas must return the same output structure and metadata")
                remotes.append((peer, reply["ticket"]))
                for i, (y, grad) in enumerate(zip(remote.tensors, reply["active"], strict=True)):
                    pieces[i].append(y.to(self.device))
                    active[i] |= grad
            combined = [torch.cat(parts) for parts in pieces]
            if torch.is_grad_enabled() and any(active):
                graph = (result.tensors, [*local_inputs, *local_params.values()])
                combined = _BatchResult.apply(self, graph, remotes, sizes, combined, active,
                                              len(inputs), *inputs, *params.values())
            return result.rebuild(combined)
        except BaseException:
            self.close()
            raise

    def memory_stats(self, target=None, *, include_thermal=False, release_cache=False):
        from ..train_memory import sample
        request = {"op": "memory", "target": target, "include_thermal": include_thermal}
        if release_cache:
            request["release_cache"] = True
        futures = [self._executor.submit(peer.call, request) for peer in self._peers]
        return [sample(target, include_thermal=include_thermal, release_cache=release_cache),
                *(f.result() for f in futures)]

    def close(self):
        if self._closed:
            return
        self._closed = True
        try:
            if self._executor is not None:
                self._executor.shutdown(wait=True)
            for peer in self._peers:
                peer.close()
        finally:
            self._lifetime.close()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()


def training_config(config):
    selected = config if config is not None else os.environ.get("LULOUCHI_TRAIN_CONFIG")
    if not selected:
        raise ValueError("Use lulouchi train run CONFIG, or pass config to parallelize/open_pool")
    return Path(selected).expanduser()


def options_for(path):
    options = read_config(path)
    if "prepare" in options:
        from ..prepare.project import Project
        from ..prepare.session import prepared_config
        _, options = prepared_config(Project(path))
    return options


def parallelize(module, config=None):
    """Shard a model whose forward is sample-independent. Use parallelize_layers for coupled models."""
    path = training_config(config)
    return _ParallelModel(module, path, options_for(path))


def open_pool(config=None):
    """Build the configured model and open its MPS replicas on all selected Macs."""
    path = training_config(config)
    options = options_for(path)
    model = options.get("model")
    if model is None:
        raise ValueError("open_pool requires [model]; pass an existing nn.Module to parallelize instead")
    namespace = runpy.run_path(str(path.parent / model["file"]))
    module = namespace[model["factory"]](**model.get("kwargs", {}))
    return _ParallelModel(module, path, options, factory=model)
