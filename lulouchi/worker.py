"""Remote MPS process. Only executed inside a per-session source bundle."""

import importlib
import importlib.util
import os
from pathlib import Path
import sys
import time
import traceback

import torch

from batch_tree import TensorTree, vector_jacobian
from awake import prevent_idle_sleep
from wire import node_info, pack_tensors, receive, send, signature, unpack_tensors


@prevent_idle_sleep()
def main(reader, writer):
    graphs = {}
    next_id = 0
    try:
        if not torch.backends.mps.is_available():
            raise RuntimeError("MPS is unavailable on this worker")
        setup = receive(reader)
        if setup.get("instance"):
            tag = Path(__file__).with_name("bytecode.tag")
            if tag.exists() and tag.read_bytes() != importlib.util.MAGIC_NUMBER:
                raise ValueError(f"Model instance requires matching Python bytecode versions: "
                                 f"controller {setup['python']}, worker {sys.version.split()[0]}. "
                                 "Select a matching Python or define the class in an importable module.")
            # Executable model code from the trusted coordinator's session bundle,
            # just like the factory source. All network data frames stay weights-only.
            module = torch.load(Path(__file__).with_name("replica.pt"), map_location="cpu", weights_only=False)
        else:
            factory = getattr(importlib.import_module("_lulouchi_model"), setup["factory"])
            module = factory(**setup["kwargs"])
        module = module.to("mps")
        parameters = dict(module.named_parameters())
        submodules = dict(module.named_modules())
        info = node_info()
        connection = os.environ.get("SSH_CONNECTION", "").split()
        if len(connection) == 4:
            info.update(controller_address=connection[0], worker_address=connection[2])
        send(writer, dict(info, signature=signature(module)))

        while True:
            request = receive(reader)
            for index in request.get("discard", ()):
                graphs.pop(index, None)
            op = request["op"]
            if op == "close":
                return
            if op == "memory":
                from train_memory import sample
                send(writer, sample(request.get("target"), include_thermal=request.get("include_thermal", False),
                                    release_cache=request.get("release_cache", False)))
                continue
            if op == "forward":
                if "weights" in request:
                    with torch.no_grad():
                        weights = unpack_tensors(request["weights"], len(parameters), "mps")
                        for param, tensor in zip(parameters.values(), weights, strict=True):
                            param.copy_(tensor)
                        del weights
                for param, active in zip(parameters.values(), request["trainable"], strict=True):
                    param.requires_grad_(active)
                for child, training in zip(submodules.values(), request["modes"], strict=True):
                    child.training = training
                buffers = {name: value.to("mps") for name, value in request["buffers"].items()}
                call = TensorTree(request["call"])
                batch = call.batch_size()
                inputs = [x.to("mps").requires_grad_(grad) for x, grad in
                          zip(call.tensors, request["input_grad"], strict=True)]
                args, kwargs = call.rebuild(inputs)
                # Hooks on factory parameters belong to the controller's merged
                # gradient. Each remote graph gets its own trainable leaves.
                replica = {name: p.detach().requires_grad_(p.requires_grad)
                           for name, p in parameters.items()} if request["grad"] else {}
                profile = request.get("profile", False)
                if profile:
                    torch.mps.synchronize()
                    started = time.perf_counter()
                with torch.inference_mode(request["inference"]), torch.set_grad_enabled(request["grad"]):
                    value = torch.func.functional_call(module, (replica, buffers), args, kwargs)
                if profile:
                    torch.mps.synchronize()
                    elapsed = time.perf_counter() - started
                result = TensorTree(value)
                result.batch_size(batch)
                active = [y.requires_grad and request["grad"] for y in result.tensors]
                ticket = None
                if any(active):
                    next_id += 1
                    ticket = next_id
                    graphs[ticket] = (result.tensors, [*inputs, *replica.values()])
                output = result.rebuild(y.detach().cpu() for y in result.tensors)
                send(writer, {"output": output, "ticket": ticket, "active": active, "compute_s": elapsed if profile else None})
            elif op == "backward":
                index = request["ticket"]
                if index not in graphs:
                    raise RuntimeError("Each remote forward supports one backward pass")
                outputs, sources = graphs.pop(index)
                seeds = unpack_tensors(request["gradients"], len(outputs), "mps")
                profile = request.get("profile", False)
                if profile:
                    torch.mps.synchronize()
                    started = time.perf_counter()
                grads = vector_jacobian(outputs, sources, seeds)
                if profile:
                    torch.mps.synchronize()
                    elapsed = time.perf_counter() - started
                send(writer, {"gradients": pack_tensors(grads), "compute_s": elapsed if profile else None})
                del grads, outputs, sources, seeds
            else:
                raise ValueError(f"Unknown worker operation {op!r}")
    except EOFError:
        return
    except Exception:
        send(writer, {"error": traceback.format_exc()})
        raise
