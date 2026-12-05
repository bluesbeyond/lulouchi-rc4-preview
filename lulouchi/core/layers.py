"""Distribute selected sample-independent native operations inside an unchanged eager model."""
from collections import Counter
from contextlib import ExitStack, contextmanager

import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.modules.utils import _pair
from torch.overrides import TorchFunctionMode

from .torch import _ParallelModel, options_for, training_config


def _replica(layer):
    # Use a fresh, hook-free operator with the caller's actual parameter identities.
    # Meta initialization allocates no storage and consumes no CPU/MPS RNG.
    if type(layer) is nn.Linear:
        copy = nn.Linear(layer.in_features, layer.out_features, bias=layer.bias is not None, device="meta")
    elif type(layer) is nn.Conv2d and layer.padding_mode == "zeros":
        copy = nn.Conv2d(layer.in_channels, layer.out_channels, layer.kernel_size, layer.stride,
                         layer.padding, layer.dilation, layer.groups, layer.bias is not None, device="meta")
    else:
        raise ValueError("Select an ordinary nn.Linear or zero-padding-mode nn.Conv2d")
    copy.weight, copy.bias = layer.weight, layer.bias
    copy.train(layer.training)
    return copy


def _conv_options_match(layer, args, kwargs):
    def argument(index, name, default):
        return args[index] if len(args) > index else kwargs.get(name, default)

    padding = argument(4, "padding", 0)
    return (layer.stride == _pair(argument(3, "stride", 1))
            and layer.padding == (padding if isinstance(padding, str) else _pair(padding))
            and layer.dilation == _pair(argument(5, "dilation", 1))
            and layer.groups == argument(6, "groups", 1))


class _LayerDispatch(TorchFunctionMode):
    def __init__(self, operators):
        super().__init__()
        self.operators = operators
        self.calls = Counter()
        self.shards = Counter()

    def __torch_function__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        if func is F.linear or func is F.conv2d:
            weight = args[1] if len(args) > 1 else kwargs.get("weight")
            op = self.operators.get(id(weight))
            if op is not None:
                name, pool = op
                layer = pool.module
                x = args[0] if args else kwargs["input"]
                bias = args[2] if len(args) > 2 else kwargs.get("bias")
                linear = func is F.linear and type(layer) is nn.Linear and x.ndim >= 2
                conv = (func is F.conv2d and type(layer) is nn.Conv2d and x.ndim == 4
                        and _conv_options_match(layer, args, kwargs))
                if (bias is layer.bias and (linear or conv) and type(x) is torch.Tensor
                        and x.device == weight.device and not torch.is_autocast_enabled("mps")
                        and x.shape[0] >= 2):
                    out = pool(x)
                    self.calls[name] += 1
                    self.shards[(name, tuple(pool.last_shard_sizes))] += 1
                    return out
        return func(*args, **kwargs)


@contextmanager
def parallelize_layers(model, layers, config=None):
    """Run selected native Linear/Conv2d operations on the configured Macs.

    Use the context around the ordinary training loop. The model, loss, optimizer,
    buffers, global batch, hooks and checkpoint names stay owned by the caller.
    Unsupported operation signatures run natively. The receipt counts dispatched
    forwards per operator and actual per-node sizes, including a smaller tail.
    """
    if isinstance(layers, str):
        layers = [layers]
    names = tuple(layers)
    if not names or len(set(names)) != len(names):
        raise ValueError("Specify distinct model layer names")
    path = training_config(config)
    options = options_for(path)
    operators = {}
    with ExitStack() as stack:
        for name in names:
            layer = model.get_submodule(name)
            native = _replica(layer)
            if native.weight.device.type != "mps":
                raise ValueError("Move the original model to MPS before opening its layer pool")
            if id(native.weight) in operators:
                raise ValueError("Select each shared weight only once")
            if options["cluster"]["workers"]:
                pool = stack.enter_context(_ParallelModel(native, path, options))
                operators[id(native.weight)] = (name, pool)
        mode = _LayerDispatch(operators)
        mode.nodes = {name: pool.nodes for name, pool in operators.values()}
        if operators:
            stack.enter_context(mode)
        yield mode
