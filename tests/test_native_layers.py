"""Placement must preserve the computation outside the selected native operation."""
import copy
import unittest
from collections import Counter

import torch
from torch import nn
from torch.nn import functional as F

from lulouchi.core.layers import _LayerDispatch, _replica
from lulouchi.core.torch import _ParallelModel
from lulouchi.core.workload import Workload


class LocalPair:
    """Two eager shards isolate dispatch semantics from the separately tested SSH transport."""
    def __init__(self, layer):
        self.module = _replica(layer)

    def __call__(self, x):
        parts = x.tensor_split(2)
        self.last_shard_sizes = tuple(len(part) for part in parts)
        return torch.cat([self.module(part) for part in parts])


class NativeLayerTests(unittest.TestCase):
    def test_global_statistics_ignored_pixels_and_hooks(self):
        torch.manual_seed(42)
        original = nn.Sequential(nn.Conv2d(2, 3, 1), nn.BatchNorm2d(3), nn.Dropout(.25))
        reference = copy.deepcopy(original)
        seed = torch.random.get_rng_state()
        pool = LocalPair(original[0])
        self.assertTrue(torch.equal(seed, torch.random.get_rng_state()))
        self.assertIs(pool.module.weight, original[0].weight)
        self.assertIs(pool.module.bias, original[0].bias)
        x = torch.randn(5,2,4,4)
        labels = torch.randint(3,(5,4,4))
        labels[0,:3] = 255
        a, b = x.clone().requires_grad_(), x.clone().requires_grad_()
        calls = []
        hook = original[0].register_forward_hook(lambda m, args, y: calls.append(len(y)))
        seed = torch.random.get_rng_state()
        expected = reference(b)
        F.cross_entropy(expected, labels, ignore_index=255).backward()
        torch.random.set_rng_state(seed)
        try:
            with _LayerDispatch({id(original[0].weight): ("conv",pool)}) as dispatch:
                actual = original(a)
                F.cross_entropy(actual,labels,ignore_index=255).backward()
        finally:
            hook.remove()
        self.assertEqual(calls,[5])
        self.assertEqual(dispatch.shards, Counter({("conv",(3,2)):1}))
        torch.testing.assert_close(actual,expected)
        torch.testing.assert_close(a.grad,b.grad)
        for p,q in zip(original.parameters(),reference.parameters(),strict=True):
            torch.testing.assert_close(p.grad,q.grad)
        torch.testing.assert_close(original.state_dict(),reference.state_dict())
        self.assertEqual(original[1].num_batches_tracked.item(),1)

    def test_only_matching_call_can_be_placed(self):
        layer = nn.Conv2d(2, 3, 3, padding=1)
        x = torch.randn(3,2,8,8)
        with _LayerDispatch({id(layer.weight):("target",LocalPair(layer))}) as dispatch:
            for stride,bias in [(2, layer.bias),(1,None)]:
                actual = F.conv2d(x,layer.weight,bias,stride,1)
                ref = F.conv2d(x,layer.weight.detach().clone(),bias,stride,1)
                torch.testing.assert_close(actual,ref)
            layer(x[:1])
            self.assertFalse(dispatch.calls)
            layer(x)
            self.assertEqual(dispatch.shards,Counter({("target",(2,1)):1}))

    def test_unsafe_modules_cannot_be_selected(self):
        with self.assertRaises(ValueError):
            _replica(nn.BatchNorm2d(4))
        with self.assertRaises(ValueError):
            _replica(nn.Conv2d(2,3,3,padding=1,padding_mode="reflect"))

    def test_whole_model_guard_runs_before_remote_dispatch(self):
        for layer in (nn.BatchNorm1d(3), nn.BatchNorm1d(3,track_running_stats=False).eval(), nn.Dropout(.4)):
            wrapped = _ParallelModel.__new__(_ParallelModel)
            nn.Module.__init__(wrapped)
            wrapped._closed=False
            wrapped.device=torch.device("cpu")
            wrapped.module=layer
            wrapped.nodes=[{},{}]
            wrapped._peers=[object()]
            wrapped.shard_weights=None
            with self.assertRaisesRegex(ValueError,"parallelize_layers"):
                wrapped(torch.randn(4,3))

    def test_prepared_replica_requires_an_explicit_loss_contract(self):
        spec = Workload({"module": __name__})
        with self.assertRaisesRegex(ValueError, "per-sample mean"):
            spec.check_split(nn.Linear(2, 3))
        spec.settings["shard_contract"] = "independent_sample_mean"
        spec.check_split(nn.Linear(2, 3))
        with self.assertRaisesRegex(ValueError, "batch statistics"):
            spec.check_split(nn.BatchNorm2d(3))
        spec.settings["shard_contract"] = "rank_local_sample_mean"
        spec.check_split(nn.BatchNorm2d(3))
