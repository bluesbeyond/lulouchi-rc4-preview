import copy
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
import zipfile
from contextlib import ExitStack, nullcontext
from unittest.mock import patch

try:
    import torch
    from torch import nn
except ModuleNotFoundError as exc:
    raise unittest.SkipTest(str(exc)) from exc


def regressor():
    # A script-local class has no importable model factory on a worker.
    class Regressor(nn.Module):
        def __init__(self):
            super().__init__()
            self.proj = nn.Linear(3, 2)
            self.aux = nn.Linear(3, 1)

        def forward(self, x, *, context, scale=1.0):
            h = x + context["features"]
            return {"value": self.proj(h) * scale, "extra": (self.aux(h), h.detach())}

    return Regressor()


def regression_step(model, batch):
    output = model(batch["features"], context={"features": batch["context"]})
    return nn.functional.mse_loss(output["value"], batch["target"])


def fixed_data(_):
    x = torch.arange(33, dtype=torch.float32).reshape(11, 3) / 33
    return torch.utils.data.TensorDataset(x, x.sum(dim=1, keepdim=True))


def fixed_model():
    return nn.Linear(3, 1)


def mean_squared(prediction, target):
    return nn.functional.mse_loss(prediction, target)


class GenericTrainingTests(unittest.TestCase):
    @unittest.skipUnless(torch.backends.mps.is_available(), "requires MPS")
    def test_fixed_replicas_weight_unequal_shards_and_short_tail(self):
        from lulouchi.core.plan import sections
        from lulouchi.fixed_training import Replica

        cfg = dict(workload=dict(module=__name__, dataset="fixed_data", factory="fixed_model",
                                 loss="mean_squared", shard_contract="independent_sample_mean"), data="", manifest="fixture", seed=197,
                   loader_workers=0)
        with ExitStack() as stack:
            replicas = []
            for _ in range(2):
                replica = Replica(cfg)
                stack.callback(replica.close)
                replicas.append(replica)
            reference = copy.deepcopy(replicas[0].model)
            opt = torch.optim.SGD(reference.parameters(), lr=.05, momentum=.9)
            sharded_opt = torch.optim.SGD(replicas[0].params, lr=.05, momentum=.9)
            offset = 0
            for shards, steps in sections(11, [3, 2]):
                total = sum(shards)
                for rank, replica in enumerate(replicas):
                    replica.configure(shards, rank, [2, 1][rank], steps * total, offset)
                for _ in range(steps):
                    replicas[1].model.load_state_dict(replicas[0].model.state_dict())
                    samples = replicas[0].loader.dataset
                    x, y = torch.utils.data.default_collate([samples[i][0] for i in range(offset, offset + total)])
                    opt.zero_grad()
                    loss = mean_squared(reference(x.to("mps")), y.to("mps"))
                    loss.backward()
                    rows = [replica.compute(total) for replica in replicas]
                    self.assertEqual([row["count"] for row in rows], shards)
                    self.assertAlmostEqual(sum(row["loss_sum"] for row in rows) / total, loss.item(), places=5)
                    for p, other, expected in zip(replicas[0].params, replicas[1].params,
                                                  reference.parameters(), strict=True):
                        p.grad.add_(other.grad)
                        torch.testing.assert_close(p.grad, expected.grad)
                    opt.step()
                    sharded_opt.step()
                    for p, expected in zip(replicas[0].params, reference.parameters(), strict=True):
                        torch.testing.assert_close(p, expected)
                    offset += total
            self.assertEqual(offset, 11)

    def test_instance_snapshot_preserves_model_and_weights(self):
        from lulouchi.peer import bundle

        model = regressor().eval()
        with zipfile.ZipFile(io.BytesIO(bundle(module=model))) as archive:
            self.assertIn("bytecode.tag", archive.namelist())
            with archive.open("replica.pt") as fp:
                replica = torch.load(io.BytesIO(fp.read()), map_location="cpu", weights_only=False)
        x = torch.randn(4, 3)
        self.assertFalse(replica.training)
        torch.testing.assert_close(model(x, context={"features": x}), replica(x, context={"features": x}))

    def test_builtin_model_snapshot_does_not_depend_on_bytecode(self):
        from lulouchi.peer import bundle

        with zipfile.ZipFile(io.BytesIO(bundle(module=nn.Linear(2, 3)))) as archive:
            self.assertNotIn("bytecode.tag", archive.namelist())

    def test_custom_step_uses_the_actual_number_of_samples(self):
        from lulouchi.core.workload import Samples, Workload

        model = regressor()
        data = [{"features": torch.randn(3), "context": torch.randn(3), "target": torch.randn(2)}
                for _ in range(7)]
        spec = Workload({"module": __name__, "training_step": "regression_step"})
        samples = Samples(data, 42)
        expected = copy.deepcopy(model)
        regression_step(expected, torch.utils.data.default_collate(data)).backward()
        for batch, times in torch.utils.data.DataLoader(samples, batch_size=3):
            loss_sum = spec.batch_loss(model, batch, len(times[0]), "cpu")
            (loss_sum / len(data)).backward()
        for p, ref in zip(model.parameters(), expected.parameters(), strict=True):
            torch.testing.assert_close(p.grad, ref.grad)

    def worker_config(self):
        from lulouchi.pool_config import read_config

        if target := os.environ.get("LULOUCHI_TEST_WORKERS"):
            workers = read_config(target)["cluster"]["workers"][:1]
            transport = nullcontext()
        else:
            workers = [{"host": "local-test-worker", "python": sys.executable}]
            transport = patch("lulouchi.peer.ssh_args", return_value=["/bin/sh", "-c"])
        self.assertEqual(len(workers), 1)
        return workers, transport

    @unittest.skipUnless(torch.backends.mps.is_available(), "requires MPS")
    def test_passed_module_wins_over_configured_factory(self):
        from lulouchi import parallelize
        from tests.branch_model import BranchModel

        workers, transport = self.worker_config()
        model = BranchModel()
        x = torch.randn(9, 3)
        spec = {"model": {"file": "unused.py", "factory": "unrelated"}, "cluster": {"workers": workers}}
        with tempfile.TemporaryDirectory() as tmp:
            config = Path(tmp) / "nodes.json"
            config.write_text(json.dumps(spec))
            with transport, parallelize(model, config) as net:
                actual = net(x)
                torch.testing.assert_close(actual, model(x.to(net.device)))
                actual.sum().backward()
                self.assertIsNotNone(model.scale.grad)

    @unittest.skipUnless(torch.backends.mps.is_available(), "requires MPS")
    def test_instance_training_with_worker(self):
        from lulouchi.core.torch import parallelize
        workers, transport = self.worker_config()
        torch.manual_seed(197)
        model = regressor()
        reference = copy.deepcopy(model).to("mps")
        with tempfile.TemporaryDirectory() as tmp:
            config = Path(tmp) / "nodes.json"
            config.write_text(json.dumps({"cluster": {"workers": workers, "shard_weights": [2, 1]}}))
            with transport, parallelize(model, config) as net:
                self.assertEqual(len(net.nodes), 2)
                print("Regression on", [n["host"] for n in net.nodes], flush=True)
                opt = torch.optim.SGD(net.parameters(), lr=0.07)
                ref_opt = torch.optim.SGD(reference.parameters(), lr=0.07)
                for step, size in enumerate([7, 5, 1]):
                    inputs = [torch.randn(size, 3, requires_grad=True) for _ in range(2)]
                    native = [x.detach().to("mps").requires_grad_() for x in inputs]
                    opt.zero_grad(set_to_none=True)
                    ref_opt.zero_grad(set_to_none=True)
                    profile = step == 0
                    net.profile_steps = profile
                    actual = net(inputs[0], context={"features": inputs[1]}, scale=0.3)
                    # The backward pass belongs to this forward even if the next call's policy changes.
                    net.profile_steps = not profile
                    target = reference(native[0], context={"features": native[1]}, scale=0.3)
                    torch.testing.assert_close(actual, target)
                    self.assertFalse(actual["extra"][1].requires_grad)
                    for out in (actual, target):
                        loss = out["value"].square().mean()
                        if step:
                            loss = loss + out["extra"][0].mean()
                        loss.backward()
                    if profile:
                        for key in ("local_forward_s", "local_backward_s", "forward_join_s", "backward_join_s"):
                            self.assertGreaterEqual(net.last_timings[key], 0.)
                        for key in ("remote_forward_s", "remote_backward_s"):
                            self.assertEqual(len(net.last_timings[key]), 1)
                            self.assertGreaterEqual(net.last_timings[key][0], 0.)
                    else:
                        self.assertEqual(net.last_timings, {})
                    for x, y in zip(inputs, native, strict=True):
                        torch.testing.assert_close(x.grad, y.grad.cpu())
                    for p, q in zip(net.parameters(), reference.parameters(), strict=True):
                        torch.testing.assert_close(p.grad, q.grad)
                    opt.step()
                    ref_opt.step()
                    for p, q in zip(net.parameters(), reference.parameters(), strict=True):
                        torch.testing.assert_close(p, q)
