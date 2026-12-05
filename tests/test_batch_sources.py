import copy
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch
from torch import nn
from torch.nn import functional as F

from lulouchi.core.plan import microbatch_layout
from lulouchi.core.workload import Workload
from lulouchi.fixed_training import ActiveGroup, Replica
from lulouchi.prepare.qualification import context


def samples(_):
    inputs = torch.arange(24, dtype=torch.float32).view(6, 2, 2) / 24
    targets = torch.tensor([[0, 1], [1, 255], [0, 0], [255, 255], [1, 1], [1, 0]])
    return torch.utils.data.TensorDataset(inputs, targets)


def network():
    return nn.Linear(2, 2)


def criterion(model, batch):
    x, y = batch
    logits = model(x).transpose(1, 2)
    return F.cross_entropy(logits, y, reduction="sum", ignore_index=255), y.ne(255).sum()


def settings():
    return dict(module=__name__, dataset="samples", factory="network", loss_sum_and_count="criterion",
                shard_contract="independent_weighted_mean", deterministic_items=True, sample_order="sequential")


class BatchSourcesTest(unittest.TestCase):
    def test_tail_preserves_sequential_native_bn_microbatch_boundaries(self):
        plan = dict(batch=256, micro=64, shares=[192, 64], align_micro=True)
        sizes, micros = microbatch_layout(plan, 102)
        self.assertEqual((sizes, micros), ([64, 38], [64, 38]))
        self.assertEqual(microbatch_layout(plan, 42), ([42], [42]))
        self.assertEqual(microbatch_layout(plan, 1), ([1], [1]))
        with self.assertRaisesRegex(ValueError, "boundary"):
            microbatch_layout(dict(plan, shares=[125, 131]), 256)

    def test_independent_rank_microbatches_are_clamped_to_each_actual_shard(self):
        plan = dict(batch=100, shares=[75, 25], micro=[40, 16])
        self.assertEqual(microbatch_layout(plan, 100), ([75, 25], [40, 16]))
        self.assertEqual(microbatch_layout(plan, 20), ([15, 5], [15, 5]))
        self.assertEqual(microbatch_layout(plan, 1), ([1], [1]))

    def test_probe_history_distinguishes_centralized_data_reads(self):
        self.assertEqual(context({}, 256), context({"data_source": "node"}, 256))
        self.assertNotEqual(context({}, 256), context({"data_source": "coordinator"}, 256))

    def test_weighted_loss_cannot_be_advertised_as_a_sample_mean(self):
        spec = Workload(dict(settings(), shard_contract="independent_sample_mean"))
        with self.assertRaisesRegex(ValueError, "denominator"):
            spec.check_split(network())

    @unittest.skipUnless(torch.backends.mps.is_available(), "requires MPS")
    def test_received_microbatches_use_no_worker_dataset_and_match_native_valid_pixel_mean(self):
        cfg = dict(seed=42, loader_workers=0, workload=settings(), data="", manifest="fixture",
                   audit_positions=True)
        with TemporaryDirectory() as tmp:
            group = ActiveGroup(cfg, [], Path(tmp))
            self.addCleanup(group.close)
            # Supplying a reader-independent length must never open the training dataset on the worker.
            with patch.object(Workload, "dataset", side_effect=AssertionError("remote dataset opened")):
                replica = Replica(dict(cfg, coordinator_samples=6))
            self.addCleanup(replica.close)
            group.configure([6], [2], 6)
            replica.configure([6], 0, 2, 6)
            batches = list(group.local.loader)
            row = replica.compute(6, batches=batches)
            self.assertEqual(row["reader"], "coordinator")
            self.assertEqual(row["loss_units"], 9)
            ref = copy.deepcopy(group.local.model)
            x, y = samples("").tensors
            loss = F.cross_entropy(ref(x.to("mps")).transpose(1, 2), y.to("mps"), ignore_index=255)
            loss.backward()
            native = group.backward()
            self.assertAlmostEqual(native["loss"], loss.item(), places=5)
            for local, remote, expected in zip(group.local.params, replica.params, ref.parameters(), strict=True):
                torch.testing.assert_close(local.grad, expected.grad)
                torch.testing.assert_close(remote.grad * 6 / row["loss_units"], expected.grad)
