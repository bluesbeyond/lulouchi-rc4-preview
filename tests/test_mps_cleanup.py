import unittest
from unittest.mock import Mock, patch

import torch

from lulouchi.mps_cleanup import MPSCleanup, record_job_finish, validate_policy
from lulouchi.prepare.qualification import context


class CleanupTests(unittest.TestCase):
    def test_pressure_approach_rearms_after_headroom_recovers(self):
        clean = MPSCleanup("pressure", .60)
        with patch.object(clean, "release", side_effect=lambda reason, vm: reason):
            def trim(occupied):
                return clean.before_microbatch({"physical_free_fraction": 1 - occupied})
            self.assertEqual([trim(v) for v in (.50, .58, .59, .61, .58, .53, .58)],
                             [None, "approaching_target", None, "physical_target", None, None, "approaching_target"])

    def test_final_cleanup_is_independent_of_published_results(self):
        group, store = Mock(), Mock()
        record_job_finish(group, store, timed_out=True)
        group.finish_benchmark.assert_not_called()
        group.finish_benchmark.side_effect = BrokenPipeError()
        record_job_finish(group, store, timed_out=False)
        self.assertEqual(store.append.call_args.args[1],
                         dict(reason="finished", status="failed", error="BrokenPipeError"))

    def test_normal_training_preserves_warm_cache(self):
        clean = MPSCleanup("balanced", .60)
        self.assertIsNone(clean.before_microbatch({"physical_free_fraction": .5}))
        self.assertIsNone(clean.boundary("startup"))
        self.assertIsNone(clean.boundary("finished"))
        with self.assertRaises(ValueError):
            validate_policy("unknown")

    def test_measurement_order_and_live_tensor_accounting(self):
        ops = []
        vm = {"physical_free_bytes": 900, "pressure": 1, "vm_pages": {"Swapouts": 2}}
        with patch("lulouchi.train_memory.counters") as counters, patch.object(torch, "mps") as mps, \
             patch("lulouchi.mps_cleanup.gc.collect", side_effect=lambda: ops.append("collect")):
            counters.return_value.read.return_value = vm
            mps.synchronize.side_effect = lambda: ops.append("sync")
            mps.empty_cache.side_effect = lambda: ops.append("empty")
            mps.current_allocated_memory.return_value = 90
            mps.driver_allocated_memory.side_effect = [280, 140]
            row = MPSCleanup("benchmark", .6).boundary("probe_window")
            self.assertEqual(ops, ["sync", "collect", "empty"])
            self.assertEqual((row["before"]["driver_bytes"], row["after"]["driver_bytes"]), (280, 140))
            self.assertEqual(row["after"]["tensor_bytes"], 90)
            self.assertEqual(row["after"]["swapouts"], 2)

    def test_cleanup_and_target_change_qualification(self):
        baseline = context({}, 10)
        self.assertNotEqual(context({"physical_memory_target": .6}, 10), baseline)
        self.assertNotEqual(context({"mps_cleanup": "benchmark"}, 10), baseline)

    @unittest.skipUnless(torch.backends.mps.is_available(), "requires an Apple MPS device")
    def test_real_trim_preserves_accumulated_gradients_and_live_tensors(self):
        value = torch.tensor([2.], device="mps", requires_grad=True)
        (value * 3).sum().backward()
        row = MPSCleanup("pressure", .6).release("test", collect=True)
        self.assertGreater(row["after"]["tensor_bytes"], 0)
        (value * 4).sum().backward()
        self.assertEqual(value.grad.item(), 7.)

class CoordinatorGuardTests(unittest.TestCase):
    def test_post_optimizer_peak_is_visible_before_next_publication(self):
        from types import SimpleNamespace
        from lulouchi.fixed_training import Replica
        rank = {"samples": [], "system_peak_bytes": 20}
        replica = SimpleNamespace(physical_memory_target=.6, dynamic_balance=False, identity={"host": "local"},
                                  base={"vm_pages": {"Swapouts": 2}})
        replica.check_physical = lambda rows, stage: Replica.check_physical(replica, rows, stage)
        snapshot = {"physical_free_fraction": .32, "system_used_bytes": 30,
                    "pressure": 1, "vm_pages": {"Swapouts": 2}}
        with patch("lulouchi.fixed_training.sample", return_value=snapshot):
            with self.assertRaisesRegex(RuntimeError, "after_optimizer_before_publication"):
                Replica.coordinator_memory(replica, "after_optimizer_before_publication", rank)
        self.assertEqual(rank["samples"][0]["stage"], "after_optimizer_before_publication")
        self.assertEqual(rank["system_peak_bytes"], 30)
