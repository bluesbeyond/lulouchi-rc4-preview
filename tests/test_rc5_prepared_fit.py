from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import torch

from lulouchi.core.balance import Balance, balance_settings
from lulouchi.core.job import fit
from lulouchi.fixed_training import Replica, ResourceGuardError
from lulouchi.monitoring.metrics_log import MetricsLog
from lulouchi.prepare.session import launch


def capture(occupied, at, pressure=1):
    return dict(at=at, physical_free_fraction=1 - occupied, pressure=pressure,
                vm_pages={"Swapouts": 0})


def row(step, worker_peak=.56, worker_end=.56, *, arrival=.8, coordinator=.3, duration=1.):
    clock = step * duration
    ranks = [
        dict(memory=capture(.54, clock), samples=[], gradient_delivery_s=coordinator),
        dict(memory=capture(worker_end, clock), samples=[capture(worker_peak, clock - .2)],
             gradient_delivery_s=arrival, weight_send_s=.04, gradient_return_s=.1),
    ]
    return dict(ranks=ranks, train_s=clock, step_s=duration, sync_wait_s=arrival - coordinator,
                delivery_spread_s=arrival - coordinator)


class BalanceTests(unittest.TestCase):
    def controller(self):
        return Balance(balance_settings(True), .60, [24, 16], [12, 8])

    def test_occurrence_that_recovers_is_only_observed(self):
        balance = self.controller()
        for i in range(1, 7):
            events = balance.observe(row(i, .68 if i == 2 else .56, arrival=.31), allow_change=True)
            self.assertEqual([event["action"] for event in events], ["pressure_observed"] if i == 2 else [])
        self.assertEqual(balance.shards, [24, 16])

    def test_repeated_spikes_shift_work_and_record_transfer(self):
        balance = self.controller()
        for i in range(1, 6):
            events = balance.observe(row(i, .69 if i % 2 else .56), allow_change=True)
        trial = events[-1]
        self.assertEqual((trial["action"], trial["donor"], trial["reason"]), ("trial", 1, "memory"))
        self.assertEqual(trial["next_shards"], [25, 15])
        self.assertAlmostEqual(trial["before"]["transfer"][1], .14)
        for i in range(6, 11):
            events = balance.observe(row(i, .60, .59, arrival=.45), allow_change=True)
        self.assertEqual(events[-1]["action"], "accept")
        self.assertEqual(sum(balance.shards), 40)

    def test_latency_trial_rolls_back_when_wait_gets_worse(self):
        balance = self.controller()
        for i in range(1, 6):
            events = balance.observe(row(i), allow_change=True)
        self.assertEqual((events[-1]["action"], events[-1]["reason"]), ("trial", "wait"))
        for i in range(6, 11):
            events = balance.observe(row(i, arrival=.95), allow_change=True)
        self.assertEqual(events[-1]["action"], "rollback")
        self.assertEqual(balance.shards, [24, 16])

    def test_sustained_pressure_can_trigger_before_frequency_rule(self):
        policy = balance_settings(dict(excess_updates=5, excess_seconds=2))
        balance = Balance(policy, .60, [24, 16], [12, 8])
        for i in range(1, 6):
            events = balance.observe(row(i, .68 if i >= 3 else .56, .68 if i >= 3 else .56,
                                         arrival=.31), allow_change=True)
        self.assertAlmostEqual(events[0]["sustained_seconds"], 2.2)
        self.assertEqual(events[0]["recent_updates"], 3)
        self.assertEqual(events[-1]["reason"], "memory")

    def test_soft_occupancy_and_hard_pressure_are_separate(self):
        replica = SimpleNamespace(physical_memory_target=.6, dynamic_balance=True, identity={"host": "rank"},
                                  base={"vm_pages": {"Swapouts": 0}})
        Replica.check_physical(replica, [capture(.68, 0)], "sample")
        with self.assertRaisesRegex(ResourceGuardError, "pressure=4"):
            Replica.check_physical(replica, [capture(.5, 0, pressure=4)], "sample")
        swapped = dict(capture(.5, 0), vm_pages={"Swapouts": 1})
        with self.assertRaisesRegex(ResourceGuardError, "new_swapouts=True"):
            Replica.check_physical(replica, [swapped], "sample")


class FixedResumeTests(unittest.TestCase):
    def test_resumed_fit_keeps_exact_ranges_and_discards_volatile_steps(self):
        cfg = dict(identity="fixture", manifest="data", checkpoint_steps=2,
                   plan=dict(shards=[3, 2], microbatches=[2, 2]))
        with TemporaryDirectory() as path:
            folder = Path(path)
            store = MetricsLog(folder / "training.sqlite3")
            group = Mock(members=[dict(samples=22, model="initial")])
            group.local.model = torch.nn.Linear(1, 1)
            group.local.params = list(group.local.model.parameters())
            group.local.spec.optimizer = lambda p: torch.optim.SGD(p, lr=.1)
            mock_row = dict(loss=1.)
            with (
                patch("lulouchi.core.job.update", side_effect=[mock_row.copy() for _ in range(3)] + [EOFError("worker")]),
                patch("torch.mps.get_rng_state", return_value=torch.zeros(1, dtype=torch.uint8)),
                self.assertRaises(EOFError),
            ):
                fit(group, cfg, store, folder, Mock())
            self.assertEqual(store.latest("steps", 1)[0]["images"], 15)
            self.assertEqual(store.latest("checkpoints", 1)[0]["cursor"], 10)
            with (
                patch("lulouchi.core.job.update", side_effect=lambda *_: mock_row.copy()),
                patch("torch.mps.get_rng_state", return_value=torch.zeros(1, dtype=torch.uint8)),
                patch("torch.mps.set_rng_state"),
            ):
                result = fit(group, cfg, store, folder, Mock(), resume=True)
            rows = store.latest("steps")
            self.assertEqual(result["images"], 22)
            self.assertEqual([(r["sample_start"], r["sample_stop"]) for r in rows],
                             [(0, 5), (5, 10), (10, 15), (15, 20), (20, 22)])
            self.assertEqual(store.latest("discarded-steps")[0]["sample_start"], 10)
            self.assertEqual(store.latest("recovery")[0]["cursor"], 10)

    def test_launcher_retries_a_link_failure_from_the_same_run(self):
        with TemporaryDirectory() as path:
            folder = Path(path)
            (folder / "last.pt").touch()
            log = MetricsLog(folder / "training.sqlite3")
            log.append("state", dict(phase="failed", failure_kind="link", error="Worker closed"))
            outcomes = [SimpleNamespace(returncode=1), SimpleNamespace(returncode=0)]
            with patch("lulouchi.prepare.session.subprocess.run", side_effect=outcomes) as run, patch("time.sleep"):
                result, attempts = launch(dict(runtime="python", code_dir=path, link_retries=1), "fit", folder, False)
            self.assertEqual((result.returncode, attempts), (0, 2))
            self.assertEqual(run.call_args.args[0][-1], "--resume")
            self.assertEqual(log.latest("recovery")[0]["action"], "link_retry")
