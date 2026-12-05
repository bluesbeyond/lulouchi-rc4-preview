import unittest
from unittest.mock import Mock, patch

import torch

from lulouchi.core.job import probe, select_probe_plan


class ProbeRefinementTest(unittest.TestCase):
    def test_measures_unseen_splits_and_keeps_fastest(self):
        group = Mock(members=[dict(samples=64)])
        group.local.model = torch.nn.Linear(1, 1)
        group.local.params = list(group.local.model.parameters())
        group.local.spec.optimizer = lambda p: torch.optim.SGD(p, lr=.1)
        store = Mock()
        settings = dict(candidates=[dict(shards=[5, 3], microbatches=[2, 2])], refinements=2)
        cfg = dict(probe=settings, initial_shards=[4, 4], initial_micro=[2, 2],
                   micro_limits={"local": 2, "worker": 2})

        def update(*_):
            shards, micro, _ = group.configure.call_args.args
            ranks = [dict(count=count, loader_wait_s=0., mps_forward_s=.02 * count, mps_backward_s=.01 * count,
                          gradient_delivery_s=count * .03 + overhead, system_peak_bytes=0)
                     for count, overhead in zip(shards, (0., .25), strict=True)]
            duration = {(4, 4): 1., (5, 3): .9, (7, 1): .7}.get(tuple(shards), 1.1)
            return dict(step_s=duration, ranks=ranks, sync_wait_s=.1, shards=shards, micro=micro)

        with patch("lulouchi.core.job.update", update):
            winner = probe(group, cfg, store, lambda: None)
        rows = [args.args[1] for args in store.append.call_args_list if args.args[0] == "trials"]
        self.assertEqual(len(rows), 4)
        self.assertEqual([row["origin"] for row in rows], ["seed", "seed", "refinement", "refinement"])
        self.assertEqual(len({(tuple(row["shards"]), tuple(row["microbatches"])) for row in rows}), 4)
        self.assertTrue(all(sum(row["shards"]) == 8 for row in rows))
        self.assertEqual(winner["shards"], [7, 1])
        self.assertEqual(winner["microbatches"], [2, 1])

    def test_refinement_requires_a_fixed_effective_batch(self):
        group = Mock(members=[dict(samples=64)])
        cfg = dict(probe=dict(refinements=1, candidates=[dict(shards=[4, 5], microbatches=[2, 2])]),
                   initial_shards=[4, 4], initial_micro=[2, 2], micro_limits={"local": 2, "worker": 2})
        with self.assertRaisesRegex(ValueError, "same effective batch"):
            probe(group, cfg, Mock(), lambda: None)

    def test_repeated_windows_do_not_promote_overlapping_candidate(self):
        group = Mock(members=[dict(samples=64)])
        group.local.model = torch.nn.Linear(1, 1)
        group.local.params = list(group.local.model.parameters())
        group.local.spec.optimizer = lambda p: torch.optim.SGD(p, lr=.1)
        store = Mock()
        cfg = dict(probe=dict(windows=2, min_gain=.02, sample_offsets=[0, 32],
                              candidates=[dict(shards=[5, 3], microbatches=[2, 2])]),
                   initial_shards=[4, 4], initial_micro=[2, 2], micro_limits={"local": 2, "worker": 2})

        def update(*_):
            shards, micro, _ = group.configure.call_args.args
            window = group.configure.call_count
            ranks = [dict(count=n, gradient_delivery_s=.1, system_peak_bytes=0) for n in shards]
            return dict(step_s=(.8, 1.2, .9, .9)[window - 1], ranks=ranks, sync_wait_s=.1,
                        shards=shards, micro=micro)

        with patch("lulouchi.core.job.update", update):
            result = probe(group, cfg, store, lambda: None)
        trials = [args.args[1] for args in store.append.call_args_list if args.args[0] == "trials"]
        self.assertEqual([row["replicates"] for row in trials], [6, 6])
        self.assertEqual(group.clear_trial_cache.call_count, 4)
        self.assertEqual([call.kwargs["offset"] for call in group.configure.call_args_list], [0, 32, 0, 32])
        self.assertEqual(result["shards"], [4, 4])
        self.assertGreater(trials[1]["images_s"], trials[0]["images_s"])
        safe_gain = dict(shards=[6, 2], images_s=11, observed_rate_range=[10.5, 12.0])
        self.assertEqual(select_probe_plan([*trials, safe_gain], .02), safe_gain)
