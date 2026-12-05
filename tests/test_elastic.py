from concurrent.futures import Future
from pathlib import Path
import random
from tempfile import TemporaryDirectory
import threading
import unittest
from unittest.mock import Mock, patch

import torch

from lulouchi.core.elastic import admission, CandidateLost, CandidateProbe, fit_elastic, propose
from lulouchi.fixed_training import ShardSampler
from lulouchi.monitoring.metrics_log import MetricsLog


class Group:
    def __init__(self):
        self.local = Mock()
        self.local.model = torch.nn.Linear(1, 1)
        self.local.model.register_buffer("updates", torch.tensor(0))
        self.local.params = list(self.local.model.parameters())
        self.local.spec.optimizer = lambda params: torch.optim.SGD(params, lr=.01, momentum=.9)
        self.links = ["second"]
        self.members = [dict(host="one", samples=125), dict(host="second")]

    def configure(self, shards, micro, limit, offset=0):
        torch.rand(())
        random.random()
        self.shards, self.micro, self.iters = list(shards), list(micro), []
        for rank, size in enumerate(micro):
            sampler = ShardSampler()
            sampler.configure(shards, rank, size, limit)
            sampler.offset = offset
            self.iters.append(iter(sampler))


class Ready:
    def __init__(self, cfg, group, folder, store):
        self.future = None
        self.probing = threading.Event()
        self.store = store
        self.stack = Mock()
        self.check_metal = lambda: None

    def emit(self, phase, **data):
        self.store.append("elastic", dict(phase=phase, **data))

    def start(self):
        self.probing.set()
        self.future = Future()
        link = Mock()
        link.proc.wait.return_value = 255
        self.future.set_result((link, dict(host="third"), [rank_row([0,1], .4)] * 3))

    def close(self):
        pass


def rank_row(positions, seconds):
    return dict(sample_start=positions[0], sample_stop=positions[-1]+1, count=len(positions),
                loader_wait_s=0., mps_forward_s=seconds/2, mps_backward_s=seconds/2,
                gradient_delivery_s=seconds+.05)


class ElasticTest(unittest.TestCase):
    def run_job(self, candidate_s, *, fail=None, operator_cycle=False):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            store = MetricsLog(root/"training.sqlite3")
            group = Group()
            samples = 285 if operator_cycle else 125
            group.members[0]["samples"] = samples
            consumed, opts, configs = [], set(), []
            trial_calls = 0
            device_rng = 0
            failed_batch = None
            metal_reported = False
            failure_at = {"trial": 2, "admitted-tail": 9}.get(fail, 5)

            def exit_with_metal(*, timeout):
                nonlocal metal_reported
                metal_reported = True
                return 255

            def update(g, opt, detect):
                nonlocal trial_calls, failed_batch, device_rng
                opts.add(id(opt))
                ranks, batch = [], []
                for n, micro, it in zip(g.shards, g.micro, g.iters, strict=True):
                    positions = []
                    while len(positions) < n:
                        positions.extend(next(it))
                    self.assertEqual(len(positions), n)
                    ranks.append(rank_row(positions,n*.05))
                    batch.extend(positions)
                current = (list(batch), g.local.model.updates.item(),
                           torch.get_rng_state().tolist(), random.getstate(), device_rng)
                if failed_batch is not None:
                    self.assertEqual(current, failed_batch)
                    self.assertEqual(g.links, ["second"])
                    failed_batch = None
                g.local.model.updates.add_(1)
                torch.rand(())
                random.random()
                device_rng += 1
                if len(g.links) == 2:
                    self.assertIs(g.trial_link, g.links[-1])
                    trial_calls += 1
                    if fail and trial_calls == failure_at:
                        failed_batch = current
                        if fail == "original":
                            raise EOFError("lost original worker")
                        cause = {
                            "admitted": TimeoutError("candidate deadline"),
                            "candidate-error": RuntimeError("candidate protocol error"),
                        }.get(fail, EOFError("candidate connection closed"))
                        if fail == "candidate-exit":
                            g.trial_link.proc.wait.return_value = 1
                        if fail == "metal":
                            g.trial_link.proc.wait.side_effect = exit_with_metal
                        raise CandidateLost("candidate gradient failed") from cause
                opt.zero_grad()
                sum(p.sum() for p in g.local.params).backward()
                opt.step()
                consumed.extend(batch)
                configs.append(len(g.links)+1)
                return dict(ranks=ranks, step_s=candidate_s if len(g.links)==2 else 1.,
                            shards=list(g.shards), sync_wait_s=.1, loss=1., micro=list(g.micro))

            cfg = dict(names=["one","second"], plan=dict(shards=[5,5], microbatches=[2,2]), manifest="test",
                       elastic=dict(candidate="third",pool="pool.toml",window=3,microbatch=2,probe_samples=4,probe_seconds=20))
            if operator_cycle:
                cfg["elastic"]["live_membership"] = True

            def selection(_):
                enabled = not (operator_cycle and 9 <= len(configs) < 13)
                return dict(workers=[dict(name="third", selected=enabled, enabled=enabled)])

            def restore_device_rng(state):
                nonlocal device_rng
                device_rng = state

            def detect():
                return "candidate.log" if metal_reported else None

            with patch("lulouchi.core.elastic.CandidateProbe", Ready), patch("lulouchi.core.job.update", update), \
                 patch("lulouchi.core.elastic.allocation", side_effect=selection), \
                 patch("torch.mps.get_rng_state", side_effect=lambda: device_rng), \
                 patch("torch.mps.set_rng_state", side_effect=restore_device_rng):
                if fail in ("candidate-error", "candidate-exit", "metal", "original"):
                    error = EOFError if fail == "original" else CandidateLost
                    with self.assertRaises(error):
                        fit_elastic(group, cfg, store, root, detect)
                    self.assertEqual(consumed, list(range(80)))
                    self.assertEqual(len(store.latest("steps")), 8)
                    self.assertEqual(store.latest("elastic")[-1]["phase"], "admitted")
                    self.assertEqual(group.links, ["second"])
                    self.assertFalse((root / "last.pt").exists())
                    return
                result = fit_elastic(group, cfg, store, root, detect)
            self.assertEqual(len(opts), 1)
            self.assertEqual(consumed, list(range(samples)))
            self.assertEqual(result["images"], samples)
            count = (samples + 9) // 10
            self.assertEqual(result["steps"], count)
            rows = store.latest("steps")
            self.assertEqual([row["step"] for row in rows], list(range(1, count+1)))
            self.assertEqual([(row["sample_start"], row["sample_stop"]) for row in rows],
                             [(start, min(start + 10, samples)) for start in range(0, samples, 10)])
            ckpt = torch.load(root / "last.pt", weights_only=True)
            self.assertEqual(ckpt["images"], samples)
            self.assertEqual(ckpt["model"]["updates"].item(), count)
            self.assertTrue(ckpt["optimizer"]["state"])
            events = store.latest("elastic")
            if operator_cycle:
                self.assertEqual([r["phase"] for r in events].count("admitted"), 2)
                removed = next(r for r in events if r["phase"] == "removed")
                self.assertEqual((removed["after_step"], removed["next_sample"]), (9,90))
            return events[-1], configs

    def test_operator_can_remove_and_readmit_a_qualified_candidate(self):
        last, nodes = self.run_job(.8, operator_cycle=True)
        self.assertEqual(last["phase"], "admitted")
        self.assertEqual(nodes[9:13], [2,2,2,2])
        self.assertEqual(nodes[-1], 3)

    def test_accept_and_revert_preserve_global_sample_stream(self):
        for candidate_s, expect, members in [(.8,"admitted",3), (1.2,"reverted",2)]:
            with self.subTest(expect=expect):
                last, counts = self.run_job(candidate_s)
                self.assertEqual(last["phase"],expect)
                self.assertEqual(counts[:4],[2]*4)
                self.assertEqual(counts[-1],members)

    def test_failed_uncommitted_backward_retries_same_positions(self):
        last, counts = self.run_job(.8,fail="trial")
        self.assertEqual(last["phase"],"reverted")
        self.assertIn(3, counts)
        self.assertEqual(counts[-1], 2)

    def test_admitted_worker_loss_reverts_and_retries_only_the_uncommitted_batch(self):
        for failure, kind, expected_step, samples in (
            ("admitted", "timeout", 8, 10),
            ("admitted-tail", "disconnect", 12, 5),
        ):
            with self.subTest(failure=failure):
                last, counts = self.run_job(.8, fail=failure)
                self.assertEqual(last["phase"], "reverted")
                self.assertEqual(last["from_phase"], "admitted")
                self.assertEqual(last["failure"], kind)
                self.assertEqual(last["after_step"], expected_step)
                self.assertEqual(last["next_sample"], expected_step * 10)
                self.assertEqual(last["global_batch"], 10)
                self.assertEqual(last["retry_samples"], samples)
                self.assertEqual(counts[4:expected_step], [3] * (expected_step - 4))
                self.assertEqual(counts[expected_step:], [2] * (13 - expected_step))

    def test_admitted_worker_does_not_hide_unqualified_failures(self):
        for failure in ("candidate-error", "candidate-exit", "metal", "original"):
            with self.subTest(failure=failure):
                self.run_job(.8, fail=failure)

    def test_candidate_reconnects_and_probes_only_held_out_data(self):
        node = dict(name="book", host="mac.local", python="/bin/python3")
        cfg = dict(code_dir="/work", elastic=dict(candidate="book", pool="pool.toml",
                   probe_seconds=20, probe_samples=4, microbatch=2))
        ident = dict(model="same", manifest="same", samples=40, torch="same")
        group = Mock(members=[dict(ident, host="studio")])
        with TemporaryDirectory() as tmp:
            base = Path(tmp)
            probe = CandidateProbe(cfg, group, base, MetricsLog(base/"test.sqlite3"))
            link = Mock()
            link.call.side_effect = [dict(ident, host="mac"), {}, {}]
            link.step.return_value = {"row": dict(pressure=1, count=4)}
            try:
                with patch("lulouchi.core.elastic.Link", return_value=link), \
                     patch("lulouchi.core.elastic.read_config", return_value={"cluster":{"workers":[node]}}), \
                     patch.object(probe.stop,"wait"), \
                     patch("lulouchi.core.elastic.subprocess.run", side_effect=[Mock(returncode=255),Mock(returncode=0)]) as ping:
                    _, actual, rows = probe.prepare({"weights":[]})
                self.assertEqual(ping.call_count, 2)
                self.assertEqual(actual["host"], "mac")
                self.assertEqual(len(rows),3)
                self.assertEqual(link.step.call_count,4)
                self.assertEqual(link.call.call_args.args[0]["plan"]["offset"],24)
            finally:
                probe.close()
            link.close.assert_called_once()

    def test_uncertainty_and_capacity_split(self):
        keep, gain, noise = admission(dict(images_s=100,relative_se=.02),dict(images_s=101,relative_se=.02))
        self.assertFalse(keep)
        self.assertLess(gain,noise)
        rows=[dict(shards=[50,50], ranks=[rank_row(list(range(50)),1.)]*2)]*3
        shards=propose(rows,[rank_row(list(range(20)),1.)]*3)
        self.assertEqual(sum(shards),100)
        self.assertLess(shards[-1],shards[0])
