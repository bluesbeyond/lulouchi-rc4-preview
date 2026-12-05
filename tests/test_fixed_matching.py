import hashlib
import struct
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from examples import resnet50_match as match
from lulouchi.fixed_dashboard import milestones
from lulouchi.fixed_training import ShardSampler, hash_model


class FixedMatchingTests(unittest.TestCase):
    def test_hash_does_not_require_numpy_and_preserves_tensor_order(self):
        model = torch.nn.Module()
        model.register_buffer("window", torch.arange(12, dtype=torch.int32).reshape(3, 4)[1:, 1:].T)
        model.register_buffer("empty", torch.empty(0))
        expected = hashlib.sha256(b"window" + struct.pack("=6i", 5, 9, 6, 10, 7, 11) + b"empty")
        self.assertEqual(hash_model(model), expected.hexdigest())

    def test_shards_reconstruct_order_with_partial_microbatches(self):
        shards, micros = (9, 4, 7), (2, 3, 4)
        ranks = []
        for rank, micro in enumerate(micros):
            sampler = ShardSampler()
            sampler.configure(shards, rank, micro, 40)
            batches = list(sampler)
            self.assertTrue(all(0 < len(batch) <= micro for batch in batches))
            ranks.append([idx for batch in batches for idx in batch])
        for step in range(2):
            actual = []
            for values, count in zip(ranks, shards):
                actual.extend(values[step * count:(step + 1) * count])
            self.assertEqual(actual, list(range(20 * step, 20 * (step + 1))))

    def test_capacity_plan_requires_three_repetitions(self):
        with self.assertRaisesRegex(ValueError, "Three"):
            match.mean_plan([], "AM")

    def test_reference_probe_compares_distinct_partitions_at_fixed_micro(self):
        from examples.resnet50_powered_probe import compare_partitions
        def rank(count, seconds, delivery):
            return dict(count=count, mps_forward_s=seconds/3, mps_backward_s=2*seconds/3,
                        loader_wait_s=0, read_decode_worker_s=0, augment_worker_s=0,
                        gradient_delivery_s=delivery, loader_cpu_s=0, pressure=1)
        rows = [dict(ranks=[rank(1300, 5.2, 0), rank(700, 5.95, 6.75)], step_s=7)] * 3
        options = compare_partitions("AM", [1300, 700], [200, 110], rows)
        self.assertGreater(options[0][0], 1300)
        self.assertNotIn((1300, 700), options)
        self.assertEqual(len(options), len(set(options)))
        self.assertTrue(all(sum(option) == 2000 for option in options))

    def test_scaled_shards_cover_each_global_batch_and_exact_deciles(self):
        from examples.resnet50_load_probe import repartition
        for batch in (2000, 2500, 3125):
            for original in ([2000], [1400, 600], [900, 400, 700], [1100, 900]):
                scaled = repartition(original, batch)
                self.assertEqual(sum(scaled), batch)
                self.assertEqual(50_000 % batch, 0)
                self.assertTrue(all(abs(new - old * batch / 2000) < 1 for new, old in zip(scaled, original)))

    def test_requested_macbook_rest_holds_until_both_studio_jobs_finish(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            match.save(root / "queue-order.json", dict(order=["A","AB","AM","AMB"], before_macbook=["A","AB"]))
            order, required = match.queue_settings(root)
            self.assertEqual(order[:2], ["A","AB"])
            self.assertTrue(match.may_start(root, "A", required))
            for case in required:
                self.assertFalse(match.may_start(root, "AMB", required))
                folder = root / "formal" / case
                folder.mkdir(parents=True)
                match.save(folder / "timing.json", dict(exit_code=0))
            self.assertTrue(match.may_start(root, "AMB", required))

    def test_truncated_last_record_is_excluded(self):
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            (folder / "steps.jsonl").write_bytes(b'{"step":1}\n{"step":')
            self.assertEqual(match.samples(folder), [{"step": 1}])

    def test_optional_studio_b_is_in_the_report_and_macbook_gate(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            match.save(root / "queue-order.json", dict(order=["A", "AB", "B", "AM", "AMB"],
                       before_macbook=["A", "AB", "B"]))
            order, prerequisites = match.queue_settings(root)
            self.assertIn("B", match.report_cases(root))
            self.assertTrue(match.may_start(root, "B", prerequisites))
            self.assertLess(order.index("B"), order.index("AMB"))
            for case in ("A", "AB", "B"):
                self.assertFalse(match.may_start(root, "AMB", prerequisites))
                folder = root / "formal" / case
                folder.mkdir(parents=True)
                match.save(folder / "timing.json", dict(exit_code=0))
            self.assertTrue(match.may_start(root, "AMB", prerequisites))

    def test_remote_control_native_reentry_preserves_finished_timing(self):
        from examples.resnet50_remote_group import native
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            folder = root / "formal" / "B"
            folder.mkdir(parents=True)
            match.save(folder / "timing.json", dict(process_s=123, exit_code=0))
            with patch("examples.resnet50_remote_group.launch") as launch:
                native(root, "B")
                native(root, "B")
                launch.assert_not_called()
            self.assertEqual(match.read(root / "finished.json")["timing"]["process_s"], 123)

    def test_b_coordinator_preserves_role_order_and_studio_only_window(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            order = ["A", "BA", "B", "AM", "BM", "BMA"]
            match.save(root / "queue-order.json", dict(order=order, before_macbook=["A", "BA", "B"]))
            self.assertEqual(match.report_cases(root), ["A", "B", "AM", "BM", "BA", "BMA"])
            self.assertFalse(match.may_start(root, "BM", match.queue_settings(root)[1]))

    def test_local_batches_cover_a_partial_epoch_tail_without_repeating_images(self):
        shards = [2500, 1120, 2500]
        total = 500000
        start = total - total % sum(shards)
        tail = match.final_shards(shards, total - start)
        self.assertEqual(sum(tail), total-start)
        positions = []
        for rank, micro in enumerate((250, 140, 250)):
            sampler = ShardSampler()
            sampler.configure(tail, rank, micro, sum(tail))
            sampler.offset = start
            positions.extend(i for batch in sampler for i in batch)
        self.assertEqual(positions, list(range(start,total)))

    def test_local_batch_milestone_uses_the_actual_completed_step(self):
        rows = [dict(begin=i, end=i+1, offset=(i+1)*6120, loss=1, shards=[2500,1120,2500])
                for i in range(9)]
        milestones_reached = milestones(rows)
        self.assertEqual([r["images"] for r in milestones_reached], [55080])
        self.assertEqual(milestones_reached[0]["segment_images_s"], 6120)

    def test_safety_fallback_archives_only_failed_studio_attempt(self):
        from examples.resnet50_local_batch import lower_failed_batch
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            job = root / "variants" / "BA-5000"
            folder = job / "formal/BA"
            folder.mkdir(parents=True)
            (job / "plans").mkdir()
            match.save(job / "config.json", {"studio_batch_fallback": {"levels": [2500,2250]}})
            match.save(job / "plans/BA.json", {"shards": [2500,2500]})
            (folder / "run.log").write_text("saved training log")
            self.assertFalse(lower_failed_batch(job, "SSH connection lost"))
            self.assertTrue(lower_failed_batch(job, "MPS backend out of memory"))
            state = match.read(job / "lower-batch.json")
            self.assertEqual(state["next_size"], 2250)
            self.assertEqual((Path(state["archive"])/"run.log").read_text(), "saved training log")
            self.assertFalse(folder.exists())

    def test_milestones_include_time_between_steps(self):
        rows = [
            dict(begin=1, end=9, offset=50000, loss=4, shards=[30000, 20000]),
            dict(begin=11, end=22, offset=100000, loss=2, shards=[30000, 20000]),
        ]
        result = milestones(rows)
        self.assertEqual(result[0]["total_s"], 8)
        self.assertEqual(result[1]["segment_s"], 13)
        self.assertEqual(result[1]["loss"], 3)
        self.assertEqual(result[1]["segment_loss"], 2)

    def test_full_epoch_report_counts_all_fifty_paired_blocks(self):
        import json
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            match.save(root / "config.json", dict(training_images=500_000, plan_source="reference"))
            match.save(root / "probe-budget.json", {})
            (root / "plans").mkdir()
            for case in match.CASES:
                match.save(root / "plans" / f"{case}.json", dict(shards=[2000], micro=[200]))
            for case in ("A", "AM"):
                folder = root / "formal" / case
                folder.mkdir(parents=True)
                ranks = [dict(system_peak_bytes=100, memory=dict(process_peak_bytes=50))] * len(case)
                before = 0
                rows = []
                for step in range(250):
                    # The groups diverge only after the first 100,000 images.
                    duration = 1 if case == "A" or step < 50 else 2
                    rows.append(dict(begin=before,end=before+duration, sync_wait_s=0, ranks=ranks,
                                     offset=2000*(step+1),loss=1,
                                     shards=[2000] if case=="A" else [1300,700],micro=[200]*len(case)))
                    before += duration
                (folder / "steps.jsonl").write_text("".join(json.dumps(r)+"\n" for r in rows))
                match.save(folder / "result.json", dict(images=500_000, training_s=before, images_s=500_000/before,
                                                         last_batch_loss=1,train_loss=1))
                match.save(folder / "timing.json", dict(process_s=before+2,exit_code=0))
            with patch("builtins.print"):
                match.report(root, partial=True)
            summary = match.read(root / "interim.json")
            self.assertEqual(len(summary["groups"]["AM"]["block_seconds"]), 50)
            self.assertLess(summary["gains"]["AM"]["ci95"][1], 0)
            self.assertIn("500,000", (root / "interim.md").read_text())


if __name__ == "__main__":
    unittest.main()
