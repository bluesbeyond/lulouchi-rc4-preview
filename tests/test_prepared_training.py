from pathlib import Path
import platform
import subprocess
import tempfile
import time
import unittest
from unittest.mock import patch
from types import SimpleNamespace

from lulouchi.core.plan import distribute, sections
from lulouchi.monitor import ResourceProfiler
from lulouchi.monitoring.metrics_log import MetricsLog
from lulouchi.pool_config import allocation, read_config, set_enabled
from lulouchi.prepare.node_setup import environment, fingerprint
from lulouchi.prepare.project import Project
from lulouchi.prepare.session import latencies


class PreparationTests(unittest.TestCase):
    def test_repairs_ready_environment_with_missing_isolated_package(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "envs/example"
            python = root / "bin/python"
            python.parent.mkdir(parents=True)
            python.touch()
            (root / ".ready").touch()
            args = dict(workspace=tmp, key="example", version=platform.python_version(),
                        requirements="", wheel_name="lulouchi-0.7.0rc2-py3-none-any.whl", wheel="")
            with (
                patch("lulouchi.prepare.node_setup.venv.EnvBuilder") as builder,
                patch("lulouchi.prepare.node_setup.subprocess.run",
                      side_effect=[SimpleNamespace(returncode=1), None, None, None]) as run,
            ):
                self.assertEqual(environment(args)["python"], str(python))
            builder.return_value.create.assert_called_once_with(root)
            commands = [call.args[0] for call in run.call_args_list]
            self.assertEqual(commands[0], [str(python), "-I", "-c", "import lulouchi"])
            self.assertEqual(commands[1][:5], [str(python), "-I", "-m", "pip", "install"])
            self.assertEqual(commands[-1], commands[0])

    def test_oversized_candidate_is_rejected_before_initial_trial(self):
        from lulouchi.core.job import probe
        group = SimpleNamespace(members=[{"samples": 16}])
        settings = dict(initial_shards=[2, 2], initial_micro=[1, 1], micro_limits={"a": 2, "b": 2},
                        probe={"candidates": [{"shards": [2, 3], "microbatches": [1, 2]}]})
        with self.assertRaisesRegex(ValueError, "four complete probe batches"):
            probe(group, settings, None, None)

    def test_fixed_worker_timeout_covers_setup_and_gradient_reply(self):
        from lulouchi.fixed_training import Link
        node = dict(name="fixture", host="fixture", python="/usr/bin/python3")
        for call in ("setup", "step"):
            with self.subTest(call=call), patch("lulouchi.fixed_training.ssh_args",
                    return_value=["/bin/sh", "-c", "exec /bin/sleep 30"]):
                link = Link(node, "/tmp", subprocess.DEVNULL, timeout=.15)
                try:
                    with self.assertRaisesRegex(TimeoutError, "fixture"):
                        if call == "setup":
                            link.call({"op": "init"})
                        else:
                            link.step({"op": "step"}, time.perf_counter())
                finally:
                    link.close()
                self.assertIsNotNone(link.proc.poll())

    def test_disconnected_fixed_worker_fails_before_any_gradient_is_returned(self):
        from lulouchi.fixed_training import Link
        node = dict(name="fixture", host="fixture", python="/usr/bin/python3")
        with patch("lulouchi.fixed_training.ssh_args", return_value=["/bin/sh", "-c", "exit 1"]):
            link = Link(node, "/tmp", subprocess.DEVNULL, timeout=2)
            try:
                with self.assertRaises((EOFError, BrokenPipeError)):
                    link.step({"op": "step"}, time.perf_counter())
            finally:
                link.close()
            self.assertEqual(link.proc.returncode, 1)

    def project(self, directory):
        root = Path(directory)
        for name in ("code", "images"):
            (root / name).mkdir()
            (root / name / "sample").write_text(name)
        config = root / "config.toml"
        config.write_text(
            f'[cluster]\nworkers=[]\n[prepare]\nworkspace="{root}/managed"\n'
            'code="code"\ndataset="images"'
        )
        return Project(config)

    def test_repeated_sync_and_interrupted_publication(self):
        with tempfile.TemporaryDirectory() as tmp:
            project = self.project(tmp)
            first = project.sync()
            data = Path(first["dataset"]["path"])
            self.assertEqual(data.joinpath("sample").read_text(), "images")
            self.assertEqual(project.sync(), first)
            project.source("dataset").joinpath("sample").write_text("changed")
            run = __import__("subprocess").run

            def failing(argv, **kwargs):
                if argv[0] == "/usr/bin/rsync":
                    raise OSError("transfer interrupted")
                return run(argv, **kwargs)

            with patch("subprocess.run", side_effect=failing), self.assertRaises(OSError):
                project.sync()
            self.assertEqual(project.record_for("sync")["dataset"], first["dataset"])
            self.assertFalse(list(data.parent.glob(".stage-*")))
            self.assertNotEqual(project.sync()["dataset"]["sha256"], first["dataset"]["sha256"])
            self.assertEqual((data / "sample").read_text(), "images")

    def test_links_must_resolve_inside_the_release(self):
        with tempfile.TemporaryDirectory() as tmp:
            project = self.project(tmp)
            root = project.source("dataset")
            (root / "alias").symlink_to("sample")
            first = fingerprint(root)
            self.assertEqual(project.sync()["dataset"]["sha256"], first["sha256"])
            (root / "outside").symlink_to("../code/sample")
            with self.assertRaisesRegex(ValueError, "inside"):
                fingerprint(root)

    def test_bridge_route_and_source_are_both_required(self):
        with tempfile.TemporaryDirectory() as tmp:
            project = self.project(tmp)
            node = dict(name="B", host="10.1.1.3", bind_address="10.1.1.2")
            project.nodes.append(node)
            with (
                patch("subprocess.check_output", side_effect=["interface: en0\n", "inet 10.1.1.2 "]),
                self.assertRaises(ValueError),
            ):
                project.route(node)
            with (
                patch(
                    "subprocess.check_output", side_effect=["interface: bridge0\n", "inet 10.1.1.20 "]
                ),
                self.assertRaises(ValueError),
            ):
                project.route(node)
            with patch(
                "subprocess.check_output",
                side_effect=["interface: bridge0\n", "inet 10.1.1.2 ", "time=1 ms\ntime=3 ms"],
            ):
                (row,) = latencies(project)
                self.assertEqual((row["median_ms"], row["p95_ms"], row["replies"]), (2, 3, 2))

    def test_manual_selection_order(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "inventory.toml").write_text(
                '[cluster]\nworkers=[{name="b",host="b"},{name="m",host="m"}]'
            )
            path = root / "job.toml"
            path.write_text('[cluster]\ninventory="inventory.toml"\nmembers=["m","b"]')
            self.assertEqual([n["host"] for n in read_config(path)["cluster"]["workers"]], ["m", "b"])
            path.write_text('[cluster]\ninventory="inventory.toml"\nmembers=["missing"]')
            with self.assertRaises(ValueError):
                read_config(path)

    def test_scoped_ipv6_route_uses_ipv6_table(self):
        with tempfile.TemporaryDirectory() as tmp:
            project = self.project(tmp)
            node = dict(name="peer", host="user@fe80::2%bridge0", bind_address="fe80::1%bridge0")
            with patch("subprocess.check_output", side_effect=[
                "interface: bridge0\n", "inet6 fe80::1%bridge0 prefixlen 64"
            ]) as query:
                project.route(node)
            self.assertEqual(query.call_args_list[0].args[0],
                             ["/sbin/route", "-n", "get", "-inet6", "fe80::2%bridge0"])

    def test_allocation_changes_future_jobs_and_keeps_monitor_members(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            inv = root / "machines.toml"
            inv.write_text('[cluster]\nselection="allocation.json"\nworkers=[{name="B",host="studio"}]')
            config = root / "job.toml"
            config.write_text('[cluster]\ninventory="machines.toml"\nshard_weights=[26,24]')
            before = read_config(config)
            set_enabled(config, "B", False)
            self.assertEqual(before["cluster"]["shard_weights"], [26, 24])
            self.assertEqual(read_config(config)["cluster"]["shard_weights"], [26])
            self.assertEqual(read_config(config)["cluster"]["workers"], [])
            self.assertEqual(len(read_config(config, all_workers=True)["cluster"]["workers"]), 1)
            self.assertFalse(allocation(inv)["workers"][0]["enabled"])
            set_enabled(inv, "B", True)
            self.assertEqual(read_config(config), before)
            with self.assertRaises(ValueError):
                set_enabled(config, "unknown", True)

    def test_tail_including_smaller_than_rank_count(self):
        for n in range(3, 100):
            groups = list(sections(n, [5, 4, 3]))
            self.assertEqual(sum(sum(s) * count for s, count in groups), n)
            self.assertTrue(all(len(s) == 3 and min(s) > 0 and sum(s) <= 12 for s, _ in groups))
        self.assertEqual(sum(distribute(6155, [2600, 2400, 1155])), 6155)

    def test_resource_history_survives_sampler_restart(self):
        with tempfile.TemporaryDirectory() as tmp:
            project = self.project(tmp)
            db = Path(tmp) / "history.sqlite3"
            sampler = ResourceProfiler(project.path, MetricsLog(db))
            sampler.reload()
            sampler.publish(True)
            reopened = ResourceProfiler(project.path, MetricsLog(db))
            self.assertEqual(list(reopened.history), list(sampler.history))
            self.assertEqual(len(MetricsLog(db).latest("resources")), 1)


if __name__ == "__main__":
    unittest.main()
