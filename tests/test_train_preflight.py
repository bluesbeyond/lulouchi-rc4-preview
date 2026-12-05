import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from lulouchi import train_clean_node as probe, resource_probe


class TrainingPreflightTest(unittest.TestCase):
    def test_app_observation_follows_children_and_matches_exact_bundle(self):
        lines = ("10 1 100 1:02.50 /Applications/Example.app/Contents/MacOS/Example\n"
                 "12 11 20 0:00.25 /usr/bin/helper\n11 10 35 1-02:03:04 /usr/bin/child\n"
                 "13 1 400 0:00.34 /Applications/AnotherExample.app/Contents/MacOS/App")
        with patch.object(resource_probe, "run", return_value=lines.encode()):
            records = resource_probe.app_processes("Example")
        self.assertEqual(set(records), {"10", "11", "12"})
        self.assertEqual(records["10"], {"rss_bytes": 100*1024, "cpu_seconds": 62.5})
        self.assertEqual(records["11"]["cpu_seconds"], 93784)

    def test_idle_gate_reports_system_and_app_activity_separately(self):
        def row(t, ticks, gpu, free, app_cpu):
            return dict(at=t, physical_free_bytes=free, idle=dict(ticks=ticks, gpu_pct=gpu,
                        thermal="nominal", app={"3": dict(rss_bytes=32, cpu_seconds=app_cpu)}))
        a = row(1, [0, 0, 0, 0], 0, 80, 12)
        b = row(5, [2, 0, 98, 0], 5, 81, 12.2)
        window, reasons = probe.idle_window([a, b], 100, {"tensor_after": 0}, "Example")
        self.assertEqual(reasons, [])
        self.assertAlmostEqual(window["app_cpu_cores"][0], .05)
        b = row(5, [22, 0, 78, 0], None, 74, 12.2)
        _, reasons = probe.idle_window([a, b], 100, {"tensor_after": 8}, None)
        self.assertEqual(len(reasons), 4)

    def test_allows_monitors_and_identifies_compute(self):
        for cmd in ("python /opt/homebrew/bin/asitop",
                    "python -m lulouchi monitor pool.toml --port 8791",
                    "/env/python3.11 /env/lulouchi monitor pool.toml --port 8791",
                    "python -m lulouchi train monitor --run-dir run",
                    "python - 10.1.1.2 sample"):
            self.assertTrue(probe.role("/env/python", cmd)[1])
        self.assertFalse(probe.role("/env/python", "python train.py")[1])

    def test_fixed_job_supervisors_and_live_trainers_are_distinguished(self):
        for cmd in ("python -u -m examples.resnet50_match full-epoch directory",
                    "python -u -m examples.resnet50_remote_group native directory BMA",
                    "python /Users/test/.cache/lulouchi/coordinator-jobs/q/access.py supervise job"):
            self.assertTrue(probe.role("/env/python", cmd)[1])
        for cmd in ("python -u -m lulouchi.fixed_training",
                    "python -u -m examples.resnet50_match child run BMA formal"):
            self.assertFalse(probe.role("/env/python", cmd)[1])

    def test_reviewed_observer_matches_only_the_full_command(self):
        with tempfile.TemporaryDirectory() as tmp:
            script = Path(tmp) / "serve.py"
            script.write_bytes(b"# reviewed observer")
            exact = f"/bin/python {script} train ui"
            rule = dict(script=str(script), command=exact, sha256=hashlib.sha256(script.read_bytes()).hexdigest())
            for valid in (True, False):
                with patch.object(probe, "command", side_effect=[
                        "41 100 /bin/python\n42 200 /bin/python", f"41 {exact}\n42 {exact} --train"]):
                    rows = probe.processes(set(), [rule])
                self.assertEqual([row["allowed"] for row in rows], [valid, False])
                script.write_bytes(b"# revised observer")

    def test_pressure_swap_capacity_and_processes_are_checked(self):
        def report(*, require_quiet=True, **change):
            base = dict(pressure=1, available_estimate=70*2**30, swapouts=400,
                        processes=[dict(pid=10, role="asitop", allowed=True)])
            with patch.object(probe, "snapshot", side_effect=[base, dict(base, **change)]), \
                 patch.object(probe.subprocess, "check_output", return_value=json.dumps({"result": 1048576})), \
                 patch.object(probe, "command", return_value=str(96*2**30)), patch.object(probe.time, "sleep"):
                return probe.sample_node(56, 0, 2, 1, require_quiet=require_quiet)
        self.assertTrue(report()["ready"])
        self.assertFalse(report(pressure=2)["ready"])
        self.assertFalse(report(swapouts=401)["ready"])
        self.assertFalse(report(available_estimate=55*2**30)["ready"])
        self.assertFalse(report(processes=[dict(pid=11,role="Python train.py",allowed=False)])["ready"])
        observed = report(require_quiet=False, processes=[dict(pid=11,role="Python background",allowed=False)])
        self.assertTrue(observed["ready"])
        self.assertEqual(observed["samples"][-1]["processes"][0]["pid"], 11)
        self.assertFalse(report(require_quiet=False, pressure=2)["ready"])
