import tempfile
import time
import unittest
from pathlib import Path

from lulouchi.monitoring.metrics_log import MetricsLog
from lulouchi.training_ui import TrainingUI


class TrainingUITest(unittest.TestCase):
    def test_real_job_arguments_history_and_restart(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            config = root / "pool.toml"
            config.write_text("[cluster]\nworkers=[]\n")
            script = root / "my script.py"
            script.write_text(
                "import sys\nfrom pathlib import Path\n"
                "gate = Path(sys.argv[1])\n"
                "import time\n"
                "for i in range(150):\n"
                "    if gate.exists(): break\n"
                "    time.sleep(0.1)\n"
                "assert sys.argv[2:] == ['two words']\nprint('finished the test')\n"
            )
            gate = root / "gate"
            ui = TrainingUI(config, [], root / "runs", [f"'{script}' '{gate}' 'two words'"])
            job = ui.start("0")
            reopened = TrainingUI(config, [script], root / "runs")
            try:
                self.assertEqual(reopened.jobs()["active"], job)
                with self.assertRaises(BlockingIOError):
                    reopened.start("0")
            finally:
                gate.touch()
            deadline = time.monotonic() + 15
            while reopened.active() is not None and time.monotonic() < deadline:
                time.sleep(0.05)
            self.assertEqual(reopened.detail(job)["state"]["phase"], "complete")
            self.assertIn(b"finished the test", reopened.console(job))
            self.assertEqual(reopened.jobs()["jobs"][0]["id"], job)
            for bad in ("../", "/etc", ".ui", "missing"):
                with self.assertRaises(FileNotFoundError):
                    reopened.paths(bad)
            with self.assertRaises(ValueError):
                reopened.start(str(script))

    def test_prepared_choices_and_previous_cli_log(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            cfg = root / "job.toml"
            cfg.write_text('[cluster]\nworkers=[]\n[prepare]\ncode="workload"\n')
            (root / "workload").mkdir()
            (root / "workload" / "train.py").touch()
            ui = TrainingUI(cfg, ["train.py"], root / "runs")
            self.assertEqual(set(ui.jobs()["tasks"]), {"0", "probe", "fit"})
            MetricsLog(ui.root / "cli-01" / "training.sqlite3").append("state", {"phase":"complete"})
            self.assertEqual(ui.jobs()["jobs"], [{"id":"cli-01","label":"cli-01","phase":"complete"}])
            self.assertFalse(ui.detail("cli-01")["console"])

    def test_metrics_legacy_name_reads_the_same_log(self):
        from lulouchi.monitor import ResourceProfiler, Sampler
        from lulouchi.monitoring.store import Store
        self.assertIs(ResourceProfiler, Sampler)
        self.assertIs(Store, MetricsLog)
        with tempfile.TemporaryDirectory() as temp:
            db = Path(temp) / "training.sqlite3"
            Store(db).append("steps", {"step": 1})
            self.assertEqual(MetricsLog(db).latest("steps"), [{"step": 1}])
