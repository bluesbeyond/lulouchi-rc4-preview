from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from lulouchi.job_files import load, save
from lulouchi.monitoring.metrics_log import MetricsLog
from lulouchi.monitoring.probe import view, watch
from lulouchi.prepare import qualification
from lulouchi.prepare.session import dispatch


class ProbeHistoryTests(unittest.TestCase):
    def test_pool_view_publishes_only_sanitized_probe_fields(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            config = root / "job.toml"
            config.write_text('[cluster]\nworkers=[{host="user@host"}]\n')
            run = root / "private-job-name"
            watch(config, root / ".lulouchi" / "job", run)
            self.assertEqual(view(config)["phase"], "pending")
            store = MetricsLog(run / "training.sqlite3")
            store.append("state", dict(phase="running", action="probe", error="/private/value"))
            trial = dict(shards=[5, 3], microbatches=[2, 2], images_s=7., root_wait_s=.2,
                         replicates=6, path="/private/value")
            store.append("trials", trial)
            data = view(config)
            self.assertEqual(data["phase"], "running")
            self.assertIsNone(data["recommendation"])
            self.assertEqual(data["candidates"][0]["shards"], [5, 3])
            self.assertNotIn("private", str(data))
            self.assertNotIn("user@host", str(data))
            save(run / "selection.json", trial)
            store.append("state", dict(phase="complete", action="probe"))
            self.assertEqual(view(config)["recommendation"]["batch"], 8)
            config.write_text('[cluster]\nworkers=[]\n')
            self.assertEqual(view(config)["phase"], "stale")
            self.assertEqual(view(config, run)["recommendation"]["shards"], [5, 3])

    def test_fit_probes_first_and_requalifies_a_replaced_device(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            config = root / "prepare.toml"
            config.write_text('[cluster]\nworkers=[{host="worker"}]\n')
            state = root / ".lulouchi" / config.stem
            project = SimpleNamespace(path=config, state=state, cfg={"cluster": {"workers": []}, "training": {}})
            project.record = lambda key, **data: save(state / f"{key}.json", data)
            project.record_for = lambda key: load(state / f"{key}.json")
            cfg = dict(identity="current", peers=[dict(name="worker")], names=["local", "worker"],
                       model={}, code_dir=str(root), micro_limits={"local": 2, "worker": 2}, runtime="test")
            devices = ["a" * 64, "b" * 64]
            actions = []

            def child(argv, **_):
                action, path = argv[-2:]
                actions.append(action)
                if action == "probe":
                    run = Path(path)
                    store = MetricsLog(run / "training.sqlite3")
                    store.append("setup", dict(members=[dict(probe_fingerprint=device, model="initial")
                                                        for device in devices]))
                    save(run / "selection.json", dict(shards=[4, 4], microbatches=[2, 2]))
                return SimpleNamespace(returncode=0)

            with (patch("lulouchi.prepare.session.configuration", side_effect=lambda _: dict(cfg)),
                  patch("lulouchi.prepare.session.latencies", return_value=[]),
                  patch("lulouchi.prepare.session.subprocess.run", side_effect=child),
                  patch("lulouchi.prepare.qualification.live_devices", side_effect=lambda _: devices)):
                dispatch(project, "fit", root / "first")
                dispatch(project, "fit", root / "same-devices")
                devices[1] = "c" * 64
                dispatch(project, "fit", root / "replacement")
            self.assertEqual(actions, ["probe", "fit", "fit", "probe", "fit"])
            self.assertEqual(load(root / "replacement" / "session.json")["qualification"]["devices"]["worker"], "c" * 64)

    def test_elastic_history_requires_workload_and_live_fingerprint_match(self):
        cfg = dict(manifest="one", code_digest="code", env_key="env", seed=1, names=["local", "worker"],
                   plan=dict(shards=[4, 4], microbatches=[2, 2]), elastic=dict(candidate="new", microbatch=1))
        published = dict(cfg, names=["local", "worker", "new"], micro_limits={"local": 2, "worker": 2, "new": 1})
        members = [dict(probe_fingerprint=part * 64, model="initial") for part in "abc"]
        history = dict(qualification=qualification.record(published, {"shards": [4, 3, 1]}, members))
        entry = qualification.elastic_history(cfg, history)
        qualification.verify_members(["new"], members[2:], entry)
        with self.assertRaisesRegex(ValueError, "Current equipment"):
            qualification.verify_members(["new"], members[1:2], entry)
        with self.assertRaisesRegex(ValueError, "different workload"):
            qualification.elastic_history(dict(cfg, manifest="other"), history)
        with self.assertRaisesRegex(ValueError, "requires prepared probe history"):
            qualification.elastic_history(cfg, {})


if __name__ == "__main__":
    unittest.main()
