"""Exercise run-owned resource archives with standard-library child processes."""

from contextlib import closing, contextmanager, nullcontext, redirect_stdout
from http.client import HTTPResponse
import io
import json
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
from tempfile import TemporaryDirectory
import time
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch

from lulouchi.__main__ import main
from lulouchi.monitoring.metrics_log import MetricsLog


REPO = Path(__file__).resolve().parents[1]
FIRST = 1_800_000_000.0
SECOND = FIRST + 5.0


def start_fixture_probe(key, node, interval):
    if node.get("host") == "worker.invalid":
        source = "import sys; print('fixture probe unavailable', file=sys.stderr); sys.exit(9)"
    else:
        source = """
import json, sys, time
interval = float(sys.argv[1])
while True:
    print(json.dumps(dict(id='fixture-controller', name='Fixture controller',
                          memory_total=400, memory_available=300, cpu_cores=4, logical_cores=4,
                          ticks=[1, 2, 3, 4], mono=time.monotonic(), sample_at=time.time())), flush=True)
    time.sleep(interval)
"""
    return subprocess.Popen([sys.executable, "-c", source, str(interval)], stdout=subprocess.PIPE,
                            stderr=subprocess.DEVNULL)


def wait_for_archive(folder, *, worker_error=False):
    """Wait for the sampler signal without depending on a fixed sleep or sampler period."""
    database = folder / "resources.sqlite3"
    until = time.monotonic() + 8
    while time.monotonic() < until:
        try:
            with closing(sqlite3.connect(database.as_uri() + "?mode=ro", uri=True, timeout=.1)) as db:
                rows = db.execute("SELECT payload FROM records WHERE stream='resources' ORDER BY id DESC")
                for payload, in rows:
                    nodes = json.loads(payload)["nodes"]
                    local = any(n.get("id") == "fixture-controller" and n.get("online") for n in nodes)
                    error = any(n.get("host") == "worker.invalid" and n.get("error") for n in nodes)
                    if local and (error or not worker_error):
                        return
        except sqlite3.Error:
            # The run and its sampler can start at different points in the same update window.
            pass
        time.sleep(.02)
    raise AssertionError(f"No resource sample was recorded for {database.name}")


def script_job():
    from lulouchi.monitoring.training import record_step

    wait_for_archive(Path(os.environ["LULOUCHI_RUN_DIR"]))
    record_step(step=1, images=4, loss=.5)


def prepared_fixture_job(folder):
    """Run the prepared coordinator with fakes at the hardware and model boundaries."""
    class FixtureGroup:
        members = [{"samples": 4}, {"samples": 4}]

        def __init__(self, cfg, peers, run_dir):
            pass

        def prime_loaders(self, samples):
            return []

        def close(self):
            pass

    def fit(group, cfg, store, run_dir, detect, *, resume=False):
        wait_for_archive(run_dir, worker_error=True)
        store.append("steps", dict(step=1, images=4, loss=.5))
        return dict(steps=1, images=4)

    fixed_training = ModuleType("lulouchi.fixed_training")
    fixed_training.ActiveGroup = FixtureGroup
    fixed_training.ResourceGuardError = RuntimeError
    preflight = ModuleType("lulouchi.train_preflight")
    preflight.check = lambda *args, **kwargs: None
    false_hardware = {"torch": ModuleType("torch"), "lulouchi.fixed_training": fixed_training,
                      "lulouchi.train_preflight": preflight}
    with patch.dict(sys.modules, false_hardware):
        from lulouchi.core import job

        with (
            patch.object(job, "prevent_idle_sleep", return_value=nullcontext()),
            patch.object(job, "thermal_pressure", return_value="nominal"),
            patch.object(job, "fit", fit),
            patch("lulouchi.monitoring.run_resources.start_probe", start_fixture_probe),
        ):
            job.run("fit", Path(folder))


@contextmanager
def replay_server(folder):
    """Exercise the real HTTP handler through memory so no test socket needs to bind."""
    class Request:
        def __init__(self, path):
            self.headers = f"GET {path} HTTP/1.0\r\nHost: localhost\r\n\r\n".encode()
            self.response = io.BytesIO()

        def makefile(self, mode, *args):
            return io.BytesIO(self.headers)

        def sendall(self, data):
            self.response.write(data)

    with (
        patch("lulouchi.train_dashboard.ThreadingHTTPServer") as http_server,
        patch("socket.socket", side_effect=AssertionError("Replay opened a socket")) as connect,
        patch("subprocess.Popen", side_effect=AssertionError("Replay started a process")) as spawn,
    ):
        main(["train", "monitor", "--run-dir", str(folder), "--port", "0", "--resource-port", "1"])
        _, handler = http_server.call_args.args

        def get(path):
            request = Request(path)
            handler(request, ("127.0.0.1", 40000), SimpleNamespace(server_port=80))
            request.response.seek(0)
            with HTTPResponse(SimpleNamespace(makefile=lambda mode: request.response)) as response:
                response.begin()
                return response.status, response.read().decode()

        yield get
        connect.assert_not_called()
        spawn.assert_not_called()


class RunReplayTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        self.folder = self.root / "run"

    def assert_recorded_update(self):
        archive = self.folder / "resources.sqlite3"
        self.assertTrue(archive.is_file())
        samples = MetricsLog(archive).latest("resources")
        sampled_times = [r["sampled_at"] for r in samples
                         if any(n.get("id") == "fixture-controller" and n.get("online") for n in r["nodes"])]
        self.assertTrue(sampled_times, "The run must contain a real fixture sample")
        with closing(sqlite3.connect(self.folder / "training.sqlite3")) as db:
            step_at, step = db.execute("SELECT at,payload FROM records WHERE stream='steps'").fetchone()
            finish_at, state = db.execute(
                "SELECT at,payload FROM records WHERE stream='state' ORDER BY id DESC LIMIT 1"
            ).fetchone()
        step = json.loads(step)
        self.assertEqual(step.get("images", step.get("batch_images")), 4)
        self.assertEqual(json.loads(state)["phase"], "complete")
        self.assertLessEqual(min(sampled_times), step_at)
        self.assertLessEqual(step_at, finish_at)
        with replay_server(self.folder) as get:
            status, payload = get(f"/api/resources?at={step_at}")
            self.assertEqual(status, 200)
            recovered = json.loads(payload)
            self.assertEqual(recovered["status"], "ready")
            self.assertEqual(recovered["training"]["step"]["step"], step["step"])
            self.assertTrue(any(n["id"] == "fixture-controller" for n in recovered["nodes"]))

    def test_script_cli_archives_while_the_script_runs(self):
        config = self.root / "pool.json"
        config.write_text(json.dumps(dict(cluster=dict(workers=[]))))
        script = self.root / "train.py"
        script.write_text("from tests.test_run_replay import script_job\nscript_job()\n")
        with (
            patch.dict(os.environ, {"PYTHONPATH": str(REPO)}),
            patch("lulouchi.monitoring.run_resources.start_probe", start_fixture_probe),
        ):
            main(["train", "run", "--run-dir", str(self.folder), str(config), str(script)])
        self.assert_recorded_update()

    def test_prepared_fit_archives_even_when_the_worker_probe_exits(self):
        from lulouchi.prepare import session
        from lulouchi.prepare.project import Project

        worker = dict(name="fixture-worker", host="worker.invalid", python=sys.executable)
        code = self.root / "code"
        code.mkdir()
        (code / "model.py").touch()
        config = self.root / "prepared.json"
        config.write_text(json.dumps(dict(
            cluster=dict(workers=[worker]), prepare=dict(workspace=str(self.root / "workspace")),
            model=dict(file="model.py", factory="build"),
            workload=dict(dataset="dataset", loss="loss", optimizer="optimizer"),
            training=dict(shards=[2, 2], microbatches=[2, 2]),
        )))
        project = Project(config)
        project.record("sync", code=dict(path=str(code), sha256="code"),
                       dataset=dict(path=str(self.root / "data"), sha256="data"))
        project.record("env", key="fixture", nodes={name: dict(python=sys.executable)
                                                    for name in ("local", worker["name"])})
        identity = session.configuration(project)["identity"]
        probe_run = self.root / "probe"
        session.watch(project.path, project.state, probe_run)
        project.record("plan", identity=identity, qualification={}, shards=[2, 2], microbatches=[2, 2],
                       probe_run=str(probe_run),
                       replicates=3, shard_probe=dict(splits=[[2, 2], [3, 1]]))

        def run_prepared(argv, **kwargs):
            self.assertEqual(argv[1:5], ["-B", "-m", "lulouchi.core.job", "fit"])
            source = "import sys; from tests.test_run_replay import prepared_fixture_job; prepared_fixture_job(sys.argv[1])"
            return subprocess.run([argv[0], "-B", "-c", source, argv[-1]], timeout=15, **kwargs)

        with (
            patch.object(session.qualification, "reusable", return_value=True),
            patch.object(session, "subprocess", SimpleNamespace(run=run_prepared, STDOUT=subprocess.STDOUT)),
            patch.dict(os.environ, {"PYTHONPATH": str(REPO)}),
            redirect_stdout(io.StringIO()),
        ):
            main(["train", "fit", str(config), "--run-dir", str(self.folder)])
        self.assert_recorded_update()
        resources = MetricsLog(self.folder / "resources.sqlite3").latest("resources")
        worker_samples = [n for sample in resources for n in sample["nodes"]
                          if n.get("name") == worker["name"] or n.get("host") == worker["host"]]
        self.assertTrue(worker_samples, "The expected worker must remain visible in the resource archive")
        self.assertTrue(all(not n["online"] for n in worker_samples))
        self.assertTrue(any(n.get("error") for n in worker_samples))

    def create_history(self):
        self.folder.mkdir()
        training = MetricsLog(self.folder / "training.sqlite3")
        resources = MetricsLog(self.folder / "resources.sqlite3")
        for at, free in ((FIRST, 300), (SECOND, 200)):
            nodes = [dict(id="stored-node", name="Recorded node", online=True,
                          memory_total=400, memory_available=free, gpu_pct=0)]
            summary = dict(memory_total=400, memory_available=free, online=1, configured=1)
            with patch("time.time", return_value=at):
                resources.append("resources", dict(sampled_at=at, nodes=nodes, summary=summary))
                resources.append("resource-events", dict(t=at, name="Recorded node", message=str(free)))
            with patch("time.time", return_value=at - .25):
                training.append("steps", dict(step=1 if at == FIRST else 2, images=4 if at == FIRST else 8))
        return resources.path

    def test_replay_selects_historical_sample_without_reaching_live_services(self):
        database = self.create_history()
        before = database.read_bytes()
        with replay_server(self.folder) as get:
            status, page = get(f"/resources?at={FIRST + 1}")
            self.assertEqual(status, 200)
            self.assertTrue("Run telemetry" in page and "api/resources" in page)
            status, current = get("/api/resources")
            self.assertEqual(status, 200)
            current = json.loads(current)
            self.assertEqual(current["sampled_at"], SECOND)
            self.assertEqual(current["training"]["step"]["images"], 8)
            for at in (FIRST, FIRST + 1):
                with self.subTest(at=at):
                    status, payload = get(f"/api/resources?at={at}")
                    self.assertEqual(status, 200)
                    snapshot = json.loads(payload)
                    self.assertEqual(snapshot["status"], "ready")
                    self.assertEqual(snapshot["sampled_at"], FIRST)
                    self.assertEqual(snapshot["nodes"][0]["memory_available"], 300)
                    self.assertEqual(snapshot["nodes"][0]["gpu_pct"], 0)
                    self.assertEqual([row["t"] for row in snapshot["history"]], [FIRST])
                    self.assertEqual([row["t"] for row in snapshot["events"]], [FIRST])
                    self.assertEqual(snapshot["training"]["step"]["images"], 4)
                    self.assertEqual(snapshot["training"]["step"]["at"], FIRST - .25)
            status, payload = get(f"/api/resources?at={SECOND - .125}")
            self.assertEqual(status, 200)
            split = json.loads(payload)
            self.assertEqual(split["sampled_at"], FIRST)
            self.assertEqual(split["training"]["step"]["images"], 8)
            status, payload = get(f"/api/resources?at={FIRST - 1}")
            self.assertEqual(status, 200)
            empty = self.assert_empty_snapshot(payload, "before_first")
            self.assertEqual(empty["history"], [])
            self.assertEqual(empty["events"], [])
            for invalid in ("nan", "inf", "bad", "1&at=2"):
                with self.subTest(invalid=invalid):
                    self.assertEqual(get(f"/api/resources?at={invalid}")[0], 400)
        self.assertEqual(database.read_bytes(), before)

    def test_replay_keeps_the_last_update_when_training_ends_between_samples(self):
        self.create_history()
        training = MetricsLog(self.folder / "training.sqlite3")
        with patch("time.time", return_value=SECOND + 0.5):
            training.append("steps", dict(step=3, images=12))
            training.append("state", dict(phase="complete"))
        with replay_server(self.folder) as get:
            status, payload = get("/api/resources")
        frame = json.loads(payload)
        self.assertEqual(status, 200)
        self.assertEqual(frame["sampled_at"], SECOND)
        self.assertEqual(frame["range"]["end"], SECOND + 0.5)
        self.assertEqual(frame["cursor"], SECOND + 0.5)
        self.assertEqual(frame["training"]["step"]["step"], 3)

    def assert_empty_snapshot(self, payload, reason):
        archive = json.loads(payload)
        self.assertEqual(archive["status"], reason)
        self.assertEqual(archive["nodes"], [])
        self.assertIsNone(archive["sampled_at"])
        self.assertTrue(archive["message"])
        return archive

    def test_missing_and_empty_archives_report_distinct_status(self):
        self.folder.mkdir()
        MetricsLog(self.folder / "training.sqlite3")
        database = self.folder / "resources.sqlite3"
        with replay_server(self.folder) as get:
            status, payload = get("/api/resources")
            self.assertEqual(status, 200)
            self.assert_empty_snapshot(payload, "missing")
            self.assertFalse(database.exists())
            MetricsLog(database)
            status, payload = get("/api/resources")
            self.assertEqual(status, 200)
            self.assert_empty_snapshot(payload, "empty")


if __name__ == "__main__":
    unittest.main()
