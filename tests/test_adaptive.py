import json
import os
from pathlib import Path
import signal
import sqlite3
import tempfile
import unittest
from unittest.mock import patch

import torch

from lulouchi.core.adaptive import PressureRecycle, Recoverable, health, train_attempt
from lulouchi.core.adaptive_config import DEFAULTS, settings
from lulouchi.core.batch_policy import initial_policy, observe, validate
from lulouchi.core.checkpoint import Checkpoints
from lulouchi.core.supervise import request_pause, supervise
from lulouchi.job_files import save
from lulouchi.monitoring.adaptive import view


class Pool(torch.nn.Module):
    def __init__(self, memory=None):
        super().__init__()
        self.module = torch.nn.Linear(1,1)
        self.device = torch.device("cpu")
        self.nodes = [{}]
        self.memory = memory or [0.8]
        self.cache_releases = 0

    def forward(self, x):
        return self.module(x)

    def memory_stats(self, *, release_cache=False):
        self.cache_releases += int(release_cache)
        free = self.memory.pop(0) if len(self.memory)>1 else self.memory[0]
        return [dict(physical_free_fraction=free,pressure=1)]

    def __enter__(self):
        return self

    def __exit__(self,*exc):
        pass


def mean_loss(pool,epoch,first,count):
    x=torch.arange(first,first+count,dtype=torch.float).view(-1,1)/10
    return (pool(x)-x*2+epoch*.02).square().mean()


def optimizer(params):
    return torch.optim.AdamW(params,lr=.005)


class AdaptiveTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root=Path(self.temp.name)
        self.cfg=dict(DEFAULTS,epochs=2,samples_per_epoch=11,batch_sizes=[1,2,4],
                      global_batch=4,checkpoint_steps=2,seed=42,pool="test",initial_batch=4)
        self.task=dict(mean_loss=mean_loss, optimizer=optimizer)

    def train(self, name="run", cfg=None, task=None, factory=None):
        folder=self.root/name
        folder.mkdir(exist_ok=True)
        train_attempt(cfg or self.cfg,"run-v1",folder,open_model=factory or (lambda _:Pool()),
                      task=task or self.task)
        return folder

    def read(self, folder):
        return Checkpoints(folder,"run-v1").read()[0]

    def steps(self, folder):
        with sqlite3.connect(folder/"adaptive-steps.sqlite3") as db:
            return [json.loads(r[0]) for r in db.execute("SELECT record FROM steps ORDER BY step")]

    def test_opt_in_thermal_guard_reports_peer_and_missing_data(self):
        pool = Pool()
        pool.nodes = [{}, {}]
        rows = [dict(host="M3", physical_free_fraction=.8, pressure=1, thermal="nominal"),
                dict(host="M2", physical_free_fraction=.7, pressure=1, thermal="fair")]
        pool.memory_stats = lambda **_: rows
        self.assertEqual(health(pool, self.cfg), .7)
        config = dict(self.cfg, require_nominal_thermal=True)
        with self.assertRaisesRegex(RuntimeError, "M2: thermal='fair'"):
            health(pool, config)
        rows[1].pop("thermal")
        with self.assertRaisesRegex(RuntimeError, "M2: thermal=None"):
            health(pool, config)
        rows[1]["thermal"] = "nominal"
        self.assertEqual(health(pool, config), .7)

    def test_weighted_unequal_tail_and_epoch_coverage(self):
        dirs=[self.train(str(i),dict(self.cfg,initial_batch=i)) for i in (1,2,4)]
        ref=self.read(dirs[-1])
        for directory in dirs:
            ck=self.read(directory)
            self.assertEqual((ck["step"],ck["cursor"]),(6,22))
            for key in ref["model"]:
                torch.testing.assert_close(ref["model"][key],ck["model"][key])
            self.assertEqual([(r["first"],r["stop"]) for r in self.steps(directory)],
                             [(0,4),(4,8),(8,11),(11,15),(15,19),(19,22)])
            self.train(directory.name)
            self.assertEqual(len(self.steps(directory)),6)

    def test_failure_after_adam_mutation_restores_full_checkpoint(self):
        ref=self.read(self.train("reference"))
        calls=[]
        class InjectAfterStep(torch.optim.AdamW):
            def step(opt,*args,**kwargs):
                value=super().step(*args,**kwargs)
                calls.append(1)
                if len(calls)==4:
                    raise RuntimeError("M2: worker connection failed")
                return value
        task=dict(self.task,optimizer=lambda params: InjectAfterStep(params,lr=.005))
        with self.assertRaisesRegex(Recoverable,"worker connection failed"):
            self.train(task=task)
        self.assertEqual(self.read(self.root/"run")["cursor"],11)
        got=self.read(self.train())
        for key in ref["model"]:
            torch.testing.assert_close(ref["model"][key],got["model"][key],rtol=0,atol=0)
        for k,val in ref["optimizer"]["state"].items():
            for f,t in val.items():
                torch.testing.assert_close(t,got["optimizer"]["state"][k][f],rtol=0,atol=0)
        self.assertEqual(len(self.steps(self.root/"run")),6)

    def test_corrupt_latest_falls_back_and_reconciles_ledger(self):
        directory=self.train()
        before=self.read(directory)
        manifest=json.loads((directory/"checkpoints.json").read_text())["generations"][0]
        ck=directory/f"checkpoint-{manifest['slot']}.pt"
        with ck.open("r+b") as out:
            out.seek(50);out.write(b"damage")
        self.train()
        rebuilt=self.read(directory)
        self.assertEqual(rebuilt["cursor"],22)
        for key in before["model"]:
            torch.testing.assert_close(before["model"][key],rebuilt["model"][key],rtol=0,atol=0)
        self.assertEqual([r["step"] for r in self.steps(directory)],list(range(1,7)))
        for p in directory.glob("checkpoint-*.pt"):
            p.write_bytes(b"broken")
        with self.assertRaisesRegex(ValueError,"integrity"):
            self.train()

    def test_failed_publish_keeps_prior_generation(self):
        c=Checkpoints(self.root,"v")
        state=dict(identity="v",step=1,cursor=4)
        c.commit(state)
        with patch("lulouchi.core.checkpoint.os.replace",side_effect=OSError("disk full")):
            with self.assertRaises(OSError):
                c.commit(dict(state,step=2,cursor=8))
        self.assertEqual(c.read()[0],state)

    def test_journal_recovers_view_or_blocks_without_model_replay(self):
        directory=self.train()
        original=self.steps(directory)
        dbfile=directory/"adaptive-steps.sqlite3"
        def no_model(_):
            raise AssertionError("Journal repair started training")
        for bad in ("missing","garbage","modified"):
            if bad=="missing":
                dbfile.unlink()
            elif bad=="garbage":
                dbfile.write_bytes(b"invalid sqlite database")
            else:
                with sqlite3.connect(dbfile) as db:
                    db.execute("UPDATE steps SET record='{}' WHERE step=1")
            self.train(factory=no_model)
            self.assertEqual(self.steps(directory),original)
        block=next((directory/"step-blocks").glob("*.json"))
        expected=block.read_bytes()
        block.unlink()
        self.train(factory=no_model)
        self.assertEqual(block.read_bytes(),expected)

    def test_damaged_manifest_recovers_from_committed_mirror_without_training(self):
        directory=self.train()
        for missing in [False,True]:
            manifest=directory/"checkpoints.json"
            if missing:
                manifest.unlink()
            else:
                manifest.write_text("{")
            def must_not_open(_):
                raise AssertionError("A completed model was opened again")
            self.train(factory=must_not_open)
            self.assertEqual(json.loads(manifest.read_text())["generations"][0]["cursor"],22)
            self.assertEqual(len(self.steps(directory)),6)
        (directory/"checkpoints.json").unlink()
        (directory/"checkpoints.mirror.json").unlink()
        with self.assertRaisesRegex(ValueError,"integrity"):
            self.train()

    def test_controller_steps_grow_or_revert_with_noise(self):
        cfg=dict(self.cfg,initial_batch=1,stable_windows=2)
        p=initial_policy(cfg)
        steady=[1.]*6
        self.assertEqual(observe(p,cfg,.8,steady),"observing")
        self.assertEqual(observe(p,cfg,.8,steady),"trial_increase")
        self.assertEqual(observe(p,cfg,.8,[.8]*6),"measuring")
        self.assertEqual(observe(p,cfg,.8,[.8]*6),"admitted")
        observe(p,cfg,.8,steady);observe(p,cfg,.8,steady)
        observe(p,cfg,.8,steady)
        self.assertEqual(observe(p,cfg,.8,steady),"throughput_revert")
        self.assertEqual((p["index"],p["ceiling"]),(1,1))
        self.assertEqual(observe(p,cfg,.3,steady),"memory_decrease")
        self.assertEqual(p["index"],0)

    def test_soft_pressure_shrinks_and_does_not_cross_epoch_tail(self):
        mem=[.8,.28,.8,.8,.8,.8,.8]
        cfg=dict(self.cfg,global_batch="adaptive")
        directory=self.train(cfg=cfg,factory=lambda _:Pool(mem))
        rows=self.steps(directory)
        self.assertEqual(rows[0]["effective_batch"],4)
        self.assertEqual(rows[1]["effective_batch"],2)
        self.assertEqual([j for r in rows for j in range(r["first"],r["stop"])],list(range(22)))
        self.assertTrue(all((r["stop"]-1)//11==r["first"]//11 for r in rows))
        for value in (float("nan"),0.01):
            with self.assertRaisesRegex(RuntimeError,"resource guard"):
                health(Pool([value]),cfg)

    def test_supervisor_oom_cap_bounded_link_retry_and_exclusivity(self):
        cfgpath=self.root/"cfg.json"
        cfgpath.touch()
        directory=self.root/"job"
        attempts=[]
        def spawn(path,folder,token,lock):
            with self.assertRaisesRegex(RuntimeError,"already owns"):
                supervise(path,folder)
            attempts.append(token)
            save(folder/"adaptive-failure.json",dict(token=token,kind="oom" if len(attempts)==1 else "link",
                                                     index=2,reason="injected"))
            return 75
        cfg=dict(self.cfg,max_retries=2)
        with patch("lulouchi.core.supervise.settings",return_value=(cfg,"test")):
            with self.assertRaisesRegex(RuntimeError,"No safe automatic retry"):
                supervise(cfgpath,directory,spawn=spawn,sleep=lambda _:None)
        self.assertEqual(len(attempts),3)
        self.assertEqual(json.loads((directory/"retry.json").read_text())["ceiling"],1)
        self.assertEqual(json.loads((directory/"adaptive-status.json").read_text())["phase"],"recovery_exhausted")

    def test_pressure_recycle_commits_and_only_shrinks_for_repeated_pressure(self):
        directory = self.root / "pressure"
        cfg = dict(self.cfg, mps_pressure_recovery=True, recycle_free=.27)
        ref = self.train("reference", cfg)
        launches = []

        def spawn(path, folder, token, lock):
            memory = ([.8, .24, .24], [.24, .24], [.8])[len(launches)]

            def open_test_pool(_):
                pool = Pool(memory)
                launches.append(pool)
                return pool

            try:
                train_attempt(cfg, "run-v1", folder, open_model=open_test_pool, task=self.task)
            except Recoverable as exc:
                self.assertEqual((exc.kind, exc.index), ("pressure", 2))
                self.assertEqual((self.read(folder)["step"], self.read(folder)["cursor"]), (1, 4))
                save(folder / "adaptive-failure.json", dict(token=token, kind=exc.kind,
                     index=exc.index, reason=str(exc)))
                return 75
            return 0

        with patch("lulouchi.core.supervise.settings", return_value=(cfg, "run-v1")):
            supervise(self.root / "cfg.json", directory, spawn=spawn, sleep=lambda _: None)
        self.assertEqual([p.cache_releases for p in launches], [1, 1, 0])
        events = [json.loads(row) for row in (directory / "adaptive-events.jsonl").read_text().splitlines()]
        self.assertEqual([r["next_batch"] for r in events if r["action"] == "retry"], [4, 2])
        self.assertTrue(view(directory)["adaptive"]["mps_pressure_recovery"])
        self.assertEqual(view(directory)["adaptive"]["recycle_free"], .27)
        first, after, *_ = self.steps(directory)
        self.assertEqual((first["physical_batch"], after["physical_batch"]), (4, 2))
        self.assertEqual([(r["first"], r["stop"]) for r in self.steps(directory)],
                         [(r["first"], r["stop"]) for r in self.steps(ref)])
        for name, param in self.read(ref)["model"].items():
            torch.testing.assert_close(self.read(directory)["model"][name], param)

    def test_clear_cache_then_continue_without_restart_or_shrink(self):
        cfg = dict(self.cfg, mps_pressure_recovery=True, recycle_free=.27)
        pool = Pool([.8, .24, .8])
        directory = self.train("cache-release", cfg, factory=lambda _: pool)
        self.assertEqual(pool.cache_releases, 1)
        self.assertEqual({row["physical_batch"] for row in self.steps(directory)}, {4})
        self.assertIn("pressure_cache_cleared", (directory / "adaptive-events.jsonl").read_text())

    def test_recycle_warning_is_opt_in_and_critical_guard_stays_hard(self):
        pool = Pool()
        row = dict(host="worker", physical_free_fraction=.65, pressure=2)
        pool.memory_stats = lambda: [row]
        cfg = dict(self.cfg, mps_pressure_recovery=True, recycle_free=.27)
        with self.assertRaisesRegex(PressureRecycle, "worker"):
            health(pool, cfg)
        for state, free in [(4, .65), (2, .10), (2, float("nan"))]:
            row.update(pressure=state, physical_free_fraction=free)
            with self.assertRaisesRegex(RuntimeError, "resource guard"):
                health(pool, cfg)
        row.update(pressure=2, physical_free_fraction=.65)
        with self.assertRaisesRegex(RuntimeError, "resource guard"):
            health(pool, self.cfg)

    def test_recovery_at_minimum_batch_is_bounded_by_cursor(self):
        def always_warn(path, folder, token, lock):
            save(folder / "adaptive-failure.json",
                 dict(token=token, kind="pressure", index=0, reason="injected warning"))
            return 75

        directory = self.root / "at-minimum"
        cfg = dict(self.cfg, max_retries=1, mps_pressure_recovery=True, recycle_free=.27)
        with patch("lulouchi.core.supervise.settings", return_value=(cfg, "run-v1")):
            with self.assertRaisesRegex(RuntimeError, "No safe automatic retry for pressure"):
                supervise(self.root / "cfg.json", directory, spawn=always_warn, sleep=lambda _: None)
        status = json.loads((directory / "adaptive-status.json").read_text())
        self.assertEqual((status["phase"], status["cursor"], status["attempts"]),
                         ("recovery_exhausted", 0, 1))

    def test_init_opt_in_wires_the_adaptive_config(self):
        from argparse import ArgumentParser
        from lulouchi.cli_train import add_commands

        parser = ArgumentParser()
        add_commands(parser)
        for name, flags in (("plain", []), ("protected", ["--mps-recovery"])):
            dest = self.root / name
            args = parser.parse_args(["init", str(dest), *flags])
            args.handler(args)
        self.assertFalse((self.root / "plain/adaptive.json").exists())
        path = self.root / "protected/adaptive.json"
        cfg, identity = settings(path)
        self.assertTrue(cfg["mps_pressure_recovery"])
        self.assertTrue(cfg["stop_free"] < cfg["recycle_free"] < cfg["shrink_free"])
        self.assertEqual(cfg["global_batch"], 8)
        self.assertEqual(identity, settings(path)[1])

    def test_invalid_configs(self):
        for delta in (dict(batch_sizes=[1,1]),dict(global_batch=2),dict(initial_batch=True),
                      dict(stop_free=.50),dict(clip_grad_norm=-1),dict(max_retries=-1)):
            with self.assertRaises(ValueError):
                validate(dict(self.cfg,**delta))

    def test_pending_pause_commits_whole_update_and_preserves_sample_order(self):
        directory = self.root / "pause"
        directory.mkdir()
        remaining = []

        def pause_mid_update(pool, epoch, first, count):
            remaining.append(first)
            save(directory / "adaptive-pause.json", {"session": "running"})
            return mean_loss(pool, epoch, first, count)

        cfg = dict(self.cfg, initial_batch=2)
        train_attempt(cfg, "run-v1", directory, open_model=lambda _: Pool(),
                      task=dict(self.task, mean_loss=pause_mid_update), session="running")
        self.assertEqual(remaining, [0, 2])
        self.assertEqual(self.read(directory)["cursor"], 4)
        self.assertEqual(len(self.steps(directory)), 1)
        train_attempt(cfg, "run-v1", directory, open_model=lambda _: Pool(),
                      task=self.task, session="new")
        ref = self.read(self.train("uninterrupted", cfg))
        for key, value in ref["model"].items():
            torch.testing.assert_close(value, self.read(directory)["model"][key], rtol=0, atol=0)

    def test_read_only_monitor_shows_durable_steps_and_detects_dead_writer(self):
        directory = self.train()
        save(directory / "adaptive-identity.json", dict(identity="run-v1", settings=self.cfg))
        before = {p.name:p.stat().st_mtime_ns for p in directory.iterdir()}
        snapshot = view(directory)
        self.assertFalse(snapshot["adaptive"]["writer_active"])
        self.assertEqual((snapshot["adaptive"]["cursor"], snapshot["adaptive"]["total_samples"]), (22, 22))
        self.assertEqual(snapshot["steps"][-1]["batch_images"], 3)
        self.assertEqual(before, {p.name:p.stat().st_mtime_ns for p in directory.iterdir()})
        save(directory / "adaptive-status.json", dict(phase="recovering"))
        (directory / "checkpoints.json").write_text("[1,2]")
        snapshot = view(directory)
        self.assertEqual((snapshot["state"]["phase"], snapshot["adaptive"]["step"]), ("interrupted", 6))

    def test_pause_and_sigterm_during_retry_backoff(self):
        def fail(path, folder, token, lock):
            save(folder / "adaptive-failure.json", dict(token=token, kind="link", index=2, reason="test"))
            return 75

        with patch("lulouchi.core.supervise.settings", return_value=(self.cfg, "test")):
            for method in ("pause", "signal"):
                directory = self.root / method
                with self.subTest(method=method):
                    if method == "pause":
                        supervise(self.root / "config", directory, spawn=fail,
                                  sleep=lambda _: request_pause(directory))
                        phase = "paused"
                    else:
                        with self.assertRaisesRegex(RuntimeError, "interrupted"):
                            supervise(self.root / "config", directory, spawn=fail,
                                      sleep=lambda _: os.kill(os.getpid(), signal.SIGTERM))
                        phase = "interrupted"
                    status = json.loads((directory / "adaptive-status.json").read_text())
                    self.assertEqual((status["phase"], status["cursor"]), (phase, 0))


if __name__=="__main__":
    unittest.main()
