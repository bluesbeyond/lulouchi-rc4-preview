"""Run the CLI's registered training entries from a local browser."""
import fcntl
import os
from pathlib import Path
import shlex
import subprocess
import sys
import threading
import time
import uuid

from .monitoring.metrics_log import MetricsLog
from .monitoring.training import view
from .pool_config import read_config


class TrainingUI:
    def __init__(self, config, scripts, runs, entries=()):
        self.config = Path(config).resolve(strict=True)
        self.root = Path(runs).resolve()
        self.logs = self.root / ".ui"
        self.tasks = {}
        cfg = read_config(self.config, all_workers=True)
        argvs = [[str(script)] for script in scripts] + [shlex.split(entry) for entry in entries]
        for argv in argvs:
            if not argv:
                raise ValueError("An entry must include a Python script")
            script = Path(argv[0])
            source = script
            if "prepare" in cfg and not script.is_absolute():
                staged = self.config.parent / cfg["prepare"]["code"] / script
                if staged.is_file():
                    source = staged
            if source.suffix != ".py" or not source.is_file() or argv[0].startswith("-"):
                raise ValueError(f"Expected a Python script: {script}")
            self.tasks[str(len(self.tasks))] = (shlex.join(argv), ["train", "run"], argv)
        if "prepare" in cfg:
            self.tasks["probe"] = ("Probe shards and microbatches", ["prepare", "probe"], [])
            self.tasks["fit"] = ("Train one epoch using local data epoch", ["train", "fit"], [])
        self.logs.mkdir(parents=True, exist_ok=True)

    def active(self):
        with (self.logs / "active").open("a+") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                lock.seek(0)
                return lock.read().strip()
        return None

    def start(self, key):
        if not isinstance(key, str) or key not in self.tasks:
            raise ValueError("Select a task registered when the interface started")
        label, command, tail = self.tasks[key]
        job = time.strftime("%Y%m%d-%H%M%S") + "-" + uuid.uuid4().hex[:8]
        folder = self.root / job
        args = ["--run-dir", str(folder)]
        if command == ["train", "run"]:
            args.extend([str(self.config), *tail])
        else:
            args.insert(0, str(self.config))
        # The CLI child keeps this lock after the web server exits. Starting another
        # server on the same run directory therefore cannot double-submit a job.
        with (self.logs / "active").open("a+") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            lock.seek(0)
            lock.truncate()
            lock.write(job)
            lock.flush()
            with (self.logs / (job + ".log")).open("xb") as log:
                log.write((label + "\n").encode())
                log.flush()
                try:
                    child = subprocess.Popen(
                        [sys.executable, "-m", "lulouchi", *command, *args],
                        stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                        start_new_session=True, pass_fds=(lock.fileno(),),
                        env=dict(os.environ, PYTHONUNBUFFERED="1"),
                    )
                except OSError as exc:
                    log.write(str(exc).encode())
                    raise
        threading.Thread(target=child.wait, daemon=True).start()
        return job

    def paths(self, name):
        if name.startswith(".") or Path(name).name != name or not name:
            raise FileNotFoundError
        folder = self.root / name
        log = self.logs / (name + ".log")
        if folder.is_symlink() or log.is_symlink():
            raise FileNotFoundError
        if not (log.is_file() or (folder / "training.sqlite3").is_file()):
            raise FileNotFoundError
        return folder, log

    def jobs(self):
        active = self.active()
        names = {p.stem for p in self.logs.glob("*.log") if not p.is_symlink()}
        names.update(p.name for p in self.root.iterdir()
                     if not p.is_symlink() and not p.name.startswith(".") and (p / "training.sqlite3").is_file())
        rows = []
        for name in sorted(names, reverse=True):
            folder, log = self.paths(name)
            db = folder / "training.sqlite3"
            state = MetricsLog(db, read_only=True).latest("state", 1) if db.is_file() else []
            phase = self.phase(state[-1].get("phase") if state else None, name == active, log.is_file())
            label = name
            if log.is_file():
                with log.open("rb") as stream:
                    label = stream.readline(1024).decode(errors="replace").strip()
            rows.append(dict(id=name, label=label, phase=phase))
        return dict(config=self.config.name, tasks={k: v[0] for k,v in self.tasks.items()},
                    active=active, jobs=rows)

    @staticmethod
    def phase(phase, active, launched):
        if launched and not active and phase not in ("complete", "failed"):
            return "interrupted" if phase else "failed"
        return phase or "starting"

    def detail(self, name):
        folder, log = self.paths(name)
        if (folder / "training.sqlite3").is_file():
            data = view(folder)
        else:
            data = dict(config={}, setup={}, plan={}, state={}, latest={}, trials=[], milestones=[], steps=[])
        state = data["state"]
        state["phase"] = self.phase(state.get("phase"), self.active() == name, log.is_file())
        data.update(resource_url="resources", console=log.is_file(), job_id=name)
        return data

    def console(self, name):
        _, log = self.paths(name)
        with log.open("rb") as stream:
            stream.seek(max(0, os.fstat(stream.fileno()).st_size - 65536))
            return stream.read().decode(errors="replace").encode()
