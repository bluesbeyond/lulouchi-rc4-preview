"""Own one adaptive run directory, with bounded fresh-process recovery from device or link failures."""
import argparse
from contextlib import contextmanager
import fcntl
from pathlib import Path
import pickle
import signal
import subprocess
import sys
import time
import uuid

from ..job_files import load, save
from .adaptive_config import pause_requested, settings, write_status
from .recovery_log import event


def request_pause(folder):
    folder = Path(folder).resolve()
    with (folder/"adaptive.lock").open("r") as lock:
        try:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:
            session_file=folder/"adaptive-session.json"
            if not session_file.exists():
                raise RuntimeError("Trainer is starting; retry pause after the session is ready")
            session=load(session_file)["session"]
            save(folder/"adaptive-pause.json",dict(session=session,at=time.time()))
            return "Pause requested at the next completed optimizer step"
        return "No active trainer owns this run"


class SupervisorStopped(BaseException):
    pass


@contextmanager
def stop_while_supervising():
    def stop(sig, frame):
        raise SupervisorStopped(signal.Signals(sig).name)
    old = {sig:signal.signal(sig,stop) for sig in (signal.SIGTERM,signal.SIGINT,signal.SIGHUP)}
    try:
        yield
    finally:
        for sig,previous in old.items():
            signal.signal(sig,previous)


def failure_position(folder):
    """Only claim a recoverable cursor when its retained bytes actually verify."""
    from .checkpoint import Checkpoints
    try:
        identity = load(folder/"adaptive-identity.json")["identity"]
        store = Checkpoints(folder,identity)
        state, skipped = store.read()
        if skipped:
            event(folder,"fallback_generation",skipped_steps=skipped,step=state["step"],cursor=state["cursor"])
        return store.valid or dict(step=0,cursor=0,sha256="initial")
    except (OSError, ValueError, KeyError, IndexError, TypeError, RuntimeError, EOFError, pickle.UnpicklingError):
        return dict(step=None,cursor=None,sha256=None)


def run_child(path, folder, token, lock):
    args = [sys.executable, "-m", "lulouchi.core.supervise", str(path), str(folder), token]
    child = subprocess.Popen(args, pass_fds=(lock.fileno(),))
    old = {}
    def forward(sig, frame):
        if child.poll() is None:
            child.send_signal(sig)
    try:
        for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
            old[sig] = signal.signal(sig, forward)
        return child.wait()
    finally:
        for sig, previous in old.items():
            signal.signal(sig, previous)
        if child.poll() is None:
            child.terminate()
            child.wait()


def supervise(path, folder, *, spawn=run_child, sleep=time.sleep):
    path, folder = Path(path).resolve(), Path(folder).resolve()
    cfg, identity = settings(path)
    folder.mkdir(parents=True, exist_ok=True)
    with (folder/"adaptive.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError("An adaptive trainer already owns this run directory") from exc
        tag = folder/"adaptive-identity.json"
        if tag.exists() and load(tag)["identity"] != identity:
            raise ValueError("Run identity mismatch; resume with the original inputs and configuration")
        if not tag.exists() and any(p.name != "adaptive.lock" for p in folder.iterdir()):
            raise ValueError("Use an empty run directory or an existing adaptive run")
        if not tag.exists():
            keys = ("epochs", "samples_per_epoch", "global_batch", "batch_sizes", "seed",
                    "mps_pressure_recovery", "recycle_free")
            save(tag,dict(identity=identity, config=str(path), settings={k:cfg[k] for k in keys if k in cfg}))
        session = uuid.uuid4().hex
        save(folder/"adaptive-session.json",dict(session=session))
        from ..monitoring.run_resources import recording
        try:
            with stop_while_supervising(), recording(folder, cfg.get("resource_workers", []), cfg.get("monitoring")):
                _attempts(path,folder,lock,cfg,session,spawn,sleep)
        except SupervisorStopped as exc:
            rec = failure_position(folder)
            write_status(folder,phase="interrupted",step=rec["step"],cursor=rec["cursor"],reason=str(exc))
            raise RuntimeError("Adaptive supervisor interrupted") from None


def _attempts(path,folder,lock,cfg,session,spawn,sleep):
    attempts = 0
    last_cursor = None
    while True:
        if pause_requested(folder,session):
            rec = failure_position(folder)
            write_status(folder,phase="paused",step=rec["step"],cursor=rec["cursor"])
            event(folder,"paused",step=rec["step"],cursor=rec["cursor"])
            return
        token = uuid.uuid4().hex
        code = spawn(path,folder,token,lock)
        if code == 0:
            return
        rec = failure_position(folder)
        failure_path = folder/"adaptive-failure.json"
        failure = load(failure_path) if failure_path.is_file() else {}
        kind = failure.get("kind")
        allowed = kind in ("oom", "link") or (kind == "pressure" and cfg.get("mps_pressure_recovery"))
        if rec["sha256"] is None or code != 75 or failure.get("token") != token or not allowed:
            phase = "interrupted" if code < 0 or code == 130 else "failed"
            reason = failure.get("reason") if failure.get("token") == token else f"training process exited {code}"
            write_status(folder,phase=phase,step=rec["step"],cursor=rec["cursor"],reason=reason)
            raise RuntimeError(f"{phase} at durable sample {rec['cursor']}: {reason}")
        if rec["cursor"] != last_cursor:
            attempts = 0
            last_cursor = rec["cursor"]
        attempts += 1
        index = failure["index"]
        old = folder/"retry.json"
        policy = load(old) if old.exists() else {}
        if policy.get("generation") != rec["sha256"]:
            policy = dict(generation=rec["sha256"])
        if attempts > cfg["max_retries"] or (kind == "oom" and index == 0):
            write_status(folder,phase="recovery_exhausted",step=rec["step"],cursor=rec["cursor"],
                         reason=failure["reason"],attempts=attempts-1)
            event(folder,"halt",kind=kind,step=rec["step"],cursor=rec["cursor"])
            raise RuntimeError(f"No safe automatic retry for {kind} at durable sample {rec['cursor']}")
        lower_batch = kind == "oom" or (kind == "pressure" and policy.get("pressure_recycles", 0) > 0)
        if kind == "pressure":
            policy["pressure_recycles"] = policy.get("pressure_recycles", 0) + 1
        if lower_batch and index > 0:
            smaller = index-1
            policy["ceiling"] = min(smaller, policy.get("ceiling", smaller))
        save(old,policy)
        backoff = min(30,2**(attempts-1))
        fields = dict(kind=kind, attempt=attempts, step=rec["step"], cursor=rec["cursor"],
                      checkpoint=rec["sha256"], failed_batch=cfg["batch_sizes"][index],
                      max_batch=cfg["batch_sizes"][policy["ceiling"]] if "ceiling" in policy else None,
                      next_batch=cfg["batch_sizes"][min(index, policy.get("ceiling", index))],
                      retry_in_s=backoff,reason=failure["reason"])
        event(folder,"retry",**fields)
        write_status(folder,phase="recovering",**fields)
        print(f"Recovering {kind} at sample {rec['cursor']} (attempt {attempts}/{cfg['max_retries']})",flush=True)
        for _ in range(backoff*4):
            if pause_requested(folder,session):
                break
            sleep(.25)


def child_main():
    from .adaptive import Recoverable, train_attempt
    parser=argparse.ArgumentParser()
    parser.add_argument("config",type=Path)
    parser.add_argument("folder",type=Path)
    parser.add_argument("token")
    args=parser.parse_args()
    try:
        cfg, identity = settings(args.config)
        if load(args.folder/"adaptive-identity.json")["identity"] != identity:
            raise ValueError("Run identity changed before the worker started")
        train_attempt(cfg,identity,args.folder,session=load(args.folder/"adaptive-session.json")["session"])
    except Recoverable as exc:
        save(args.folder/"adaptive-failure.json",dict(token=args.token,kind=exc.kind,
                                                      index=exc.index,reason=str(exc)[-1400:]))
        return 75
    except Exception as exc:
        save(args.folder/"adaptive-failure.json",dict(token=args.token,kind="fatal",reason=str(exc)[-1400:]))
        raise
    return 0


if __name__=="__main__":
    sys.exit(child_main())
