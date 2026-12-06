"""Training entry points. The user's Python program owns the training loop."""

import argparse
import hashlib
import json
import os
import shutil
import sys
from pathlib import Path


def init(args):
    source = Path(__file__).with_name("starter")
    files = ["model.py", "pool.toml", "train.py"]
    if args.lightning:
        files.append("lit_train.py")
    if getattr(args, "mps_recovery", False):
        files.append("adaptive_workload.py")
    directory = args.directory.expanduser()
    directory.mkdir(parents=True, exist_ok=False)
    for name in files:
        shutil.copyfile(source / name, directory / name)
    if getattr(args, "mps_recovery", False):
        adaptive = dict(pool="pool.toml", workload="adaptive_workload.py", samples_per_epoch=17,
                        epochs=1, seed=197, global_batch=8, batch_sizes=[2, 4, 8],
                        initial_batch=8, mps_pressure_recovery=True)
        (directory / "adaptive.json").write_text(json.dumps(adaptive, indent=2) + "\n")
    print(directory.resolve())


def status(args):
    from .training_environment import require_torch
    torch = require_torch()
    from .training import open_pool, parallelize
    from .pool_config import read_config

    cfg = read_config(args.config)
    pool = open_pool(args.config) if "model" in cfg else parallelize(torch.nn.Identity(), args.config)
    with pool as model:
        print(json.dumps({"nodes": model.nodes}, indent=2))


def run(args):
    config = Path(args.config).expanduser().resolve(strict=True)
    env = dict(os.environ, LULOUCHI_TRAIN_CONFIG=str(config))
    entry = ["-m", args.entry] if args.module else [args.entry]
    from .pool_config import read_document

    binary = sys.executable
    runtime = None
    contents = read_document(config)
    if "prepare" in contents:
        from .prepare.project import Project
        from .prepare.session import prepared_config

        project = Project(config)
        from .job_files import save

        runtime, options = prepared_config(project)
        revision = hashlib.sha256(json.dumps(options, sort_keys=True).encode()).hexdigest()
        frozen = project.state / "runtime" / (revision + ".json")
        if not frozen.exists():
            save(frozen, options)
        env["LULOUCHI_TRAIN_CONFIG"] = str(frozen)
        binary = runtime["runtime"]
        env.update(
            PYTHONDONTWRITEBYTECODE="1",
            LULOUCHI_DATASET=runtime["data"],
            PYTHONPATH=os.pathsep.join(filter(None, [runtime["code_dir"], env.get("PYTHONPATH")])),
        )
        if not args.module and not Path(entry[0]).is_absolute():
            staged = Path(runtime["code_dir"]) / entry[0]
            if staged.is_file():
                entry = [str(staged)]
    elif "cluster" in contents:
        from .pool_config import read_config, topology
        from .job_files import save

        _, _, discovery = topology(config)
        if discovery is not None or getattr(args, "run_dir", None):
            options = read_config(config)
            model = options.get("model")
            if model and "file" in model:
                model["file"] = str((config.parent / model["file"]).resolve())
            revision = hashlib.sha256(json.dumps(options, sort_keys=True).encode()).hexdigest()
            frozen = config.parent / ".lulouchi" / "runtime" / (revision + ".json")
            if not frozen.exists():
                save(frozen, options)
            env["LULOUCHI_TRAIN_CONFIG"] = str(frozen)
    argv = [binary, *entry, *args.script_args]
    if not getattr(args, "run_dir", None):
        os.execve(binary, argv, env)
        return
    import subprocess
    import time
    from .monitoring.metrics_log import MetricsLog
    from .pool_config import read_config
    from .job_files import save

    folder = args.run_dir.expanduser().resolve()
    folder.mkdir(parents=True, exist_ok=False)
    options = read_config(env["LULOUCHI_TRAIN_CONFIG"])
    workers = options["cluster"]["workers"]
    spec = dict(
        model=options.get("model"),
        names=["local", *(w.get("name", w["host"]) for w in workers)],
        initial_shards=options["cluster"].get("shard_weights") or [1] * (len(workers) + 1),
    )
    spec["mode"] = "script"
    if runtime:
        spec.update(data=runtime["data"], manifest=runtime["manifest"], seed=runtime["seed"])
    save(folder / "session.json", spec)
    store = MetricsLog(folder / "training.sqlite3")
    env["LULOUCHI_RUN_DIR"] = str(folder)
    start = time.monotonic()
    store.append("state", dict(phase="running", action="script"))
    try:
        from .monitoring.run_resources import recording
        with recording(folder, workers, options.get("monitoring")):
            subprocess.run(argv, env=env, check=True)
    except BaseException as exc:
        store.append(
            "state",
            dict(phase="failed", action="script", error=str(exc), process_s=time.monotonic() - start),
        )
        raise
    store.append("state", dict(phase="complete", action="script", process_s=time.monotonic() - start))


def fit(args):
    from .prepare.project import Project
    from .prepare.session import dispatch

    print(dispatch(Project(args.config), "fit", args.run_dir, resume=args.resume), flush=True)


def elastic(args):
    from .core.job import run as run_job
    from .core.plan import vector
    from .job_files import load, save
    from .pool_config import read_config
    from .prepare.qualification import elastic_history

    source = args.config.resolve(strict=True)
    cfg = json.loads(source.read_text())
    options = cfg["elastic"]
    options["pool"] = str((source.parent / options["pool"]).resolve(strict=True))
    workers = read_config(options["pool"])["cluster"]["workers"]
    peers = {n.get("name", n["host"]): n for n in workers}
    initial = options["initial_workers"]
    if len(set(initial)) != len(initial) or options["candidate"] in initial:
        raise ValueError("Initial workers must be distinct from the candidate")
    missing = [name for name in initial if name not in peers]
    if missing:
        raise ValueError(f"Initial workers are unavailable or excluded: {', '.join(missing)}")
    cfg["peers"] = [dict(peers[name], name=name) for name in initial]
    cfg["names"] = [cfg.setdefault("local_node", "local"), *initial]
    for key in ("shards", "microbatches"):
        vector(cfg["plan"][key], len(cfg["names"]), key)
    history = options.get("history")
    if not isinstance(history, str) or not history:
        raise ValueError("Set elastic.history to the plan generated by prepare probe on the full pool")
    cfg["qualification"] = elastic_history(cfg, load(source.parent / history))
    folder = args.run_dir.resolve()
    folder.mkdir(parents=True, exist_ok=False)
    save(folder / "session.json", cfg)
    run_job("elastic", folder)


def show_training(args):
    from .train_dashboard import serve

    serve(args.run_dir, args.port, args.resource_port, mode=args.mode)


def show_ui(args):
    from .monitor import serve
    from .training_ui import TrainingUI

    ui = TrainingUI(args.config, args.scripts, args.runs_dir, args.entry)
    serve(ui.config, args.port, training_ui=ui)


def preflight(args):
    from .train_preflight import check

    print(json.dumps(check(args.config, args.required_free_gib, args.output, args.samples,
                           args.interval, json.loads(args.observers.read_text()) if args.observers else None,
                           verify_idle=args.verify_idle, observe_app=args.observe_app), indent=2))


def adaptive(args):
    from .core.supervise import request_pause, supervise

    if args.status:
        from .monitoring.adaptive import view
        snapshot = view(args.run_dir)
        print(json.dumps({"phase": snapshot["state"]["phase"], **snapshot["adaptive"]}, indent=2))
    elif args.pause:
        print(request_pause(args.run_dir))
    else:
        from .training_environment import require_torch
        require_torch()
        supervise(args.config, args.run_dir)


def add_commands(parser):
    actions = parser.add_subparsers(dest="action", required=True)
    from .training_environment import doctor
    actions.add_parser("doctor", help="Check the active Python, PyTorch and local MPS allocation").set_defaults(handler=doctor)
    adapt = actions.add_parser("adaptive", help="Train or resume with a bounded physical batch and automatic recovery")
    adapt.add_argument("config", type=Path)
    adapt.add_argument("--run-dir", type=Path, required=True)
    control = adapt.add_mutually_exclusive_group()
    control.add_argument("--pause", action="store_true", help="Commit the current update and pause this run")
    control.add_argument("--status", action="store_true", help="Read the durable cursor, batch and recovery decisions")
    adapt.set_defaults(handler=adaptive)
    live = actions.add_parser("elastic", help="Train with one prepared returning worker and measured admission")
    live.add_argument("config", type=Path, help="JSON training session with an elastic pool and candidate")
    live.add_argument("--run-dir", type=Path, required=True)
    live.set_defaults(handler=elastic)
    job = actions.add_parser(
        "fit", help="Run one epoch using prepared node-local data and the selected plan"
    )
    job.add_argument("config")
    job.add_argument("--run-dir", type=Path, required=True)
    job.add_argument("--resume", action="store_true", help="Resume this run from its verified durable checkpoint")
    job.set_defaults(handler=fit)
    probe = actions.add_parser(
        "preflight", help="Check each Mac's idle workloads, memory pressure and MPS readiness"
    )
    probe.add_argument("config")
    probe.add_argument("--required-free-gib", type=float, nargs="+")
    probe.add_argument("--output", type=Path)
    probe.add_argument("--verify-idle", action="store_true",
                       help="Verify idle CPU, GPU, thermal state, memory stability and MPS release on each Mac")
    probe.add_argument("--observe-app", metavar="NAME",
                       help="Record CPU and RSS for a macOS app and its children during --verify-idle")
    probe.add_argument("--observers", type=Path, help="JSON records of reviewed, exact monitoring commands")
    probe.add_argument("--samples", type=int, default=3)
    probe.add_argument("--interval", type=float, default=4, metavar="SECONDS")
    probe.set_defaults(handler=preflight)
    starter = actions.add_parser("init", help="Create a new standalone training project")
    starter.add_argument("directory", type=Path)
    starter.add_argument(
        "--lightning", action="store_true", help="Include the optional LightningModule example"
    )
    starter.add_argument("--mps-recovery", action="store_true",
                         help="Include a checkpointed adaptive training example with MPS pressure recovery")
    starter.set_defaults(handler=init)
    check = actions.add_parser("status", help="Run the configured model's MPS worker health check")
    check.add_argument("config")
    check.set_defaults(handler=status)
    launch = actions.add_parser("run", help="Run a PyTorch training program with a pool configuration")
    launch.add_argument(
        "--run-dir", type=Path, help="Persist configuration and record_step metrics in a new directory"
    )
    launch.add_argument("config")
    launch.add_argument(
        "-m", "--module", action="store_true", help="Run a Python module instead of a file"
    )
    launch.add_argument("entry", help="Script path or module name")
    launch.add_argument(
        "script_args", nargs=argparse.REMAINDER, help="Arguments passed to the user's program"
    )
    launch.set_defaults(handler=run)

    ui = actions.add_parser("ui", help="Launch registered training scripts and inspect runs in a local browser")
    ui.add_argument("config", help="Pool or prepared job configuration")
    ui.add_argument("scripts", nargs="*", help="Python training scripts to offer in the browser")
    ui.add_argument("--entry", action="append", default=[], metavar="'SCRIPT [ARGS...]'",
                    help="Register a script with fixed arguments; repeat for more choices")
    ui.add_argument("--runs-dir", type=Path, default=Path("runs"), help="Directory containing independent jobs")
    ui.add_argument("--port", type=int, default=8798)
    ui.set_defaults(handler=show_ui)

    watch = actions.add_parser("monitor", help="Serve a training run with shared resource telemetry")
    watch.add_argument("--run-dir", type=Path, required=True)
    watch.add_argument("--port", type=int, default=8794)
    watch.add_argument("--resource-port", type=int, default=8791)
    watch.add_argument("--mode", choices=("auto", "live", "replay"), default="auto",
                       help="Follow new samples or inspect the recording at a selected time")
    watch.set_defaults(handler=show_training)
