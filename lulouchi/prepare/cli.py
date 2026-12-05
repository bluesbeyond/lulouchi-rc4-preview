"""Preparation CLI; imports no Torch until the managed interpreter starts a job."""

import json
from pathlib import Path
import time

from .project import Project


def prepare(args):
    from .session import dispatch

    project = Project(args.config)
    if args.action in ("sync", "all"):
        print(json.dumps(project.sync(), indent=2), flush=True)
    if args.action in ("env", "all"):
        print(
            json.dumps(project.env(args.wheel, args.requirements, args.wheelhouse), indent=2), flush=True
        )
    if args.action in ("probe", "all"):
        where = args.run_dir or project.state / "runs" / f"probe-{time.time_ns()}"
        print(dispatch(project, "probe", where), flush=True)


def add_commands(parser):
    actions = parser.add_subparsers(dest="action", required=True)
    for cmd, help_text in (
        ("sync", "Stage and verify code and dataset on the configured Thunderbolt links"),
        ("env", "Replicate a reference Python environment into isolated virtualenvs"),
        ("probe", "Measure the current workload, RTT and candidate per-node batch sizes"),
        ("all", "Synchronize files, provision Python and probe the real workload"),
    ):
        p = actions.add_parser(cmd, help=help_text)
        p.add_argument("config")
        if cmd in ("env", "all"):
            p.add_argument("--wheel", type=Path)
            p.add_argument("--requirements", type=Path, help="Portable dependency lock (name==version)")
            p.add_argument(
                "--wheelhouse", help="Existing wheel directory at the same path on every node"
            )
        if cmd in ("probe", "all"):
            p.add_argument("--run-dir", type=Path, help="New directory for this measurement")
        p.set_defaults(handler=prepare)
