"""Author a shared pool manually or inspect the exact participating machines."""

import json
from pathlib import Path

from ..pool_config import allocation, read_config, set_enabled


def write(args):
    hosts = set()
    names = set()
    lines = [
        "[cluster]",
        "selection = " + json.dumps(".lulouchi/" + args.path.stem + "-allocation.json"),
    ]
    if not args.worker:
        lines.append("workers = []")
    for name, host, bind, python in args.worker:
        if name in names or host in hosts or not Path(python).is_absolute():
            raise ValueError("Use distinct names and hosts and an absolute Python path")
        hosts.add(host)
        names.add(name)
        lines.extend(["", "[[cluster.workers]]"])
        for key, value in dict(name=name, host=host, bind_address=bind, python=python).items():
            lines.append(f"{key} = {json.dumps(value, ensure_ascii=False)}")
    with args.path.open("x") as stream:
        stream.write("\n".join(lines) + "\n")
    print(args.path)


def add_commands(parser):
    actions = parser.add_subparsers(required=True)
    create = actions.add_parser(
        "write", help="Write a new editable TOML pool; repeat --worker to add Macs"
    )
    create.add_argument("path", type=Path)
    create.add_argument(
        "--worker", nargs=4, action="append", default=[], metavar=("NAME", "HOST", "BIND", "PYTHON")
    )
    create.set_defaults(handler=write)
    resources = actions.add_parser("resources", help="List known Macs, discovery health and next-job selection")
    resources.add_argument("config")
    resources.add_argument("--refresh", action="store_true", help="Run a new discovery pass now")
    resources.set_defaults(handler=lambda a: print(json.dumps(
        allocation(a.config, refresh=True, force=a.refresh), ensure_ascii=False, indent=2)))
    toggle = actions.add_parser("set", help="Enable or disable a configured worker for future jobs")
    toggle.add_argument("config")
    toggle.add_argument("worker")
    toggle.add_argument("state", choices=("auto", "on", "off"))
    toggle.set_defaults(
        handler=lambda a: print(json.dumps(set_enabled(a.config, a.worker, a.state != "off")))
    )
    show = actions.add_parser(
        "list", help="Show the coordinator and selected workers in execution order"
    )
    show.add_argument("config")
    show.set_defaults(
        handler=lambda a: print(
            json.dumps([{"name": "local"}, *read_config(a.config)["cluster"]["workers"]], indent=2)
        )
    )
