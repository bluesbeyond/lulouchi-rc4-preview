import argparse
import sys

from . import __version__, cli_train
from .training_environment import TrainingEnvironmentError


def discover(args):
    from .discovery import discover as find_macs
    find_macs(args.interface)


def monitor(args):
    from .monitor import serve
    serve(args.config, args.port, args.database, probe_run_dir=args.probe_run_dir)


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv[:1] == ["status"]:
        argv = ["train", *argv]
    parser = argparse.ArgumentParser(prog="lulouchi", description="Train with PyTorch on Apple Silicon Macs")
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    commands = parser.add_subparsers(dest="command", required=True)
    from .prepare import cli as prepare_cli
    from .monitoring import inventory
    prepare_cli.add_commands(commands.add_parser("prepare", help="Prepare data, interpreters and measured batch plans"))
    inventory.add_commands(commands.add_parser("pool",help="Configure and inspect resource membership"))
    cli_train.add_commands(commands.add_parser("train", help="Distributed PyTorch training"))
    discovery = commands.add_parser("discover", help="Inspect Thunderbolt neighbors and paired Apple Silicon Macs")
    discovery.add_argument("--interface", default="bridge0")
    discovery.set_defaults(handler=discover)
    dashboard = commands.add_parser("monitor", help="Monitor the shared Mac inventory")
    dashboard.add_argument("config")
    dashboard.add_argument("--port", type=int, default=8791)
    dashboard.add_argument("--database",help="SQLite file for persistent resource history")
    dashboard.add_argument("--probe-run-dir", help="Use this probe run instead of the latest run for this configuration")
    dashboard.set_defaults(handler=monitor)
    args = parser.parse_args(argv)
    try:
        args.handler(args)
    except (OSError, ValueError, TrainingEnvironmentError) as exc:
        parser.exit(1, str(exc) + "\n")


if __name__ == "__main__":
    main()
