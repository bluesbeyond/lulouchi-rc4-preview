"""Prepare the self-contained Studio2 acceptance exercise."""

import argparse
from hashlib import file_digest
import ipaddress
import json
from pathlib import Path, PurePosixPath
import shutil
import sys
import tarfile
from urllib.request import Request, urlopen


ARCHIVE = "https://ml-inat-competition-datasets.s3.amazonaws.com/2021/train_mini.tar.gz"
ASSETS = Path(__file__).resolve().parent
WORKER_NAMES = ("Studio1", "MacBook")


def write(path, value):
    with path.open("x") as output:
        json.dump(value, output, indent=2)
        output.write("\n")


def copy_existing(source, destination):
    count = 0
    for category in sorted(source.iterdir()):
        label = category.name.split("_", 1)[0]
        if not category.is_dir() or not label.isdecimal() or not 0 <= int(label) < 10_000:
            continue
        for image in sorted(category.iterdir()):
            if not image.is_file() or image.suffix.lower() not in (".jpg", ".jpeg"):
                continue
            output = destination / category.name / image.name
            output.parent.mkdir(exist_ok=True)
            shutil.copyfile(image, output)
            count += 1
            if count == 128:
                return count
    return count


def prefix(archive_path, images=None):
    destination = Path("prefix")
    manifest = Path("prefix-sha256.txt")
    if destination.exists() or manifest.exists():
        raise ValueError("Use a workspace without an existing prefix or manifest")
    pending = destination.with_suffix(".partial")
    pending.mkdir()
    count = copy_existing(images, pending) if images else extract_archive(archive_path, pending)
    if count != 128:
        raise ValueError(f"Expected 128 JPEGs, got {count}")
    destination = pending.rename(destination)
    files = sorted(destination.glob("*/*"))
    size = sum(item.stat().st_size for item in files)
    with manifest.open("x") as receipt:
        for path in files:
            with path.open("rb") as source:
                sha = file_digest(source, "sha256").hexdigest()
            print(f"{sha}  {path.as_posix()}", file=receipt)
    print(f"{count} JPEGs | {len(list(destination.iterdir()))} classes | {size:,} bytes")


def extract_archive(archive_path, pending):
    request = Request(ARCHIVE, headers={"Range": "bytes=0-16777215"})
    stream = open(archive_path, "rb") if archive_path else urlopen(request, timeout=60)
    count = 0
    with stream, tarfile.open(fileobj=stream, mode="r|gz") as archive:
        for member in archive:
            path = PurePosixPath(member.name)
            if not member.isfile() or path.suffix.lower() not in (".jpg", ".jpeg"):
                continue
            if path.is_absolute() or len(path.parts) != 3 or path.parts[0] != "train_mini" or ".." in path.parts:
                raise ValueError("Unexpected path in the iNaturalist archive")
            label = path.parent.name.split("_", 1)[0]
            if not label.isdecimal() or not 0 <= int(label) < 10_000:
                raise ValueError("Unexpected class ID in the iNaturalist archive")
            target = pending / path.parent.name / path.name
            target.parent.mkdir(exist_ok=True)
            with archive.extractfile(member) as image, target.open("xb") as output:
                shutil.copyfileobj(image, output)
            count += 1
            if count == 128:
                break
    return count


def configure(args):
    if len(args.worker) > len(WORKER_NAMES):
        raise ValueError("Provide up to two workers, Studio1 and then MacBook")
    workers = []
    for name, (host, bind, python) in zip(WORKER_NAMES, args.worker):
        destination = ipaddress.ip_address(host.rsplit("@", 1)[-1].split("%", 1)[0])
        source = ipaddress.ip_address(bind.split("%", 1)[0])
        if destination.version != source.version or not Path(python).is_absolute():
            raise ValueError("Use matching literal IPs and an absolute worker interpreter")
        worker = dict(name=name, host=host, bind_address=bind, base_python=python, python=python)
        if args.ssh_config:
            worker["ssh_config"] = str(args.ssh_config.resolve(strict=True))
        workers.append(worker)
    if len({worker["host"] for worker in workers}) != len(workers):
        raise ValueError("Use a distinct endpoint for each worker")
    if not args.workspace.is_absolute() or not args.base_python.is_absolute():
        raise ValueError("Use absolute paths for --workspace and --base-python")

    Path("workload").mkdir()
    Path("runs").mkdir(exist_ok=True)
    Path("receipts").mkdir(exist_ok=True)
    shutil.copyfile(ASSETS / "inat_workload.py", "workload/model.py")
    cases = (
        ("single", 0, [8], [4], []),
        ("pair", 1, [5, 3], [3, 2], [[4, 4], [6, 2]]),
        ("three", 2, [4, 3, 1], [2, 2, 1], [[5, 2, 1], [3, 4, 1], [4, 2, 2]]),
        ("elastic-source", 2, [4, 3, 1], [2, 2, 1], []),
    )
    for label, count, shards, micros, candidates in cases:
        if count > len(workers):
            continue
        repeated = label == "elastic-source"
        cfg = dict(
            cluster=dict(workers=workers[:count], timeout_seconds=30),
            prepare=dict(code="workload", dataset="prefix", workspace=str(args.workspace),
                         interface=args.interface, base_python=str(args.base_python), reference_python=sys.executable),
            model=dict(file="model.py", factory="network", kwargs=dict(classes=10000)),
            workload=dict(dataset="repeated_dataset" if repeated else "dataset", loss="loss", optimizer="optimizer",
                          shard_contract="rank_local_sample_mean"),
            training=dict(seed=197, loader_workers=0, shards=shards, microbatches=micros,
                          micro_limits=[4, 3, 2][:count+1], mps_limit_bytes=4294967296,
                          preflight=dict(require_quiet=False)),
            probe=dict(seconds=120, windows=2, sample_offsets=[0, 4 * sum(shards)],
                       min_gain=.02 if candidates else 0, refinements=2 if candidates else 0,
                       candidates=[dict(shards=plan, microbatches=micros) for plan in candidates]),
        )
        write(Path(f"job-{label}.json"), cfg)
        names = ["Studio2", *(node["name"] for node in workers[:count])]
        print(f"job-{label}.json | {' + '.join(names)} | effective batch {sum(shards)}")


def elastic():
    from lulouchi.prepare.project import Project
    from lulouchi.prepare.session import configuration

    qualification = Project("job-elastic-source.json")
    cfg = configuration(qualification)
    full_plan = qualification.record_for("plan")
    if full_plan["identity"] != cfg["identity"] or not full_plan.get("qualification"):
        raise ValueError("Run the full-pool qualification probe before starting elastic training")
    project = Project("job-pair.json")
    plan = project.record_for("plan")
    if plan["identity"] != configuration(project)["identity"]:
        raise ValueError("Prepared pair changed; repeat its dataset probe")
    pool = dict(cluster=dict(workers=cfg["peers"], selection=".lulouchi/elastic-allocation.json"))
    write(Path("pool-elastic.json"), pool)
    cfg["plan"] = {key: plan[key] for key in ("shards", "microbatches")}
    cfg["preflight"] = qualification.cfg["training"].get("preflight", {})
    cfg["elastic"] = dict(pool="pool-elastic.json", initial_workers=["Studio1"], candidate="MacBook",
                          history=str(qualification.state / "plan.json"), microbatch=1,
                          probe_samples=8, window=5, probe_seconds=90, max_steps=96, live_membership=True)
    write(Path("job-elastic.json"), cfg)
    print(f"job-elastic.json | measured baseline {plan['shards']} | candidate MacBook | 96 updates maximum")


def recovery():
    from lulouchi.prepare.project import Project
    from lulouchi.prepare.session import configuration

    prepared = configuration(Project("job-elastic-source.json"))
    shutil.copyfile(ASSETS / "recovery_workload.py", "recovery_model.py")
    for name, peers in (("three", prepared["peers"]), ("pair", prepared["peers"][:1])):
        workers = [{k: node[k] for k in ("name", "host", "bind_address", "python", "ssh_config") if k in node}
                   for node in peers]
        pool = dict(model=dict(file="recovery_model.py", factory="build_model"),
                    cluster=dict(workers=workers, timeout_seconds=10, shard_weights=[1] * (1 + len(workers))))
        write(Path(f"pool-recovery-{name}.json"), pool)
        job = dict(pool=f"pool-recovery-{name}.json", workload="recovery_model.py",
                   seed=197, samples_per_epoch=120, epochs=8, global_batch=12, batch_sizes=[3, 6, 12],
                   initial_batch=6, checkpoint_steps=4, max_retries=3, require_nominal_thermal=True)
        write(Path(f"job-recovery-{name}.json"), job)
    print("Recovery jobs | deterministic fixture | 960 observations / 80 updates | effective batch 12")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    download = commands.add_parser("download")
    source = download.add_mutually_exclusive_group()
    source.add_argument("--archive", type=Path, help="Use an existing verified iNaturalist tar.gz")
    source.add_argument("--images", type=Path, help="Use an existing extracted iNaturalist train_mini directory")
    config = commands.add_parser("configure")
    config.add_argument("--worker", action="append", nargs=3, default=[], metavar=("DESTINATION", "BIND", "PYTHON"))
    config.add_argument("--workspace", type=Path, required=True)
    config.add_argument("--base-python", type=Path, required=True)
    config.add_argument("--interface", default="bridge0")
    config.add_argument("--ssh-config", type=Path)
    commands.add_parser("elastic")
    commands.add_parser("recovery")
    args = parser.parse_args()
    if args.action == "download":
        prefix(args.archive, args.images)
    elif args.action == "configure":
        configure(args)
    elif args.action == "elastic":
        elastic()
    else:
        recovery()


if __name__ == "__main__":
    main()
