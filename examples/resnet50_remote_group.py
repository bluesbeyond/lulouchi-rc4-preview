"""Run fixed groups with a remote coordinator and mirror its native measurements."""
import fcntl
import hashlib
from lulouchi.core.checkpoint import fingerprint
import io
import json
from pathlib import Path
import shlex
import socket
import subprocess
import sys
import tarfile
import time
import uuid

from examples.resnet50_match import launch, may_start, queue_settings, read, save
from lulouchi.ssh import ssh_args


def stage(root, case):
    cfg = read(root / "config.json")
    node = cfg["nodes"][case[0]]
    host = read(root / "inventory" / f"{case[0]}.json")["host"]
    # Only framework code and the small control configuration are staged.
    project = Path(__file__).resolve().parents[1]
    from lulouchi.source_archive import experiment_sources
    data = experiment_sources(project)
    code = ".cache/lulouchi/coordinator-code/" + hashlib.sha256(data).hexdigest()
    subprocess.run([*ssh_args(node), f"mkdir -p {code} && tar -xf - -C {code}"],
                   input=data, check=True, timeout=40)
    check = shlex.join([node["python"], "-m", "examples.resnet50_remote_group", "inspect",
                        host, cfg["data"], str(cfg.get("training_images", 100000)), cfg["manifest"]])
    subprocess.run([*ssh_args(node), f"cd {code} && exec {check}"], check=True, timeout=35)
    info = dict(code=code, host=host)
    save(root / f"coordinator-{case}.json", info)
    return info


def inspect(host, data, limit, expected):
    from examples.resnet50_fixed import manifest_name
    import torch
    manifest = Path(data) / ".lulouchi" / manifest_name(int(limit))
    digest = fingerprint(manifest)
    if socket.gethostname() != host or digest != expected or not torch.backends.mps.is_available():
        raise ValueError("Remote identity, MPS or ordered dataset mismatch")
    print(socket.gethostname(), digest, flush=True)


def native(root, case):
    # Recovery may wake this supervisor again after an SSH disconnect or reboot.
    with (root / "native.lock").open("a") as lease:
        try:
            fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return
        folder = root / "formal" / case
        if (root / "finished.json").is_file():
            return
        try:
            if not (folder / "timing.json").is_file():
                if folder.is_dir():
                    with (folder / "worker.lock").open("a") as worker:
                        fcntl.flock(worker, fcntl.LOCK_EX)
                        folder.rename(root / f"interrupted-{time.time_ns()}")
                launch(root, case, "formal")
            timing = read(folder / "timing.json")
            hold = root / "power-hold.json"
            save(root / "finished.json", dict(timing=timing, power_hold=read(hold) if hold.exists() else None))
        except BaseException as exc:
            save(root / "finished.json", dict(error=str(exc)))
            raise


def detach(root, case):
    with (root / "supervisor.log").open("ab") as log:
        subprocess.Popen(["/usr/bin/caffeinate", "-i", sys.executable, "-u", "-m",
                          "examples.resnet50_remote_group", "native", str(root), case],
                         stdin=subprocess.DEVNULL, stdout=log, stderr=log, start_new_session=True)


def worker_command(node, path, action, data=None):
    cmd = shlex.join([node["python"], path + "/access.py", action, path])
    result = subprocess.run([*ssh_args(node), cmd], input=json.dumps(data).encode(), capture_output=True,
                            check=True, timeout=20)
    return json.loads(result.stdout) if result.stdout.strip() else None


def local_worker_source(root, cfg):
    archive = root / "worker-source.tar"
    if hashlib.sha256(archive.read_bytes()).hexdigest() != cfg["worker_source_sha256"]:
        raise ValueError("Worker source differs from the pinned experiment")
    directory = Path.home() / cfg["code_dir"]
    directory.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive) as tar:
        for member in tar:
            rel = Path(member.name)
            if (not member.isfile() or rel.suffix != ".py" or ".." in rel.parts or
                    rel.parent.as_posix() not in ("examples", "lulouchi", "lulouchi/core", "lulouchi/prepare", "lulouchi/monitoring")):
                raise ValueError("Invalid worker source member")
            destination = directory / rel
            data = tar.extractfile(member).read()
            if destination.exists():
                if destination.read_bytes() != data:
                    raise ValueError("Existing cached worker source differs from the pinned archive")
            else:
                destination.parent.mkdir(exist_ok=True, parents=True)
                destination.write_bytes(data)


def direct_worker(cfg, path):
    b, m = cfg["nodes"]["B"], cfg["nodes"]["M"]
    if cfg.get("clean_between_jobs"):
        from lulouchi.fixed_preflight import install_worker_probe
        install_worker_probe(m)
    helper = Path(__file__).with_name("resnet50_worker_access.py").read_bytes()
    for node in (b, m):
        subprocess.run([*ssh_args(node), f"umask 077 && mkdir -p {path} && cat > {path}/access.py"],
                       input=helper, check=True, timeout=20)
    pub = worker_command(b, path, "client")
    endpoint = worker_command(m, path, "server", dict(bind=m["host"], source=b["host"], client_key=pub,
                                                     python=m["python"], code=cfg["code_dir"]))
    conf = worker_command(b, path, "configure", endpoint)
    peer = dict(m, ssh_config=conf, bind_address=b["host"])
    cmd = shlex.join([*ssh_args(peer), "hostname"])
    host = subprocess.check_output([*ssh_args(b), cmd], text=True, timeout=15).strip()
    return peer, host


def run_remote_group(root, case):
    _, before_mac = queue_settings(root)
    if not may_start(root, case, before_mac):
        # Queue edits can arrive after node health was checked but before remote launch.
        time.sleep(15)
        return
    cfg = read(root / "config.json")
    node = cfg["nodes"][case[0]]
    original = cfg
    cfg = dict(cfg, local_node=case[0], nodes=dict(cfg["nodes"]))
    folder = root / "formal" / case
    if (folder / "timing.json").is_file():
        archive = root / "interrupted" / f"{case}-{time.time_ns()}"
        archive.parent.mkdir(exist_ok=True)
        folder.rename(archive)
    folder.mkdir(parents=True, exist_ok=True)
    stage_path = root / f"coordinator-{case[0]}.json"
    staged = read(stage_path) if stage_path.is_file() else stage(root, case[0])
    ssh = ssh_args(node)
    pointer = folder / "remote.json"
    path = read(pointer)["path"] if pointer.exists() else ".cache/lulouchi/coordinator-jobs/" + uuid.uuid4().hex
    if not pointer.exists():
        save(pointer, dict(path=path, host=staged["host"]))
    if "A" in case:
        local_worker_source(root, cfg)
        peer = dict(node, name="A", host=node["bind_address"], bind_address=node["host"], python=sys.executable)
        peer.pop("ssh_config", None)
        cfg["nodes"]["A"] = peer
        cmd = shlex.join([*ssh_args(peer), "hostname"])
        host = subprocess.check_output([*ssh, cmd], text=True, timeout=15).strip()
        if host != read(root / "inventory/A.json")["host"]:
            raise ValueError("B did not connect directly to the expected Studio A")
    if "M" in case:
        cfg["nodes"]["M"], host = direct_worker(original, path)
        if host != read(root / "inventory/M.json")["host"]:
            raise ValueError("B did not connect directly to the expected MacBook")
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w") as tar:
        payload = json.dumps(cfg).encode()
        info = tarfile.TarInfo("config.json")
        info.size = len(payload)
        tar.addfile(info, io.BytesIO(payload))
        for filename in (f"inventory/{case[0]}.json", f"plans/{case}.json"):
            tar.add(root / filename, arcname=filename)
    subprocess.run([*ssh, f"mkdir -p {path} && tar -xf - -C {path}"],
                   input=buf.getvalue(), timeout=40, check=True)
    # Pass the absolute run directory before changing to the staged source.
    start = shlex.join([node["python"], "-m", "examples.resnet50_remote_group", "detach"])
    command = f'job="$PWD/{path}" && cd {staged["code"]} && exec {start} "$job" {case}'
    pull = ["/usr/bin/rsync", "-at", "-e", shlex.join(ssh[:-1])]
    source = f"{ssh[-1]}:{path}"
    next_wake = 0
    while True:
        try:
            if time.monotonic() >= next_wake:
                subprocess.run([*ssh, command], check=True, timeout=20)
                next_wake = time.monotonic() + 300
            subprocess.run([*pull, "--exclude=*.pt", "--exclude=*.tmp", "--exclude=timing.json",
                            f"{source}/formal/{case}/", str(folder) + "/"],
                           check=False, timeout=30, stderr=subprocess.DEVNULL)
            result = subprocess.run([*ssh, f"if test -f {path}/finished.json; then cat {path}/finished.json; fi"],
                                    check=True, timeout=15, capture_output=True)
        except (OSError, subprocess.SubprocessError):
            time.sleep(15)
            continue
        if result.stdout:
            outcome = json.loads(result.stdout)
            if "error" in outcome:
                if "M" in case:
                    worker_command(original["nodes"]["M"], path, "stop")
                if cfg.get("studio_batch_fallback"):
                    from examples.resnet50_local_batch import lower_failed_batch
                    subprocess.run([*pull, "--exclude=*.tmp", f"{source}/formal/{case}/", str(folder)+"/"],
                                   check=True, timeout=150)
                    parts = [outcome["error"]]
                    for log in folder.glob("*.log"):
                        parts.append(log.read_text(errors="replace")[-1600:])
                    if lower_failed_batch(root, "\n".join(parts)):
                        return
                raise RuntimeError(f"{case} native job: {outcome['error']}")
            try:
                transfer_start = time.monotonic()
                subprocess.run([*pull, "--exclude=timing.json", "--exclude=*.tmp",
                                f"{source}/formal/{case}/", str(folder) + "/"],
                               check=True, timeout=150)
                transfer_s = time.monotonic() - transfer_start
            except (OSError, subprocess.SubprocessError):
                time.sleep(15)
                continue
            timing = outcome["timing"]
            if outcome.get("power_hold"):
                save(root / "power-hold.json", outcome["power_hold"])
            if timing["exit_code"] == 0 and not (folder / "last.pt").is_file():
                raise RuntimeError("Completed native job has no final checkpoint")
            checkpoint = folder / "last.pt"
            save(folder / "artifact-pull.json", dict(seconds=transfer_s,
                 checkpoint_bytes=checkpoint.stat().st_size if checkpoint.is_file() else 0))
            save(folder / "timing.json", timing)
            if timing.get("thermal_stop") and cfg.get("studio_batch_fallback"):
                from examples.resnet50_local_batch import lower_failed_batch
                lower_failed_batch(root, "Critical thermal pressure interrupted the Studio pair")
            if "M" in case:
                worker_command(original["nodes"]["M"], path, "stop")
            return
        time.sleep(15)


if __name__ == "__main__":
    action, *args = sys.argv[1:]
    if action == "inspect":
        inspect(*args)
    elif action in ("stage", "native", "detach"):
        {"stage": stage, "native": native, "detach": detach}[action](Path(args[0]).resolve(), args[1])
    else:
        raise SystemExit("expected stage, inspect, native or detach")
