"""A job-scoped OpenSSH endpoint for a worker without cross-node login credentials."""
import getpass
import hashlib
import ipaddress
import json
import os
import re
from pathlib import Path
import shlex
import socket
import subprocess
import sys
import time


def key(path):
    if not path.exists():
        subprocess.run(["/usr/bin/ssh-keygen", "-q", "-t", "ed25519", "-N", "", "-f", str(path)], check=True)
    return path.with_suffix(".pub").read_text().strip()


def dispatch(root):
    cfg = json.loads((root / "worker.json").read_text())
    py, code = cfg["python"], cfg["code"]
    thermal = "from lulouchi.resource_probe import thermal_pressure; print(thermal_pressure())"
    prefix = "cd " + shlex.quote(code) + " && exec "
    worker = ["/usr/bin/caffeinate", "-i", py, "-u", "-m", "lulouchi.fixed_training"]
    battery = ["/usr/sbin/ioreg", "-r", "-c", "AppleSmartBattery", "-a"]
    commands = {prefix + shlex.join(worker): worker, shlex.join(battery): battery,
                prefix + shlex.join([py, "-c", thermal]): [py, "-c", thermal],
                "hostname": ["/bin/hostname"]}
    requested = os.environ.get("SSH_ORIGINAL_COMMAND", "")
    argv = commands.get(requested)
    match = re.fullmatch(r"lulouchi-memory-preflight ([a-f0-9]{64})", requested)
    if match:
        digest = match.group(1)
        probe = Path.home() / ".cache/lulouchi/training-preflight" / digest / "probe.py"
        if hashlib.sha256(probe.read_bytes()).hexdigest() == digest:
            argv = [py, str(probe), "--fixed"]
    if not argv:
        raise SystemExit("Unsupported training worker command")
    os.chdir(Path.home() / code)
    os.execv(argv[0], argv)


def supervise(root):
    with (root / "server.log").open("ab") as log:
        p = subprocess.Popen(["/usr/sbin/sshd", "-D", "-e", "-f", str(root / "sshd.conf")],
                             stdin=subprocess.DEVNULL, stdout=log, stderr=log)
        try:
            deadline = time.monotonic() + 7200
            while p.poll() is None and time.monotonic() < deadline and not (root / "stop").exists():
                time.sleep(2)
        finally:
            if p.poll() is None:
                p.terminate()
                p.wait(timeout=10)


def serve(root, cfg):
    bind = str(ipaddress.IPv4Address(cfg["bind"]))
    source = str(ipaddress.IPv4Address(cfg["source"]))
    pub = cfg["client_key"].split()
    if pub[0] != "ssh-ed25519" or len(pub) < 2:
        raise ValueError("Expected an Ed25519 public key")
    out = root / "server.json"
    if out.is_file() and (root / "sshd.pid").is_file() and not (root / "stop").exists():
        try:
            os.kill(int((root / "sshd.pid").read_text()), 0)
            return json.loads(out.read_text())
        except ProcessLookupError:
            pass
    if (root / "stop").exists():
        raise RuntimeError("This worker session has already closed")
    host_key = key(root / "host")
    (root / "authorized").write_text('restrict,from="' + source + '" ' + " ".join(pub[:2]) + "\n")
    (root / "worker.json").write_text(json.dumps(dict(python=cfg["python"], code=cfg["code"])))
    with socket.socket() as sock:
        sock.bind((bind, 0))
        port = sock.getsockname()[1]
    force = shlex.join([sys.executable, str(Path(__file__).resolve()), "dispatch", str(root)])
    (root / "sshd.conf").write_text("\n".join([
        "ListenAddress " + bind, f"Port {port}", f"HostKey {root}/host",
        f"PidFile {root}/sshd.pid", f"AuthorizedKeysFile {root}/authorized",
        "AllowUsers " + getpass.getuser(), "ForceCommand " + force, "DisableForwarding yes",
        "PermitTTY no", "PermitUserRC no", "UsePAM no", "KbdInteractiveAuthentication no",
        "PasswordAuthentication no", "AuthenticationMethods publickey", "LoginGraceTime 10", ""]))
    with (root / "server.log").open("ab") as log:
        p = subprocess.Popen([sys.executable, str(Path(__file__).resolve()), "supervise", str(root)],
                             stdin=subprocess.DEVNULL, stdout=log, stderr=log, start_new_session=True)
    for _ in range(100):
        if (root / "sshd.pid").is_file():
            result = dict(port=port, host_key=host_key, bind=bind, user=getpass.getuser())
            out.write_text(json.dumps(result))
            return result
        if p.poll() is not None:
            break
        time.sleep(.05)
    raise RuntimeError("Training SSH endpoint failed to bind")


def configure(root, cfg):
    addr = str(ipaddress.IPv4Address(cfg["bind"]))
    port = int(cfg["port"])
    pub = cfg["host_key"].split()
    if pub[0] != "ssh-ed25519" or not 0 < port < 65536:
        raise ValueError("Invalid job endpoint")
    (root / "known").write_text(f"[{addr}]:{port} " + " ".join(pub[:2]) + "\n")
    path = root / "ssh.conf"
    path.write_text(f"Host {addr}\n    Port {port}\n    User {cfg['user']}\n"
                    f"    IdentityFile {root}/client\n    UserKnownHostsFile {root}/known\n"
                    "    IdentitiesOnly yes\n    IdentityAgent none\n    StrictHostKeyChecking yes\n")
    return str(path)


if __name__ == "__main__":
    action, location = sys.argv[1:]
    root = Path(location).resolve()
    os.umask(0o077)
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    if action == "client":
        print(json.dumps(key(root / "client")))
    elif action == "server":
        print(json.dumps(serve(root, json.load(sys.stdin))))
    elif action == "configure":
        print(json.dumps(configure(root, json.load(sys.stdin))))
    elif action == "dispatch":
        dispatch(root)
    elif action == "supervise":
        supervise(root)
    elif action == "stop":
        (root / "stop").touch()
