"""Small stdlib probe sent to already paired Macs by the pool coordinator."""
import hashlib
import json
import os
import platform
import plistlib
import socket
import subprocess
import sys


def machine_id():
    data = subprocess.check_output(
        ["/usr/sbin/ioreg", "-a", "-r", "-c", "IOPlatformExpertDevice", "-d", "1"], timeout=3
    )
    value = plistlib.loads(data)[0]["IOPlatformUUID"]
    return hashlib.sha256(value.encode()).hexdigest()[:24]


def inspect(python, cached):
    if platform.system() != "Darwin" or platform.machine() != "arm64":
        raise ValueError("Requires an Apple Silicon Mac")
    ident = machine_id()
    boot = subprocess.check_output(["/usr/sbin/sysctl", "-n", "kern.bootsessionuuid"], text=True).strip()
    runtime = os.path.expanduser(python)
    executable = os.access(runtime, os.X_OK)
    ready = executable and cached.get("ready") and (ident, boot, runtime) == (
        cached.get("id"), cached.get("boot"), cached.get("python")
    )
    if not ready and executable:
        check = "import torch; assert torch.ones(1, device='mps').item() == 1"
        try:
            ready = subprocess.run([runtime, "-c", check], capture_output=True, timeout=8).returncode == 0
        except (OSError, subprocess.TimeoutExpired):
            ready = False
    return dict(id=ident, boot=boot, name=socket.gethostname().removesuffix(".local"),
                python=runtime, ready=bool(ready))


if __name__ == "__main__":
    print(json.dumps(inspect(sys.argv[1], json.loads(sys.argv[2]))))
