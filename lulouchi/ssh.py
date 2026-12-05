"""OpenSSH options shared by training and resource sampling."""
from contextlib import contextmanager
import threading


@contextmanager
def worker_deadline(process, host, seconds):
    """Bound writes as well as reads on an owned SSH subprocess."""
    if seconds is None:
        yield
        return
    expired = threading.Event()

    def expire():
        expired.set()
        process.kill()

    timer = threading.Timer(seconds, expire)
    timer.daemon = True
    timer.start()
    try:
        yield
    finally:
        timer.cancel()
        timer.join()
        if expired.is_set():
            raise TimeoutError(f"{host}: worker exceeded {seconds}s timeout")


def ssh_args(node):
    if not node["host"] or node["host"].startswith("-"):
        raise ValueError("Invalid SSH destination")
    ssh = ["ssh", "-T", "-oBatchMode=yes", "-oStrictHostKeyChecking=yes",
           "-oConnectTimeout=5", "-oServerAliveInterval=10", "-oServerAliveCountMax=3"]
    if node.get("ssh_config"):
        ssh[1:1] = ["-F", node["ssh_config"]]
    if "ssh_cipher" in node:
        ssh.extend(["-c", node["ssh_cipher"]])
    if "bind_address" in node:
        ssh.extend(["-b", node["bind_address"]])
    return [*ssh, node["host"]]
