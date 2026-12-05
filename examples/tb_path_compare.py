"""Compare A–M via the bridge and directly connected B–M with equal TCP payloads."""
import contextlib
import ipaddress
import json
from pathlib import Path
import secrets
import select
import shlex
import socket
import statistics
import subprocess
import sys
import time

BUFFER = 1024 * 1024
WARMUP = 4 * BUFFER
PAYLOAD = 176_251_959
ORDER = ("A", "B", "B", "A", "A", "B")


def read_token(sock, count):
    value = bytearray()
    while len(value) < count:
        chunk = sock.recv(count - len(value))
        if not chunk:
            raise ConnectionError("Short control frame")
        value.extend(chunk)
    return bytes(value)


def transfer(sock, view, size, sending):
    while size:
        piece = view[:min(size, len(view))]
        if sending:
            sock.sendall(piece)
            size -= len(piece)
        else:
            count = sock.recv_into(piece)
            if not count:
                raise ConnectionError("Peer closed the test stream")
            size -= count


def server(address, allowed, token):
    view = memoryview(bytearray(BUFFER))
    with socket.socket() as listener:
        listener.bind((address, 0))
        listener.listen(2)
        listener.settimeout(25)
        print(json.dumps(dict(port=listener.getsockname()[1])), flush=True)
        completed = 0
        deadline = time.monotonic() + 75
        while completed < len(ORDER) and time.monotonic() < deadline:
            connection, peer = listener.accept()
            with connection as sock:
                sock.settimeout(12)
                if peer[0] not in allowed or not secrets.compare_digest(read_token(sock, len(token)), token):
                    continue
                sock.sendall(b"R")
                for size in (WARMUP, PAYLOAD):
                    transfer(sock, view, size, False)
                    sock.sendall(b"U")
                    if read_token(sock, 1) != b"D":
                        raise ValueError("Invalid frame")
                    transfer(sock, view, size, True)
                completed += 1
        if completed != len(ORDER):
            raise TimeoutError("The six path comparisons did not finish")


def client(source, target, port, token):
    view = memoryview(bytearray(BUFFER))
    with socket.create_connection((target, port), timeout=12, source_address=(source, 0)) as sock:
        sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        sock.sendall(token)
        if read_token(sock, 1) != b"R":
            raise ValueError("Unexpected peer response")
        for size in (WARMUP, PAYLOAD):
            start = time.perf_counter()
            transfer(sock, view, size, True)
            if read_token(sock, 1) != b"U":
                raise ValueError("Missing upload acknowledgement")
            middle = time.perf_counter()
            sock.sendall(b"D")
            transfer(sock, view, size, False)
            end = time.perf_counter()
    return dict(upload_s=middle-start, download_s=end-middle)


def compare_paths(root):
    from examples.resnet50_match import read, save
    from lulouchi.ssh import ssh_args

    cfg = read(root / "config.json")
    nodes = cfg["nodes"]
    a = str(ipaddress.IPv4Address(nodes["M"]["bind_address"]))
    b = str(ipaddress.IPv4Address(nodes["B"]["host"]))
    m = str(ipaddress.IPv4Address(nodes["M"]["host"]))
    token = secrets.token_hex(16)
    script = Path(__file__).read_bytes()

    def command(key, *args):
        node = nodes[key]
        return [*ssh_args(node), shlex.join([node["python"], "-u", "-", *args])]

    at = time.time()
    proc = subprocess.Popen(command("M", "server", m, a, b, token), stdin=subprocess.PIPE,
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    try:
        proc.stdin.write(script)
        proc.stdin.close()
        if not select.select([proc.stdout], [], [], 15)[0]:
            raise TimeoutError("MacBook did not announce the temporary test port")
        line = proc.stdout.readline()
        if not line:
            raise RuntimeError("MacBook test server did not start")
        port = json.loads(line)["port"]
        rows = []
        for origin in ORDER:
            if origin == "A":
                row = client(a, m, port, token.encode())
            else:
                remote = subprocess.run(command("B", "client", b, m, str(port), token),
                                        input=script, capture_output=True, timeout=25, check=True)
                row = json.loads(remote.stdout)
            rows.append(dict(origin=origin, **row))
        if proc.wait(timeout=8):
            raise RuntimeError("MacBook test server did not finish cleanly")
    finally:
        if proc.poll() is None:
            proc.terminate()
            with contextlib.suppress(subprocess.TimeoutExpired):
                proc.wait(timeout=5)
            if proc.poll() is None:
                proc.kill()
                proc.wait()
        proc.stdout.close()
        proc.stderr.close()
    summary = {}
    for origin in ("A", "B"):
        measured = [r for r in rows if r["origin"] == origin]
        summary[origin] = {}
        for direction in ("upload", "download"):
            seconds = statistics.median(r[direction + "_s"] for r in measured)
            summary[origin][direction + "_median_s"] = seconds
            summary[origin][direction + "_Gbit_s"] = 8 * PAYLOAD / seconds / 1e9
    save(root / "network-path.json", dict(at=at, wall_s=time.time()-at, payload_bytes=PAYLOAD,
         warmup_bytes=WARMUP, destination="MacBook", trials=rows, median=summary,
         method="Raw TCP using bound Thunderbolt IPs. A traverses B. B connects directly to the same MacBook."))


if __name__ == "__main__":
    mode, *args = sys.argv[1:]
    if mode == "server":
        server(args[0], set(args[1:3]), args[3].encode())
    elif mode == "client":
        print(json.dumps(client(args[0], args[1], int(args[2]), args[3].encode())))
    elif mode == "run":
        compare_paths(Path(args[0]).resolve())
