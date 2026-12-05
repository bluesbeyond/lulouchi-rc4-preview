"""Probe direct TCP latency for an activation-sized buffer between two Macs."""
import argparse
import json
import math
import os
from pathlib import Path
import shlex
import socket
import statistics
import subprocess
import time

from lulouchi.pool_config import read_config
from lulouchi.ssh import ssh_args


def receive(sock, count):
    parts = bytearray(count)
    dest = memoryview(parts)
    while dest:
        n = sock.recv_into(dest)
        if not n:
            raise EOFError("Peer disconnected during the link probe")
        dest = dest[n:]
    return parts


def worker():
    import sys
    source, port, token, size, rounds = sys.argv[1:]
    with socket.create_connection((source, int(port)), timeout=3) as sock:
        sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        sock.sendall(bytes.fromhex(token))
        for _ in range(int(rounds)):
            sock.sendall(receive(sock, int(size)))


def probe(node, size, rounds):
    bind = node["bind_address"]
    auth = os.urandom(16)
    warmup = 32
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as listener:
        listener.bind((bind, 0))
        listener.listen(1)
        listener.settimeout(8)
        port = listener.getsockname()[1]
        import inspect
        program = 'import socket\n' + inspect.getsource(receive) + '\n' + inspect.getsource(worker) + '\nworker()'
        command = [node.get('python', '/usr/bin/python3'), '-c', program, bind, str(port),
                   auth.hex(), str(size), str(warmup+rounds)]
        with subprocess.Popen([*ssh_args(node), shlex.join(command)], stdin=subprocess.DEVNULL) as process:
            sock, peer = listener.accept()
            with sock:
                sock.settimeout(3)
                sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                if receive(sock, len(auth)) != auth:
                    raise ValueError('Link probe handshake failed')
                payload = os.urandom(size)
                samples = []
                for i in range(warmup+rounds):
                    start = time.perf_counter_ns()
                    sock.sendall(payload)
                    echo = receive(sock, size)
                    elapsed = (time.perf_counter_ns()-start)/1e6
                    if echo != payload:
                        raise ValueError('Echo contents differ')
                    if i >= warmup:
                        samples.append(elapsed)
            if process.wait(timeout=6):
                raise RuntimeError('Remote probe exited with an error')
    ordered = sorted(samples)
    return dict(source=bind, peer=peer[0], bytes_each_direction=size, iterations=rounds,
                method='TCP_NODELAY sequential echo, CPU buffers, no GPU sync or reduction',
                mean_ms=statistics.mean(samples), p50_ms=statistics.median(samples),
                p95_ms=ordered[math.ceil(len(ordered)*.95)-1], samples_ms=samples)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('config')
    parser.add_argument('--peer', required=True)
    parser.add_argument('--bytes', type=int, default=32768)
    parser.add_argument('--rounds', type=int, default=512)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if not 1 <= args.bytes <= 2**20 or args.rounds < 1:
        parser.error('Choose 1..1048576 bytes and at least one measured round')
    nodes = read_config(args.config)['cluster']['workers']
    node = next((n for n in nodes if n['host'] == args.peer), None)
    if not node or not node.get('bind_address'):
        parser.error('Choose a configured IPv4 peer with a bind address')
    result = probe(node, args.bytes, args.rounds)
    if args.output:
        args.output.write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps({k: v for k, v in result.items() if k != 'samples_ms'}))


if __name__ == '__main__':
    main()
