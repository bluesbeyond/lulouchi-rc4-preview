"""Measure both endpoints of the two-Studio SSH tensor protocol."""
import argparse
import io
import json
import statistics
import tempfile
import time
import zipfile
from pathlib import Path
from unittest.mock import patch

import torch
from torch import nn
from torch.nn import functional as F

from lulouchi import parallel, peer, wire
from tests.verify_studios import CONFIG
from tests.perf_model import build_model

# Read and write exactly the original torch.save frames. Report the previous
# reply's encode time in the next reply to avoid another network round trip.
REMOTE = '''
import time
_previous_encode = 0

def receive(stream):
    global _decoded, _started
    data = read_frame(stream)
    t = time.perf_counter()
    result = torch.load(io.BytesIO(data), map_location="cpu", weights_only=True)
    _started = time.perf_counter()
    _decoded = _started - t
    return result

def send(stream, message):
    global _previous_encode
    service = time.perf_counter() - _started
    message["_perf"] = (_decoded, service, _previous_encode)
    t = time.perf_counter()
    buffer = io.BytesIO()
    torch.save(message, buffer)
    _previous_encode = time.perf_counter() - t
    write_frame(stream, buffer.getbuffer())
'''


def profiled_bundle(path):
    result = io.BytesIO()
    with zipfile.ZipFile(io.BytesIO(peer.bundle(path))) as source, zipfile.ZipFile(result, 'w') as dest:
        for name in source.namelist():
            data = source.read(name)
            dest.writestr(name, data + REMOTE.encode() if name == 'wire.py' else data)
    return result.getvalue()


def main(cnn=False, default_cipher=False, batch=32, image=64):
    records = []
    def send(stream, message):
        record = {'op': message.get('op', 'setup'), 'start': time.perf_counter()}
        records.append(record)
        buffer = io.BytesIO()
        torch.save(message, buffer)
        record['encode'] = time.perf_counter() - record['start']
        record['up'] = buffer.tell()
        wire.write_frame(stream, buffer.getbuffer())

    def receive(stream):
        data = wire.read_frame(stream)
        start = time.perf_counter()
        result = torch.load(io.BytesIO(data), map_location='cpu', weights_only=True)
        stop = time.perf_counter()
        decode, compute, previous = result.pop('_perf')
        record = records[-1]
        record.update(duration=stop-record['start'], decode=stop-start, remote_decode=decode,
                      service=compute, down=len(data))
        if len(records) > 1:
            records[-2]['remote_encode'] = previous
        return result

    torch.manual_seed(198)
    if cnn:
        x = torch.randn(batch, 3, image, image, device='mps')
        target = torch.randint(32, (batch,), device='mps')
        model, criterion = build_model(), F.cross_entropy
    else:
        x = torch.randn(512, 1024, device='mps')
        target = torch.randn_like(x)
        model = nn.Sequential(nn.Linear(1024, 1024), nn.ReLU(), nn.Linear(1024, 1024))
        criterion = F.mse_loss
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        (root / 'model.py').write_text('from torch import nn\ndef build_model(width=24):\n    return nn.Sequential(nn.Linear(1024,1024), nn.ReLU(), nn.Linear(1024,1024))\n')
        config = root / 'cluster.toml'
        options = CONFIG.read_text()
        if cnn:
            filename = json.dumps(str(Path(__file__).with_name('perf_model.py').resolve()))
            options = options.replace('"model.py"', filename).replace('kwargs = { width = 24 }', '')
        if default_cipher:
            options = options.replace(', ssh_cipher = "aes128-gcm@openssh.com"', '')
        config.write_text(options)
        with patch.object(parallel, 'bundle', profiled_bundle), patch.object(peer, 'send', send), patch.object(peer, 'receive', receive), parallel.parallelize(model, config) as cluster:
            opt = torch.optim.SGD(cluster.parameters(), lr=.01)
            steps = []
            for _ in range(16):
                torch.mps.synchronize()
                start = time.perf_counter()
                opt.zero_grad(set_to_none=True)
                criterion(cluster(x), target).backward()
                opt.step()
                torch.mps.synchronize()
                steps.append(time.perf_counter() - start)
    # Four warmups and a trailing step to flush encode timings.
    rows = records[1 + 4*2:1 + 15*2]
    step = statistics.mean(steps[4:15])
    rpc_sum = 0
    for op in ('forward','backward'):
        group = [r for r in rows if r['op'] == op]
        mean = lambda k: statistics.mean(r[k] for r in group)
        total = mean('duration')
        codec = sum(mean(k) for k in ('encode','decode','remote_encode','remote_decode'))
        service = mean('service')
        rpc_sum += total
        print(f'{op}: RPC {total*1000:.2f} ms; encode/decode {codec*1000:.2f}; remote compute+staging {service*1000:.2f}; stream I/O + scheduling {(total-codec-service)*1000:.2f}; up/down {mean("up")/2**20:.2f}/{mean("down")/2**20:.2f} MiB')
    print(f'step mean {step*1000:.2f} ms, median {statistics.median(steps[4:15])*1000:.2f}, outside RPC {(step-rpc_sum)*1000:.2f} ms')

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--cnn', action='store_true')
    parser.add_argument('--batch', type=int, default=32, help='CNN global batch')
    parser.add_argument('--image', type=int, default=64, help='CNN input width and height')
    parser.add_argument('--default-cipher', action='store_true')
    args = parser.parse_args()
    main(args.cnn, args.default_cipher, args.batch, args.image)
