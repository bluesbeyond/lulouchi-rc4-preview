"""Paired end-to-end MPS benchmark, fixed global batch, FP32, SGD for training."""
import argparse
import copy
import json
import statistics
import tempfile
import time
from pathlib import Path

import torch
from torch.nn import functional as F

from lulouchi import parallelize
from tests.perf_model import build_model
from tests.verify_studios import CONFIG


def measure(args):
    torch.manual_seed(312)
    x = torch.randn(args.batch, 3, args.image, args.image, device='mps')
    labels = torch.randint(32, (args.batch,), device='mps')
    net = build_model(args.channels, args.blocks)
    single = copy.deepcopy(net).to('mps')
    model_file = Path(__file__).with_name('perf_model.py').resolve()
    cluster = CONFIG.read_text().split('[cluster]', 1)[1]
    with tempfile.TemporaryDirectory() as directory:
        config = Path(directory) / 'perf.toml'
        config.write_text(f'[model]\nfile = {json.dumps(str(model_file))}\nfactory = "build_model"\n'
                          f'kwargs = {{ channels = {args.channels}, blocks = {args.blocks} }}\n[cluster]\n{cluster}')
        with parallelize(net, config) as pooled:
            print('nodes', [n['host'] for n in pooled.nodes], 'parameters', sum(p.numel() for p in net.parameters()), flush=True)
            models = (single, pooled)
            training = args.mode == 'train'
            for model in models:
                model.train(training)
            optimizers = [torch.optim.SGD(m.parameters(), lr=0.01) for m in models]
            timings = [[], []]
            def run(index, steps):
                times = []
                for _ in range(steps):
                    torch.mps.synchronize()
                    start = time.perf_counter()
                    if training:
                        optimizer = optimizers[index]
                        optimizer.zero_grad(set_to_none=True)
                        logits = models[index](x)
                        loss = F.cross_entropy(logits, labels)
                        loss.backward()
                        optimizer.step()
                    else:
                        with torch.inference_mode():
                            models[index](x)
                    torch.mps.synchronize()
                    times.append((time.perf_counter() - start) * 1000)
                return times
            for i in (0, 1):
                run(i, args.warmup)
            for r in range(args.rounds):
                for i in ((0, 1) if r % 2 == 0 else (1, 0)):
                    values = run(i, args.steps)
                    timings[i].extend(values)
                    print(f'round={r+1} nodes={i+1} median_ms={statistics.median(values):.2f}', flush=True)
            for a, b in zip(single.parameters(), pooled.parameters(), strict=True):
                torch.testing.assert_close(a, b, atol=2e-5, rtol=2e-4)
            with torch.inference_mode():
                torch.testing.assert_close(single(x), pooled(x), atol=2e-5, rtol=2e-4)
            result = [statistics.median(t) for t in timings]
            shape = f'image={args.image} channels={args.channels} blocks={args.blocks}'
            print(f'{args.mode} {args.model} batch={args.batch} {shape}; '
                  f'single={result[0]:.2f} ms dual={result[1]:.2f} ms speedup={result[0]/result[1]:.3f}x '
                  f'samples/s={1000*args.batch/result[0]:.1f}/{1000*args.batch/result[1]:.1f}; '
                  f'final weights matched, steps per model={args.warmup+args.rounds*args.steps}', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--mode', choices=('train','infer'), default='train')
    parser.add_argument('--model', choices=('cnn',), default='cnn')
    for name, default in [('batch', 32), ('image', 64), ('channels', 96), ('blocks', 4),
                          ('warmup', 3), ('rounds', 3), ('steps', 5)]:
        parser.add_argument('--' + name, type=int, default=default)
    measure(parser.parse_args())
