"""Run from the project root on Studio1 with the MPS-enabled interpreter."""

import argparse
import copy
import statistics
import tempfile
import time
from pathlib import Path

import torch
from torch.nn import functional as F

from examples.model import build_model
from lulouchi import parallelize


CONFIG = Path(__file__).resolve().parents[1] / "examples" / "studios.toml"


def compare(metrics, name, actual, expected):
    actual, expected = actual.detach().cpu(), expected.detach().cpu()
    error = (actual - expected).abs().max().item()
    metrics[name] = max(metrics.get(name, 0.0), error)
    torch.testing.assert_close(actual, expected, rtol=2e-4, atol=2e-5)


def verify():
    torch.manual_seed(197)
    module = build_model()
    reference = copy.deepcopy(module).to("mps")
    metrics = {}
    with parallelize(module, CONFIG) as model:
        assert len(model.nodes) == 2 and model.nodes[1]["probe"] == 1
        print("Nodes:", model.nodes, flush=True)
        optimizers = [torch.optim.AdamW(m.parameters(), lr=0.002) for m in (reference, model)]
        for step, sizes in enumerate(((17,), (8, 3), (1,), (2,))):
            for optimizer in optimizers:
                optimizer.zero_grad(set_to_none=True)
            for size in sizes:
                a = torch.randn(size, 8, device="mps").requires_grad_()
                b = a.detach().clone().requires_grad_()
                target = torch.randn(size, 3, device="mps")
                expected, actual = reference(a), model(b)
                compare(metrics, "forward", actual, expected)
                # The first step derives its entire gradient from the remote shard.
                start = (size + 1) // 2 if step == 0 else 0
                F.mse_loss(expected[start:], target[start:]).backward()
                F.mse_loss(actual[start:], target[start:]).backward()
                compare(metrics, "input_grad", b.grad, a.grad)
            for p, q in zip(model.parameters(), reference.parameters(), strict=True):
                compare(metrics, "parameter_grad", p.grad, q.grad)
            for optimizer in optimizers:
                optimizer.step()
            for p, q in zip(model.parameters(), reference.parameters(), strict=True):
                compare(metrics, "updated_weight", p, q)

        model.eval()
        with torch.inference_mode():
            for size in (19, 1, 4):
                x = torch.randn(size, 8)
                compare(metrics, "inference", model(x), reference(x.to("mps")))
            # A regular PyTorch state_dict reload must invalidate the worker cache.
            replacement = build_model()
            model.module.load_state_dict(replacement.state_dict())
            reference.load_state_dict(replacement.state_dict())
            compare(metrics, "reload", model(x), reference(x.to("mps")))
        print("Maximum absolute errors:", metrics, flush=True)

        # Disconnect only the worker owned by this test. Next multi-shard call must fail.
        session = model._peers[0].process
        session.terminate()
        session.wait(timeout=5)
        try:
            model(x)
        except RuntimeError as error:
            assert "10.1.1.3" in str(error), error
            print("Worker disconnect reported:", error, flush=True)
        else:
            raise AssertionError("A disconnected worker was silently ignored")


def benchmark():
    # Both configurations run the same FP32 model, data, and global batch.
    torch.manual_seed(198)
    x = torch.randn(512, 1024, device="mps")
    target = torch.randn_like(x)
    code = """from torch import nn
def build_model():
    return nn.Sequential(nn.Linear(1024, 1024), nn.ReLU(), nn.Linear(1024, 1024))
"""
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        (root / "model.py").write_text(code)
        config = root / "studios.toml"
        config.write_text(CONFIG.read_text().replace("kwargs = { width = 24 }", ""))
        net = torch.nn.Sequential(torch.nn.Linear(1024, 1024), torch.nn.ReLU(), torch.nn.Linear(1024, 1024))
        single = copy.deepcopy(net).to("mps")
        with parallelize(net, config) as distributed:
            for name, model in (("single", single), ("dual", distributed)):
                optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
                for mode in ("train", "infer"):
                    model.train(mode == "train")
                    timings = []
                    for step in range(8):
                        torch.mps.synchronize()
                        start = time.perf_counter()
                        if mode == "train":
                            optimizer.zero_grad(set_to_none=True)
                            F.mse_loss(model(x), target).backward()
                            optimizer.step()
                        else:
                            with torch.inference_mode():
                                model(x)
                        torch.mps.synchronize()
                        if step >= 2:
                            timings.append(time.perf_counter() - start)
                    print(f"{name} {mode}: {1000 * statistics.median(timings):.2f} ms/batch", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--benchmark", action="store_true")
    args = parser.parse_args()
    verify()
    if args.benchmark:
        benchmark()
