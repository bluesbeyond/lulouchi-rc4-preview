import os
from pathlib import Path

import torch
from torch.nn import functional as F

from examples.model import build_model
from lulouchi.training import parallelize


def main():
    torch.manual_seed(42)
    x = torch.randn(17, 8)
    target = torch.randn(17, 3)
    with parallelize(build_model()) as model:
        print("Workers", model.nodes)
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.01)
        for step in range(4):
            optimizer.zero_grad(set_to_none=True)
            prediction = model(x)
            loss = F.mse_loss(prediction, target.to(model.device))
            loss.backward()
            optimizer.step()
            print(f"step={step + 1} loss={loss.item():.6f}")
        model.eval()
        with torch.inference_mode():
            print("Predictions", model(x[:3]).cpu())


if __name__ == "__main__":
    # Keep the standalone example runnable as python -m examples.train.
    os.environ.setdefault("LULOUCHI_TRAIN_CONFIG", str(Path(__file__).with_name("studios.toml")))
    main()
