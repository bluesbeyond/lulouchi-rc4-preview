import time

import torch
from torch.nn import functional as F

from lulouchi.core.torch import parallelize
from lulouchi.monitoring.training import record_step
from model import build_model


def main():
    torch.manual_seed(197)
    x = torch.randn(17, 8)
    target = torch.randn(17, 3)
    with parallelize(build_model()) as model:
        optimizer = torch.optim.SGD(model.parameters(), lr=0.05)
        print("MPS nodes:", [node["host"] for node in model.nodes])
        for step in range(3):
            start = time.monotonic()
            optimizer.zero_grad(set_to_none=True)
            loss = F.mse_loss(model(x), target.to(model.device))
            loss.backward()
            optimizer.step()
            value = loss.item()
            record_step(images=len(x),loss=value,seconds=time.monotonic()-start,step=step+1)
            print(f"step={step + 1} loss={value:.6f}")


if __name__ == "__main__":
    main()
