"""Replayable workload for the checkpointed training starter."""
import torch
from torch.nn import functional as F

generator = torch.Generator().manual_seed(197)
inputs = torch.randn(17, 8, generator=generator)
targets = torch.randn(17, 3, generator=generator)


def optimizer(parameters):
    return torch.optim.SGD(parameters, lr=0.05)


def mean_loss(pool, epoch, first, count):
    batch = slice(first, first + count)
    return F.mse_loss(pool(inputs[batch]), targets[batch].to(pool.device))
