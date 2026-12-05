"""Deterministic toy workload for link and checkpoint drills."""

import torch
from torch import nn


def build_model():
    return nn.Sequential(nn.Linear(8, 32), nn.Tanh(), nn.Linear(32, 1))


def optimizer(parameters):
    return torch.optim.SGD(parameters, lr=0.01, momentum=0.9)


def mean_loss(pool, epoch, first, count):
    positions = torch.arange(first, first + count, dtype=torch.float32).unsqueeze(1)
    features = torch.sin(positions * 0.11 + torch.arange(8) * 0.49 + epoch)
    target = features[:, :1] * 0.3
    return (pool(features).cpu() - target).square().mean()
