import torch
from torch import nn


class BranchModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.scale = nn.Parameter(torch.ones(3))
        self.scale.register_hook(lambda g: g * 0.5)
        self.extra = nn.Parameter(torch.ones(3))
        self.unused = nn.Parameter(torch.ones(3))
        self.frozen = nn.Parameter(torch.ones(3), requires_grad=False)
        self.register_buffer("offset", torch.zeros(3), persistent=False)

    def forward(self, x):
        y = x * self.scale + self.frozen
        mask = x[:, :1] > 0
        if mask.any():
            y = y + torch.where(mask, x * self.extra, 0)
        return y + self.offset if self.training else y - self.offset


def build_model():
    return BranchModel()
