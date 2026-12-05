"""Native PyTorch tutorial workloads. Execution placement is chosen outside this file."""
from functools import lru_cache
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torchvision.datasets import FashionMNIST
from torchvision.models.segmentation import lraspp_mobilenet_v3_large
from torchvision.transforms import ToTensor


# Adapted from PyTorch Basics Quickstart, copyright (c) 2017-2022 PyTorch contributors.
# The upstream BSD-3-Clause notice is in LICENSES/PyTorch-Tutorials.txt.
class NeuralNetwork(nn.Module):
    """Architecture from the PyTorch Basics Quickstart."""
    def __init__(self):
        super().__init__()
        self.flatten = nn.Flatten()
        self.linear_relu_stack = nn.Sequential(
            nn.Linear(28*28, 512), nn.ReLU(), nn.Linear(512, 512), nn.ReLU(), nn.Linear(512, 10)
        )

    def forward(self, x):
        x = self.flatten(x)
        logits = self.linear_relu_stack(x)
        return logits


class RegisteredCOCO(torch.utils.data.Dataset):
    """Fixed RGB+semantic mask registration used by the 224px COCO case."""
    def __init__(self, root, split):
        self.root = Path(root) / "data" / split
        registry = json.loads((Path(root) / f"{split}-ids.json").read_text())
        self.size = registry["selected"]
        self.chunk = registry["chunk"]

    def __len__(self):
        return self.size

    @lru_cache(maxsize=24)
    def _block(self, index):
        return np.load(self.root / f"{index:04d}.npy", mmap_mode="r", allow_pickle=False)

    def __getitem__(self, index):
        block, offset = divmod(index, self.chunk)
        return torch.from_numpy(self._block(block)[offset].copy())


def datasets(case, root):
    if case == "fashion":
        return tuple(FashionMNIST(root, train=train, transform=ToTensor()) for train in (True, False))
    return tuple(RegisteredCOCO(root, split) for split in ("train", "val"))


def inputs(case, batch, device):
    if case == "fashion":
        x, y = batch
        return x.to(device), y.to(device)
    packed = batch.to(device)
    rgb = packed[..., :3].permute(0, 3, 1, 2).contiguous().float().div_(255)
    mean = rgb.new_tensor([.485, .456, .406]).view(1, 3, 1, 1)
    std = rgb.new_tensor([.229, .224, .225]).view(1, 3, 1, 1)
    return rgb.sub_(mean).div_(std), packed[..., 3].contiguous().long()


def native_model(case, weights):
    if case == "fashion":
        return NeuralNetwork()
    model = lraspp_mobilenet_v3_large(weights=None, weights_backbone=None, num_classes=21)
    if weights is not None:
        model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
    return model


def objective(case, output, target):
    if case == "fashion":
        return nn.functional.cross_entropy(output, target)
    # TorchVision's segmentation reference criterion for a single 'out' head.
    return nn.functional.cross_entropy(output["out"], target, ignore_index=255)


def optimization(case, model, updates):
    if case == "fashion":
        return torch.optim.SGD(model.parameters(), lr=.001), None
    groups = [{"params": model.backbone.parameters()}, {"params": model.classifier.parameters()}]
    optimizer = torch.optim.SGD(groups, lr=.001, momentum=.9, weight_decay=.0001)
    return optimizer, torch.optim.lr_scheduler.PolynomialLR(optimizer, total_iters=updates, power=.9)
