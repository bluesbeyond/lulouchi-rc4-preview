"""Rank-local input and loss adapters for complete native training replicas."""
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from torchvision.datasets import FashionMNIST

from lulouchi.misc.mask_count import exact_count

from .workloads import NeuralNetwork, RegisteredCOCO, inputs, native_model


class RawFashion(torch.utils.data.Dataset):
    def __init__(self, path):
        source = FashionMNIST(path, train=True)
        self.data, self.targets = source.data, source.targets

    def __len__(self):
        return len(self.targets)

    def __getitem__(self, index):
        return self.data[index], self.targets[index]


def fashion_data(path):
    return RawFashion(path)


def fashion_step(model, batch):
    image, target = batch
    # Same conversion as ToTensor on an 8-bit single-channel image.
    return F.cross_entropy(model(image.unsqueeze(1).float().div_(255)), target)


class CountedCOCO(RegisteredCOCO):
    def __init__(self, path):
        super().__init__(path, "train")
        reference = Path(path) / "train-valid-pixels.npy"
        self.counts = np.load(reference, mmap_mode="r", allow_pickle=False) if reference.exists() else None
        if self.counts is not None and (self.counts.shape != (len(self),) or self.counts.dtype.kind not in "iu"):
            raise ValueError("Invalid COCO per-image denominator index")

    def expected_loss_units(self, index, item):
        return coco_valid_pixels(item) if self.counts is None else int(self.counts[index])


def coco_data(path):
    return CountedCOCO(path)


def coco_model(weights):
    return native_model("coco", weights)


def coco_valid_pixels(packed):
    return exact_count(packed[..., 3], 255)


def coco_loss_sum(model, batch):
    image, mask = inputs("coco", batch, batch.device)
    logits = model(image)["out"]
    return F.cross_entropy(logits, mask, ignore_index=255, reduction="sum")


def coco_sum_and_count(model, batch):
    # Compatibility for previously configured workloads.
    units = exact_count(batch[..., 3].cpu(), 255)
    return coco_loss_sum(model, batch), units


def fashion_optimizer(params):
    return torch.optim.SGD(params, lr=.001)


def coco_optimizer(params):
    return torch.optim.SGD(params, lr=.001, momentum=.9, weight_decay=.0001)
