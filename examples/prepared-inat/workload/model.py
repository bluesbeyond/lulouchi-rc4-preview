"""A plain Torch workload; each Mac reads its own ImageFolder replica."""

import torch
from torch.nn import functional as F
from torchvision import datasets, models, transforms


def network(classes=10_000):
    return models.resnet50(weights=None, num_classes=classes)


def dataset(root):
    return datasets.ImageFolder(
        root,
        transforms.Compose(
            [
                transforms.RandomResizedCrop(224),
                transforms.RandomHorizontalFlip(),
                transforms.ToTensor(),
                transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
            ]
        ),
    )


def loss(prediction, target):
    return F.cross_entropy(prediction, target)


def optimizer(parameters):
    return torch.optim.SGD(parameters, lr=0.05, momentum=0.9, weight_decay=0.0001)
