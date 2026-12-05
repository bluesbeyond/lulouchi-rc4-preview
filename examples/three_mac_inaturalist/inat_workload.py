"""ResNet-50 on the public iNaturalist ImageFolder prefix."""

import torch
from torch.nn import functional as F
from torchvision import datasets, models, transforms


def network(classes=10_000):
    return models.resnet50(weights=None, num_classes=classes)


class OfficialLabels(datasets.ImageFolder):
    def __getitem__(self, index):
        image, category = super().__getitem__(index)
        return image, int(self.classes[category].split("_", 1)[0])


def dataset(root):
    transform = transforms.Compose([
        transforms.RandomResizedCrop(224),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    return OfficialLabels(root, transform=transform)


def repeated_dataset(root):
    # Keep the live admission window open without claiming additional unique images.
    return torch.utils.data.ConcatDataset([dataset(root)] * 8)


def loss(prediction, target):
    return F.cross_entropy(prediction, target)


def optimizer(parameters):
    return torch.optim.SGD(parameters, lr=0.05, momentum=0.9, weight_decay=0.0001)
