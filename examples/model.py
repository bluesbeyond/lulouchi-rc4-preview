from torch import nn


def build_model(width=24):
    return nn.Sequential(nn.Linear(8, width), nn.Tanh(), nn.Linear(width, 3))
