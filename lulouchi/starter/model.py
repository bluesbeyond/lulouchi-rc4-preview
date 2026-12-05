from torch import nn


def build_model():
    return nn.Sequential(nn.Linear(8, 24), nn.Tanh(), nn.Linear(24, 3))
