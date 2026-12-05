"""Models shared verbatim by the single and pooled training benchmarks."""
from torch import nn


class ResidualCNN(nn.Module):
    def __init__(self, channels, blocks):
        super().__init__()
        self.stem = nn.Conv2d(3, channels, 3, padding=1)
        self.blocks = nn.ModuleList(
            nn.Sequential(nn.Conv2d(channels, channels, 3, padding=1), nn.ReLU(),
                          nn.Conv2d(channels, channels, 3, padding=1))
            for _ in range(blocks)
        )
        self.head = nn.Linear(channels, 32)

    def forward(self, x):
        x = self.stem(x).relu()
        for block in self.blocks:
            x = (x + block(x)).relu()
        return self.head(x.mean(dim=(2, 3)))


def build_model(channels=96, blocks=4):
    return ResidualCNN(channels, blocks)
