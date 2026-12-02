"""A dictionary reader from grayscale ink to a distribution over attested written parts."""

from torch import nn


class PartField(nn.Module):
    def __init__(self, n_labels):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(1, 32, 5, 2, 2),
            nn.GroupNorm(4, 32),
            nn.GELU(),
            nn.Conv2d(32, 48, 3, 2, 1),
            nn.GroupNorm(6, 48),
            nn.GELU(),
            nn.Conv2d(48, 64, 3, 1, 1),
            nn.GroupNorm(8, 64),
            nn.GELU(),
            nn.Conv2d(64, 64, 3, 1, 1),
            nn.GroupNorm(8, 64),
            nn.GELU(),
        )
        self.pool = nn.AdaptiveAvgPool2d((4, 12))
        self.readout = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 48, 192),
            nn.LayerNorm(192),
            nn.GELU(),
            nn.Linear(192, n_labels),
        )

    def forward(self, ink):
        return self.readout(self.pool(self.stem(ink)))
