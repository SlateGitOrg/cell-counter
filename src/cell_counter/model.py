"""Small fully convolutional U-Net that regresses a non-negative density map."""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

DEFAULT_SCALE = 100.0
DIVISOR = 4  # two 2x poolings: spatial sizes must be multiples of 4


def _block(cin: int, cout: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(cin, cout, 3, padding=1),
        nn.ReLU(inplace=True),
        nn.Conv2d(cout, cout, 3, padding=1),
        nn.ReLU(inplace=True),
    )


class CountNet(nn.Module):
    """U-Net with 2 down and 2 up steps.

    The network is trained on density maps multiplied by `scale`, which keeps the outputs near 1
    instead of near 0.02. `density` undoes the factor, so `density(x).sum()` is a count and the
    reported count is the very quantity the loss was computed on.
    """

    def __init__(self, widths: tuple[int, int, int] = (10, 20, 40), scale: float = DEFAULT_SCALE):
        super().__init__()
        a, b, c = widths
        self.register_buffer("scale", torch.tensor(float(scale)))
        self.enc0 = _block(1, a)
        self.enc1 = _block(a, b)
        self.mid = _block(b, c)
        self.up1 = nn.ConvTranspose2d(c, b, 2, stride=2)
        self.dec1 = _block(2 * b, b)
        self.up0 = nn.ConvTranspose2d(b, a, 2, stride=2)
        self.dec0 = _block(2 * a, a)
        self.head = nn.Conv2d(a, 1, 1)
        nn.init.constant_(self.head.bias, 1.5)  # softplus(1.5) ~ 1.7: start near the mean target

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Scaled, non-negative density for a (B, 1, H, W) batch; H and W divisible by 4."""
        if x.shape[-1] % DIVISOR or x.shape[-2] % DIVISOR:
            raise ValueError(
                f"height and width must be multiples of {DIVISOR}, got {tuple(x.shape)}"
            )
        e0 = self.enc0(x)
        e1 = self.enc1(F.max_pool2d(e0, 2))
        m = self.mid(F.max_pool2d(e1, 2))
        d1 = self.dec1(torch.cat([self.up1(m), e1], dim=1))
        d0 = self.dec0(torch.cat([self.up0(d1), e0], dim=1))
        return F.softplus(self.head(d0))

    def density(self, x: torch.Tensor) -> torch.Tensor:
        """Density map in count units: its sum over a field is the predicted count."""
        return self.forward(x) / self.scale


def build_model(seed: int = 0) -> CountNet:
    """A freshly initialised network; the same seed always gives the same weights."""
    torch.manual_seed(seed)
    return CountNet()


def parameter_count(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())
