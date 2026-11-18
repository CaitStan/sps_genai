import math

import torch
from torch import nn
from torch.nn import functional as F


class SinusoidalTimeEmbedding(nn.Module):
    """Interleaved sin/cos, frequency_i = 10000**(-2*i/dim)."""
    def __init__(self, dim=64):
        super().__init__()
        if dim % 2:
            raise ValueError("Embedding dimension must be even")
        frequencies = torch.exp(-math.log(10000) * torch.arange(dim // 2).float() / (dim // 2))
        self.register_buffer("frequencies", frequencies)

    def forward(self, t):
        angles = t.float()[:, None] * self.frequencies[None, :]
        return torch.stack((angles.sin(), angles.cos()), dim=-1).flatten(1)


class TimeBlock(nn.Module):
    def __init__(self, in_channels, out_channels, time_dim=128):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, 3, padding=1)
        self.norm1 = nn.GroupNorm(8, out_channels)
        self.time = nn.Linear(time_dim, out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, padding=1)
        self.norm2 = nn.GroupNorm(8, out_channels)
        self.skip = nn.Conv2d(in_channels, out_channels, 1) if in_channels != out_channels else nn.Identity()

    def forward(self, x, t):
        h = F.silu(self.norm1(self.conv1(x)))
        h = h + self.time(t)[:, :, None, None]
        h = self.norm2(self.conv2(F.silu(h)))
        return F.silu(h + self.skip(x))


class DiffusionUNet(nn.Module):
    """Noise predictor: RGB 32x32 -> 16 -> 8 -> 4, then skip-connected upsampling."""
    def __init__(self, base=32):
        super().__init__()
        self.base = base
        self.time = nn.Sequential(SinusoidalTimeEmbedding(64), nn.Linear(64,128), nn.SiLU(), nn.Linear(128,128))
        self.enc1 = TimeBlock(3,base)
        self.down1 = nn.Conv2d(base,base,4,stride=2,padding=1)
        self.enc2 = TimeBlock(base,base*2)
        self.down2 = nn.Conv2d(base*2,base*2,4,stride=2,padding=1)
        self.enc3 = TimeBlock(base*2,base*3)
        self.down3 = nn.Conv2d(base*3,base*3,4,stride=2,padding=1)
        self.mid = TimeBlock(base*3,base*4)
        self.dec3 = TimeBlock(base*7,base*3)
        self.dec2 = TimeBlock(base*5,base*2)
        self.dec1 = TimeBlock(base*3,base)
        self.output = nn.Conv2d(base,3,3,padding=1)

    def forward(self, image, timestep):
        t = self.time(timestep)
        a = self.enc1(image,t)
        b = self.enc2(self.down1(a),t)
        c = self.enc3(self.down2(b),t)
        h = self.mid(self.down3(c),t)
        h = self.dec3(torch.cat([F.interpolate(h,size=c.shape[-2:],mode="nearest"),c],1),t)
        h = self.dec2(torch.cat([F.interpolate(h,size=b.shape[-2:],mode="nearest"),b],1),t)
        h = self.dec1(torch.cat([F.interpolate(h,size=a.shape[-2:],mode="nearest"),a],1),t)
        return self.output(h)  # Predicted epsilon, not an RGB image or class label.


class EnergyModel(nn.Module):
    """One scalar energy per image. Lower energy means higher model preference."""
    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(3,16,3,stride=2,padding=1), nn.SiLU(),
            nn.Conv2d(16,32,3,stride=2,padding=1), nn.SiLU(),
            nn.Conv2d(32,64,3,stride=2,padding=1), nn.SiLU(),
            nn.Conv2d(64,128,3,stride=2,padding=1), nn.SiLU(),
            nn.Flatten(), nn.Linear(128*2*2,128), nn.SiLU(), nn.Linear(128,1),
        )

    def forward(self, image):
        return self.layers(image).flatten()
