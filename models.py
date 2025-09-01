# models.py
import torch
import torch.nn as nn
import math

class SinusoidalPosEmb(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim
    def forward(self, t):
        device = t.device
        half_dim = self.dim // 2
        emb = math.log(10000) / (half_dim - 1)
        emb = torch.exp(torch.arange(half_dim, device=device) * -emb)
        emb = t[:, None] * emb[None, :]
        emb = torch.cat([emb.sin(), emb.cos()], dim=-1)
        return emb

class TinyConditionalUNet(nn.Module):
    def __init__(self, num_classes=3, base_channels=256, time_emb_dim=32):
        super().__init__()
        self.time_mlp = nn.Sequential(
            SinusoidalPosEmb(time_emb_dim),
            nn.Linear(time_emb_dim, time_emb_dim),
            nn.ReLU()
        )
        self.label_emb = nn.Embedding(num_classes, time_emb_dim)
        self.cond_proj = nn.Linear(time_emb_dim, base_channels*2)
        self.enc1 = nn.Conv2d(4, base_channels, 3, padding=1)
        self.enc2 = nn.Conv2d(base_channels, base_channels*2, 3, padding=1)
        self.bot = nn.Conv2d(base_channels*2, base_channels*2, 3, padding=1)
        self.dec1 = nn.ConvTranspose2d(base_channels*2, base_channels, 3, stride=1, padding=1)
        self.dec2 = nn.Conv2d(base_channels, 4, 3, padding=1)
        self.relu = nn.ReLU()
    def forward(self, x, t, labels):
        t_emb = self.time_mlp(t)
        l_emb = self.label_emb(labels)
        cond = t_emb + l_emb
        cond = self.cond_proj(cond)[:, :, None, None]
        h = self.relu(self.enc1(x))
        h = self.relu(self.enc2(h))
        h = h + cond
        h = self.relu(self.bot(h))
        h = self.relu(self.dec1(h))
        h = self.dec2(h)
        return h
