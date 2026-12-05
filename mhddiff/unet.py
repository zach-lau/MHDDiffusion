"""
Small UNet: one residual block per resolution level (3 levels by default), LayerNorm + swish.

"LayerNorm" here is GroupNorm with a single group, i.e. normalisation over (C, H, W)
per sample, which is the usual LayerNorm for conv feature maps.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint


def layer_norm(ch):
    return nn.GroupNorm(1, ch, eps=1e-6)


class FourierEmbedding(nn.Module):
    """Random Fourier features of the scalar noise level (as in EDM's VE/EDM nets)."""

    def __init__(self, dim, scale=16.0):
        super().__init__()
        self.register_buffer("freqs", torch.randn(dim // 2) * scale)

    def forward(self, x):
        x = x.float()[:, None] * (2 * math.pi * self.freqs[None, :])
        return torch.cat([x.cos(), x.sin()], dim=1)


class ResBlock(nn.Module):
    def __init__(self, in_ch, out_ch, emb_dim, dropout=0.0):
        super().__init__()
        self.norm1 = layer_norm(in_ch)
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, padding=1)
        self.emb = nn.Linear(emb_dim, 2 * out_ch)  # adaptive scale / shift from noise level
        self.norm2 = layer_norm(out_ch)
        self.dropout = nn.Dropout(dropout)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1)
        nn.init.zeros_(self.conv2.weight)
        nn.init.zeros_(self.conv2.bias)
        self.skip = nn.Conv2d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()

    def forward(self, x, emb):
        h = self.conv1(F.silu(self.norm1(x)))
        scale, shift = self.emb(emb)[:, :, None, None].chunk(2, dim=1)
        h = F.silu(self.norm2(h) * (1 + scale) + shift)
        h = self.conv2(self.dropout(h))
        return (h + self.skip(x)) * math.sqrt(0.5)


class UNet(nn.Module):
    """
    in_conv -> [ResBlock -> down] x L -> [up -> concat skip -> ResBlock] x L -> out_conv
    With channel_mult=(1, 2, 4, 4) this is 4 encoder + 4 decoder residual blocks at
    resolutions H, H/2, H/4, H/8.
    """

    def __init__(self, in_ch=7, base_ch=64, channel_mult=(1, 2, 4, 4), emb_dim=256, dropout=0.1):
        super().__init__()
        chs = [base_ch * m for m in channel_mult]
        self.n_levels = len(chs)
        self.checkpoint = False  # activation checkpointing per ResBlock (set by train.py)

        self.noise_emb = nn.Sequential(
            FourierEmbedding(emb_dim),
            nn.Linear(emb_dim, emb_dim), nn.SiLU(),
            nn.Linear(emb_dim, emb_dim), nn.SiLU(),
        )
        self.in_conv = nn.Conv2d(in_ch, chs[0], 3, padding=1)

        self.enc = nn.ModuleList()
        self.down = nn.ModuleList()
        prev = chs[0]
        for i, c in enumerate(chs):
            self.enc.append(ResBlock(prev, c, emb_dim, dropout))
            prev = c
            if i < len(chs) - 1:
                self.down.append(nn.Conv2d(c, c, 3, stride=2, padding=1))

        self.up = nn.ModuleList()
        self.dec = nn.ModuleList()
        for i, c in enumerate(chs):
            self.dec.append(ResBlock(2 * c, c, emb_dim, dropout))
            if i < len(chs) - 1:
                self.up.append(nn.Conv2d(chs[i + 1], c, 3, padding=1))  # after nearest upsample

        self.out_norm = layer_norm(chs[0])
        self.out_conv = nn.Conv2d(chs[0], in_ch, 3, padding=1)
        nn.init.zeros_(self.out_conv.weight)
        nn.init.zeros_(self.out_conv.bias)

    def _block(self, blk, h, emb):
        if self.checkpoint and self.training and torch.is_grad_enabled():
            return checkpoint(blk, h, emb, use_reentrant=False)
        return blk(h, emb)

    def forward(self, x, c_noise):
        emb = self.noise_emb(c_noise)
        h = self.in_conv(x)
        skips = []
        for i, blk in enumerate(self.enc):
            h = self._block(blk, h, emb)
            skips.append(h)
            if i < self.n_levels - 1:
                h = self.down[i](h)
        for i in reversed(range(self.n_levels)):
            if i < self.n_levels - 1:
                h = self.up[i](F.interpolate(h, scale_factor=2, mode="nearest"))
            h = self._block(self.dec[i], torch.cat([h, skips[i]], dim=1), emb)
        return self.out_conv(F.silu(self.out_norm(h)))
