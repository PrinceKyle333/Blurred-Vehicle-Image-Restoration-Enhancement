# Restormer (Zamir et al., CVPR 2022) for vehicle image deblurring, and inference helpers.
# Checkpoint: {"state_dict": ..., "model_kwargs": {...}, "config": {...}, "test_metrics": {...}}
# Input: RGB float tensor in [0, 1], (B, 3, H, W), H and W padded to a multiple of 8.
# Large images are restored in overlapping tiles to keep memory use bounded.
from __future__ import annotations

import os
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

FACTOR = 8      # three 2x downsamplings
MIN_SIZE = 16


class LayerNorm(nn.Module):
    # Layer norm over the channel dimension of a (B, C, H, W) tensor
    def __init__(self, dim: int, bias: bool = True, eps: float = 1e-5):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(1, dim, 1, 1))
        self.bias = nn.Parameter(torch.zeros(1, dim, 1, 1)) if bias else None
        self.eps = eps

    def forward(self, x):
        mu = x.mean(1, keepdim=True)
        var = x.var(1, keepdim=True, unbiased=False)
        x = (x - mu) / torch.sqrt(var + self.eps) * self.weight
        return x + self.bias if self.bias is not None else x


class FeedForward(nn.Module):
    # Gated-Dconv feed-forward network (GDFN)
    def __init__(self, dim: int, ffn_expansion_factor: float, bias: bool):
        super().__init__()
        hidden = int(dim * ffn_expansion_factor)
        self.project_in = nn.Conv2d(dim, hidden * 2, 1, bias=bias)
        self.dwconv = nn.Conv2d(hidden * 2, hidden * 2, 3, padding=1, groups=hidden * 2, bias=bias)
        self.project_out = nn.Conv2d(hidden, dim, 1, bias=bias)

    def forward(self, x):
        x1, x2 = self.dwconv(self.project_in(x)).chunk(2, dim=1)
        return self.project_out(F.gelu(x1) * x2)


class Attention(nn.Module):
    # Multi-Dconv head transposed attention (MDTA): attention across channels
    def __init__(self, dim: int, num_heads: int, bias: bool):
        super().__init__()
        self.num_heads = num_heads
        self.temperature = nn.Parameter(torch.ones(num_heads, 1, 1))
        self.qkv = nn.Conv2d(dim, dim * 3, 1, bias=bias)
        self.qkv_dwconv = nn.Conv2d(dim * 3, dim * 3, 3, padding=1, groups=dim * 3, bias=bias)
        self.project_out = nn.Conv2d(dim, dim, 1, bias=bias)

    def forward(self, x):
        b, c, h, w = x.shape
        q, k, v = self.qkv_dwconv(self.qkv(x)).chunk(3, dim=1)
        heads = self.num_heads
        q = F.normalize(q.reshape(b, heads, c // heads, h * w), dim=-1)
        k = F.normalize(k.reshape(b, heads, c // heads, h * w), dim=-1)
        v = v.reshape(b, heads, c // heads, h * w)
        attn = ((q @ k.transpose(-2, -1)) * self.temperature).softmax(dim=-1)
        return self.project_out((attn @ v).reshape(b, c, h, w))


class TransformerBlock(nn.Module):
    def __init__(self, dim: int, num_heads: int, ffn_expansion_factor: float, bias: bool):
        super().__init__()
        self.norm1 = LayerNorm(dim)
        self.attn = Attention(dim, num_heads, bias)
        self.norm2 = LayerNorm(dim)
        self.ffn = FeedForward(dim, ffn_expansion_factor, bias)

    def forward(self, x):
        x = x + self.attn(self.norm1(x))
        return x + self.ffn(self.norm2(x))


class OverlapPatchEmbed(nn.Module):
    def __init__(self, in_c: int = 3, embed_dim: int = 48, bias: bool = False):
        super().__init__()
        self.proj = nn.Conv2d(in_c, embed_dim, 3, padding=1, bias=bias)

    def forward(self, x):
        return self.proj(x)


class Downsample(nn.Module):
    def __init__(self, n_feat: int):
        super().__init__()
        self.body = nn.Sequential(nn.Conv2d(n_feat, n_feat // 2, 3, padding=1, bias=False), nn.PixelUnshuffle(2))

    def forward(self, x):
        return self.body(x)


class Upsample(nn.Module):
    def __init__(self, n_feat: int):
        super().__init__()
        self.body = nn.Sequential(nn.Conv2d(n_feat, n_feat * 2, 3, padding=1, bias=False), nn.PixelShuffle(2))

    def forward(self, x):
        return self.body(x)


def _blocks(dim, n, heads, ffn, bias):
    return nn.Sequential(*[TransformerBlock(dim, heads, ffn, bias) for _ in range(n)])


class Restormer(nn.Module):
    def __init__(self, inp_channels=3, out_channels=3, dim=48, num_blocks=(4, 6, 6, 8),
                 num_refinement_blocks=4, heads=(1, 2, 4, 8), ffn_expansion_factor=2.66, bias=False):
        super().__init__()
        self.patch_embed = OverlapPatchEmbed(inp_channels, dim)
        self.encoder_level1 = _blocks(dim, num_blocks[0], heads[0], ffn_expansion_factor, bias)
        self.down1_2 = Downsample(dim)
        self.encoder_level2 = _blocks(dim * 2, num_blocks[1], heads[1], ffn_expansion_factor, bias)
        self.down2_3 = Downsample(dim * 2)
        self.encoder_level3 = _blocks(dim * 4, num_blocks[2], heads[2], ffn_expansion_factor, bias)
        self.down3_4 = Downsample(dim * 4)
        self.latent = _blocks(dim * 8, num_blocks[3], heads[3], ffn_expansion_factor, bias)

        self.up4_3 = Upsample(dim * 8)
        self.reduce_chan_level3 = nn.Conv2d(dim * 8, dim * 4, 1, bias=bias)
        self.decoder_level3 = _blocks(dim * 4, num_blocks[2], heads[2], ffn_expansion_factor, bias)
        self.up3_2 = Upsample(dim * 4)
        self.reduce_chan_level2 = nn.Conv2d(dim * 4, dim * 2, 1, bias=bias)
        self.decoder_level2 = _blocks(dim * 2, num_blocks[1], heads[1], ffn_expansion_factor, bias)
        self.up2_1 = Upsample(dim * 2)
        self.decoder_level1 = _blocks(dim * 2, num_blocks[0], heads[0], ffn_expansion_factor, bias)
        self.refinement = _blocks(dim * 2, num_refinement_blocks, heads[0], ffn_expansion_factor, bias)
        self.output = nn.Conv2d(dim * 2, out_channels, 3, padding=1, bias=bias)

    def forward(self, inp):
        e1 = self.encoder_level1(self.patch_embed(inp))
        e2 = self.encoder_level2(self.down1_2(e1))
        e3 = self.encoder_level3(self.down2_3(e2))
        lat = self.latent(self.down3_4(e3))

        d3 = self.decoder_level3(self.reduce_chan_level3(torch.cat([self.up4_3(lat), e3], 1)))
        d2 = self.decoder_level2(self.reduce_chan_level2(torch.cat([self.up3_2(d3), e2], 1)))
        d1 = self.decoder_level1(torch.cat([self.up2_1(d2), e1], 1))
        return self.output(self.refinement(d1)) + inp   # global residual


def load_restormer(path: str, device: str = "cpu") -> Restormer:
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    state = ckpt.get("state_dict") or ckpt.get("model") or ckpt
    kwargs = dict(ckpt.get("model_kwargs") or {})
    for key in ("num_blocks", "heads"):
        if key in kwargs:
            kwargs[key] = tuple(kwargs[key])
    model = Restormer(**kwargs)
    model.load_state_dict(state, strict=True)
    return model.to(device).eval()


def _run(model, x):
    h, w = x.shape[-2:]
    th = max(MIN_SIZE, -(-h // FACTOR) * FACTOR)
    tw = max(MIN_SIZE, -(-w // FACTOR) * FACTOR)
    ph, pw = th - h, tw - w
    if ph or pw:
        mode = "reflect" if (ph < h and pw < w) else "replicate"
        x = F.pad(x, (0, pw, 0, ph), mode=mode)
    return model(x)[..., :h, :w]


def _starts(size, tile, stride):
    last = max(size - tile, 0)
    s = list(range(0, last + 1, stride))
    if s[-1] != last:
        s.append(last)
    return s


def restore_tensor(model, x, tile: int, overlap: int):
    h, w = x.shape[-2:]
    if h <= tile and w <= tile:
        return _run(model, x).clamp(0, 1)
    stride = max(tile - overlap, 1)
    out = torch.zeros_like(x)
    weight = torch.zeros((1, 1, h, w), device=x.device, dtype=x.dtype)
    for i in _starts(h, tile, stride):
        for j in _starts(w, tile, stride):
            out[..., i:i + tile, j:j + tile] += _run(model, x[..., i:i + tile, j:j + tile])
            weight[..., i:i + tile, j:j + tile] += 1
    return (out / weight).clamp(0, 1)


def deblur_pil(model, image: Image.Image, max_side: Optional[int] = None,
               tile: Optional[int] = None, overlap: Optional[int] = None) -> Image.Image:
    """Restore a PIL image; the result has the same size as the input.

    RESTORMER_MAX_SIDE (default 512, 0 = full resolution) downscales larger photos first,
    since CPU cost grows quickly with pixel count (1024 px takes minutes on CPU); RESTORMER_TILE / RESTORMER_TILE_OVERLAP set tiling.
    """
    max_side = int(os.getenv("RESTORMER_MAX_SIDE", "512")) if max_side is None else max_side
    tile = int(os.getenv("RESTORMER_TILE", "512")) if tile is None else tile
    overlap = int(os.getenv("RESTORMER_TILE_OVERLAP", "32")) if overlap is None else overlap

    rgb = image.convert("RGB")
    orig_size = rgb.size
    if max_side and max(orig_size) > max_side:
        scale = max_side / max(orig_size)
        rgb = rgb.resize((max(1, round(orig_size[0] * scale)), max(1, round(orig_size[1] * scale))),
                         Image.BICUBIC)

    device = next(model.parameters()).device
    arr = np.asarray(rgb, dtype=np.float32) / 255.0
    x = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).contiguous().to(device)
    with torch.inference_mode():
        y = restore_tensor(model, x, tile, overlap)
    out = Image.fromarray((y[0].permute(1, 2, 0).cpu().numpy() * 255.0 + 0.5).astype(np.uint8))
    return out.resize(orig_size, Image.BICUBIC) if out.size != orig_size else out
