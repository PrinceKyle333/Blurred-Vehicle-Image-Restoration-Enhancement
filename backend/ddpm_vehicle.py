# Conditional DDPM for vehicle deblurring (convolutional U-Net, v-prediction, cosine schedule, DDIM sampling).
# Model and sampler are copied from the DDPM_Vehicle_Deblurring notebook; only the packaging changed:
# no globals, any image size, and the output is returned at the input's original size.
import json
import math
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms.functional as TF
from PIL import Image, ImageOps

DEFAULT_CONFIG = dict(size=256, base=64, timesteps=1000, sample_steps=50, seed=42, weights_key="ema")


# ---------------- U-Net (identical to training) ----------------
def norm(c):
    return nn.GroupNorm(8, c)


class Block(nn.Module):
    def __init__(self, i, o, t):
        super().__init__()
        self.n1, self.c1 = norm(i), nn.Conv2d(i, o, 3, padding=1)
        self.t = nn.Linear(t, o)
        self.n2, self.c2 = norm(o), nn.Conv2d(o, o, 3, padding=1)
        self.skip = nn.Conv2d(i, o, 1) if i != o else nn.Identity()
        nn.init.zeros_(self.c2.weight); nn.init.zeros_(self.c2.bias)

    def forward(self, x, t):
        h = self.c1(F.silu(self.n1(x))) + self.t(t)[:, :, None, None]
        return self.c2(F.silu(self.n2(h))) + self.skip(x)


class UNet(nn.Module):
    def __init__(self, base=64, mults=(1, 2, 4, 4)):
        super().__init__()
        self.base = base; t = base * 4
        self.tmlp = nn.Sequential(nn.Linear(base, t), nn.SiLU(), nn.Linear(t, t))
        self.inp = nn.Conv2d(6, base, 3, padding=1)   # noisy image + blurred image
        ch = [base * m for m in mults]; c = base
        self.down, self.ds = nn.ModuleList(), nn.ModuleList()
        for i, o in enumerate(ch):
            self.down.append(nn.ModuleList([Block(c, o, t), Block(o, o, t)])); c = o
            self.ds.append(nn.Conv2d(c, c, 3, 2, 1) if i < len(ch) - 1 else nn.Identity())
        self.mid = nn.ModuleList([Block(c, c, t), Block(c, c, t)])
        self.up, self.us = nn.ModuleList(), nn.ModuleList()
        for i in reversed(range(len(ch))):
            o = ch[i]
            self.up.append(nn.ModuleList([Block(c + o, o, t), Block(o, o, t)])); c = o
            self.us.append(nn.Sequential(nn.Upsample(scale_factor=2), nn.Conv2d(c, c, 3, padding=1)) if i > 0 else nn.Identity())
        self.out = nn.Sequential(norm(c), nn.SiLU(), nn.Conv2d(c, 3, 3, padding=1))
        self.down_factor = 2 ** (len(mults) - 1)

    def forward(self, xt, cond, t):
        half = self.base // 2
        f = torch.exp(-math.log(10000) * torch.arange(half, device=t.device) / half)
        a = t.float()[:, None] * f[None]
        e = self.tmlp(torch.cat([a.sin(), a.cos()], 1))
        h = self.inp(torch.cat([xt, cond], 1)); skips = []
        for (b1, b2), d in zip(self.down, self.ds):
            h = b2(b1(h, e), e); skips.append(h); h = d(h)
        for b in self.mid:
            h = b(h, e)
        for (b1, b2), u in zip(self.up, self.us):
            h = b1(torch.cat([h, skips.pop()], 1), e); h = u(b2(h, e))
        return self.out(h)


# ---------------- Diffusion wrapper ----------------
def cosine_abar(T):
    s = torch.linspace(0, 1, T + 1, dtype=torch.float64)
    ab = torch.cos((s + 0.008) / 1.008 * math.pi / 2) ** 2; ab = ab / ab[0]
    betas = (1 - ab[1:] / ab[:-1]).clamp(max=0.999)
    return torch.cumprod(1 - betas, 0).float()


class DDPMDeblurrer(nn.Module):
    def __init__(self, config=None):
        super().__init__()
        self.config = {**DEFAULT_CONFIG, **(config or {})}
        self.net = UNet(self.config["base"])
        self.register_buffer("abar", cosine_abar(self.config["timesteps"]), persistent=False)

    @torch.no_grad()
    def restore(self, cond, steps=None, seed=None, margin=16):
        """cond: blurred batch in [-1, 1], any H/W. Returns restored batch in [-1, 1] (DDIM, v-prediction)."""
        steps = steps or self.config["sample_steps"]
        T = self.config["timesteps"]
        h, w = cond.shape[-2:]
        # pad to a multiple of the U-Net's downsampling factor, plus a margin cropped away afterwards
        m = self.net.down_factor
        ph, pw = margin + (-(h + margin)) % m, margin + (-(w + margin)) % m
        mode = "reflect" if ph < h and pw < w else "replicate"
        cond = F.pad(cond, (0, pw, 0, ph), mode=mode)

        device = cond.device
        use_amp = device.type == "cuda"
        g = torch.Generator(device=device)
        if seed is None:
            g.seed()
        else:
            g.manual_seed(seed)
        x = torch.randn(cond.shape, generator=g, device=device)
        ts = torch.linspace(T - 1, 0, steps).long().tolist()
        for i, t in enumerate(ts):
            a = self.abar[t]
            with torch.autocast(device.type, enabled=use_amp):
                v = self.net(x, cond, torch.full((len(x),), t, device=device))
            v = v.float()
            x0 = (a.sqrt() * x - (1 - a).sqrt() * v).clamp(-1, 1)
            if i == len(ts) - 1:
                break
            eps = (x - a.sqrt() * x0) / (1 - a).sqrt()
            an = self.abar[ts[i + 1]]
            x = an.sqrt() * x0 + (1 - an).sqrt() * eps
        return x0[..., :h, :w]


# ---------------- Helpers for inference / web apps ----------------
def load_ddpm(weights_path, device="cpu", config_path=None):
    weights_path = Path(weights_path)
    if config_path is None:
        candidate = weights_path.with_name("ddpm_config.json")
        config_path = candidate if candidate.exists() else None
    config = json.loads(Path(config_path).read_text()) if config_path else {}
    # Checkpoint is a plain dict of tensors/numbers ({"ema", "base", "state"}), so weights_only is safe.
    ckpt = torch.load(weights_path, map_location=device, weights_only=True)
    if "base" in ckpt:
        config["base"] = int(ckpt["base"])
    model = DDPMDeblurrer(config)
    model.net.load_state_dict(ckpt[model.config.get("weights_key", "ema")], strict=True)
    return model.to(device).eval()


@torch.no_grad()
def deblur_pil(model, image, steps=None, seed=None, max_side=768):
    # Deblur a PIL image and return a PIL image of the same size.
    # Training used ImageOps.fit to size x size (shorter side scaled to `size`), so the whole image is
    # scaled to the same shorter side, restored without cropping, and enlarged back to its original size.
    size = model.config["size"]
    device = next(model.parameters()).device
    image = ImageOps.exif_transpose(image).convert("RGB")
    orig_size = image.size
    scale = size / min(orig_size)
    if max(orig_size) * scale > max_side:
        scale = max_side / max(orig_size)
    work_size = (max(1, round(orig_size[0] * scale)), max(1, round(orig_size[1] * scale)))
    work = image.resize(work_size, Image.BICUBIC) if work_size != orig_size else image
    x = (TF.to_tensor(work) * 2 - 1).unsqueeze(0).to(device)
    y = model.restore(x, steps=steps, seed=seed)
    out = TF.to_pil_image(((y[0].float() + 1) / 2).clamp(0, 1).cpu())
    return out.resize(orig_size, Image.BICUBIC) if out.size != orig_size else out


if __name__ == "__main__":
    import sys
    # run: python ddpm_vehicle.py checkpoints/ddpm_vehicle.pth photo.jpg [restored.png]
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    mdl = load_ddpm(sys.argv[1], device=dev)
    deblur_pil(mdl, Image.open(sys.argv[2]), seed=DEFAULT_CONFIG["seed"]).save(sys.argv[3] if len(sys.argv) > 3 else "restored.png")
