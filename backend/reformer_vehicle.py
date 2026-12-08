# Reformer-based image deblurring (patch tokens + LSH attention + reversible layers) and inference helpers.
# Standalone file: copy it to the web app together with reformer_vehicle.pth (requires reformer_pytorch==1.4.4).
# Reformer: Kitaev, Kaiser & Levskaya (ICLR 2020); layers from the reformer_pytorch library.
import io
import math
import sys
import time

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms.functional as TF
from PIL import Image, ImageOps
from reformer_pytorch import Reformer

DEFAULT_CONFIG = dict(patch=8, embed_dim=256, depth=6, heads=8, bucket_size=64, n_hashes=2, ff_chunks=8,
                      shallow_ch=32, reformer_fp32=True, img_size=384, jpeg_draft=True, inference_seed=0,
                      native_residual=True)


def sincos_2d(h, w, dim, device):
    # Fixed 2-D sine/cosine positional encoding for an h x w token grid -> (h*w, dim)
    assert dim % 4 == 0, 'embed_dim must be divisible by 4'
    yy, xx = torch.meshgrid(torch.arange(h, device=device, dtype=torch.float32),
                            torch.arange(w, device=device, dtype=torch.float32), indexing='ij')
    omega = 1.0 / (10000 ** (torch.arange(dim // 4, device=device, dtype=torch.float32) / (dim // 4)))
    y = yy.flatten()[:, None] * omega[None]
    x = xx.flatten()[:, None] * omega[None]
    return torch.cat([x.sin(), x.cos(), y.sin(), y.cos()], dim=1)


def side_multiple(patch, bucket_size):
    # Smallest side multiple so that (side/patch)^2 tokens is divisible by 2 * bucket_size (LSH requirement)
    k = 1
    while (k * k) % (2 * bucket_size):
        k += 1
    return patch * k


class ReformerDeblur(nn.Module):
    def __init__(self, patch=8, embed_dim=256, depth=6, heads=8, bucket_size=64, n_hashes=2, ff_chunks=8,
                 shallow_ch=32, reformer_fp32=True, **_):
        super().__init__()
        self.patch, self.embed_dim, self.reformer_fp32 = patch, embed_dim, reformer_fp32
        self.multiple = side_multiple(patch, bucket_size)
        self.shallow = nn.Sequential(nn.Conv2d(3, shallow_ch, 3, padding=1), nn.GELU(),
                                     nn.Conv2d(shallow_ch, shallow_ch, 3, padding=1))
        self.embed = nn.Conv2d(shallow_ch, embed_dim, patch, stride=patch)          # patch -> token
        self.norm_in = nn.LayerNorm(embed_dim)
        self.encoder = Reformer(dim=embed_dim, depth=depth, heads=heads, bucket_size=bucket_size,
                                n_hashes=n_hashes, ff_chunks=ff_chunks, causal=False)  # LSH + reversible
        self.norm_out = nn.LayerNorm(embed_dim)
        self.unembed = nn.Linear(embed_dim, shallow_ch * patch * patch)             # token -> patch
        self.fuse = nn.Sequential(nn.Conv2d(2 * shallow_ch, shallow_ch, 3, padding=1), nn.GELU(),
                                  nn.Conv2d(shallow_ch, 3, 3, padding=1))
        nn.init.zeros_(self.fuse[-1].weight); nn.init.zeros_(self.fuse[-1].bias)   # starts as identity

    def forward(self, x):
        b, _, H, W = x.shape
        if H % self.multiple or W % self.multiple:
            raise ValueError(f'input sides must be multiples of {self.multiple}; use pad_to_square()')
        s = self.shallow(x)
        t = self.embed(s)
        h, w = t.shape[-2:]
        t = t.flatten(2).transpose(1, 2)
        t = t + sincos_2d(h, w, self.embed_dim, x.device).to(t.dtype)
        if self.reformer_fp32:
            with torch.autocast(device_type=x.device.type, enabled=False):
                t = self.encoder(self.norm_in(t.float()))
        else:
            t = self.encoder(self.norm_in(t))
        t = self.unembed(self.norm_out(t))                                            # (B, h*w, C*p*p)
        u = F.pixel_shuffle(t.transpose(1, 2).reshape(b, -1, h, w), self.patch)       # (B, C, H, W)
        out = x + self.fuse(torch.cat([u.to(s.dtype), s], dim=1))                     # global residual
        return out.clamp(-1, 1)


def pad_to_square(x, multiple):
    # Pad right/bottom to a square whose side is a multiple of `multiple` (mirror padding, as in training).
    h, w = x.shape[-2:]
    side = math.ceil(max(h, w) / multiple) * multiple
    ph, pw = side - h, side - w
    if ph or pw:
        mode = 'reflect' if ph < h and pw < w else 'replicate'
        x = F.pad(x, (0, pw, 0, ph), mode=mode)
    return x, (h, w)


def build_model(config=None):
    cfg = {**DEFAULT_CONFIG, **(config or {})}
    model = ReformerDeblur(**cfg)
    model.config = cfg
    return model


def load_model(weights_path, device='cpu'):
    ckpt = torch.load(weights_path, map_location='cpu', weights_only=True)
    model = build_model(ckpt.get('config', {}))
    model.load_state_dict(ckpt['state_dict'])
    return model.to(device).eval()


def load_image(source):
    # Path, bytes or PIL image -> PIL image (phone EXIF rotation applied). Raises ValueError if unreadable.
    try:
        if isinstance(source, Image.Image):
            return ImageOps.exif_transpose(source)
        img = Image.open(io.BytesIO(source)) if isinstance(source, (bytes, bytearray)) else Image.open(source)
        img.load()
        return ImageOps.exif_transpose(img)
    except Exception as error:
        raise ValueError(f'Not a readable image: {error}') from error


def resize_whole(img, size):
    scale = size / max(img.size)
    target = (max(8, round(img.width * scale)), max(8, round(img.height * scale)))
    img = img.convert('RGB')
    return img.resize(target, Image.Resampling.BICUBIC) if img.size != target else img


def preprocess(img, img_size):
    # Whole image -> (1, 3, h, w) tensor in [-1, 1] at the working size, plus the original size.
    img = img.convert('RGB')
    original_size = img.size
    work = resize_whole(img, img_size) if img_size else img
    return (TF.to_tensor(work) * 2 - 1).unsqueeze(0), original_size


@torch.inference_mode()
def infer(model, x, amp=True, seed=None):
    # Pad -> model -> remove padding. Fixed seed = repeatable LSH hashing. Returns float tensor in [-1, 1].
    device = next(model.parameters()).device
    seed = model.config.get('inference_seed', 0) if seed is None else seed
    xp, (h, w) = pad_to_square(x.to(device), model.multiple)
    devices = [device.index if device.index is not None else torch.cuda.current_device()] if device.type == 'cuda' else []
    with torch.random.fork_rng(devices=devices):
        torch.manual_seed(seed)
        with torch.autocast(device_type=device.type, enabled=amp and device.type == 'cuda'):
            y = model(xp)
    return y[..., :h, :w].float()


def postprocess(y, original_size):
    out = TF.to_pil_image(((y[0] + 1) / 2).clamp(0, 1).cpu())
    return out.resize(original_size, Image.Resampling.BICUBIC) if out.size != original_size else out


def apply_native_residual(y, x_work, original):
    # Enlarge only the predicted CORRECTION (output - input at the working size) and add it to the original photo
    corr = (y - x_work.to(y.device)) / 2                                         # correction in [0, 1] units
    orig = TF.to_tensor(original.convert('RGB'))[None].to(y.device)
    corr = F.interpolate(corr, size=orig.shape[-2:], mode='bicubic', align_corners=False)
    return TF.to_pil_image((orig + corr)[0].clamp(0, 1).cpu())


def deblur_pil(model, image, img_size=None, amp=True, native_residual=None):
    # PIL image in -> restored RGB PIL image out, same size as the input.
    native = model.config.get('native_residual', True) if native_residual is None else native_residual
    image = image.convert('RGB')
    x, original_size = preprocess(image, img_size or model.config.get('img_size', 384))
    y = infer(model, x, amp)
    return apply_native_residual(y, x, image) if native else postprocess(y, original_size)


def deblur_timed(model, image, img_size=None, amp=True, native_residual=None):
    # Same as deblur_pil, plus measured times (seconds) for each stage.
    native = model.config.get('native_residual', True) if native_residual is None else native_residual
    device = next(model.parameters()).device
    sync = torch.cuda.synchronize if device.type == 'cuda' else (lambda: None)
    t0 = time.perf_counter()
    image = image.convert('RGB')
    x, original_size = preprocess(image, img_size or model.config.get('img_size', 384))
    sync(); t1 = time.perf_counter()
    y = infer(model, x, amp)
    sync(); t2 = time.perf_counter()
    out = apply_native_residual(y, x, image) if native else postprocess(y, original_size)
    t3 = time.perf_counter()
    return out, dict(preprocess_s=t1 - t0, inference_s=t2 - t1, postprocess_s=t3 - t2, total_s=t3 - t0)


if __name__ == '__main__':
    # Command line: python reformer_vehicle.py WEIGHTS INPUT_IMAGE OUTPUT_IMAGE
    weights, src, dst = sys.argv[1:4]
    net = load_model(weights, 'cuda' if torch.cuda.is_available() else 'cpu')
    restored, times = deblur_timed(net, load_image(src))
    restored.save(dst)
    print(f'OK {restored.size[0]}x{restored.size[1]} {restored.mode} total_s={times["total_s"]:.3f}')
