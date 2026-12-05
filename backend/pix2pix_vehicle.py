# Pix2Pix (Isola et al., 2017) U-Net generator for vehicle deblurring, plus inference helpers.
# Standalone file: copy it to the web app together with pix2pix_vehicle.pth.
# Layout follows the official pytorch-CycleGAN-and-pix2pix UnetGenerator.
import io
import math
import sys
import time
from functools import partial
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms.functional as TF
from PIL import Image, ImageOps

DEFAULT_CONFIG = dict(in_ch=3, out_ch=3, ngf=64, num_downs=6, norm='instance', use_dropout=True, img_size=384,
                      global_residual=False)


def norm_layer(kind):
    if kind == 'instance':
        return partial(nn.InstanceNorm2d, affine=False, track_running_stats=False)
    if kind == 'batch':
        return partial(nn.BatchNorm2d, affine=True, track_running_stats=True)
    raise ValueError(f'Unknown norm: {kind}')


class UNetGenerator(nn.Module):
    # Encoder-decoder with skip connections. Input sides must be multiples of 2**num_downs.
    def __init__(self, in_ch=3, out_ch=3, ngf=64, num_downs=6, norm='instance', use_dropout=True, global_residual=False):
        super().__init__()
        assert num_downs >= 5, 'the Pix2Pix U-Net needs at least 5 down-sampling steps'
        # global_residual=False is the original Pix2Pix. True (optional experiment, not in the paper) adds the
        # input to the output so the network only predicts a correction, as DeblurGAN-v2 does.
        self.global_residual = global_residual
        Norm = norm_layer(norm)
        bias = norm == 'instance'                      # official rule: conv bias only without BatchNorm
        chs = [ngf, ngf * 2, ngf * 4] + [ngf * 8] * (num_downs - 3)
        self.num_downs, self.multiple = num_downs, 2 ** num_downs

        # Encoder: level 0 has no norm (outermost); the bottleneck has no norm (innermost)
        self.down = nn.ModuleList([nn.Conv2d(in_ch, chs[0], 4, 2, 1, bias=bias)])
        for i in range(1, num_downs):
            layers = [nn.LeakyReLU(0.2, True), nn.Conv2d(chs[i - 1], chs[i], 4, 2, 1, bias=bias)]
            if i < num_downs - 1:
                layers.append(Norm(chs[i]))
            self.down.append(nn.Sequential(*layers))

        # Decoder: innermost block first, then levels num_downs-2 ... 1, then the output block
        self.up = nn.ModuleList([nn.Sequential(nn.ReLU(True),
                                               nn.ConvTranspose2d(chs[-1], chs[-2], 4, 2, 1, bias=bias),
                                               Norm(chs[-2]))])
        for i in range(num_downs - 2, 0, -1):
            layers = [nn.ReLU(True), nn.ConvTranspose2d(chs[i] * 2, chs[i - 1], 4, 2, 1, bias=bias), Norm(chs[i - 1])]
            if use_dropout and 4 <= i <= num_downs - 2:   # official: dropout in the inner ngf*8 blocks
                layers.append(nn.Dropout(0.5))
            self.up.append(nn.Sequential(*layers))
        self.up.append(nn.Sequential(nn.ReLU(True), nn.ConvTranspose2d(chs[0] * 2, out_ch, 4, 2, 1), nn.Tanh()))

    def forward(self, x):
        inp, skips = x, []
        for layer in self.down:
            x = layer(x)
            skips.append(x)
        x = self.up[0](skips[-1])                       # bottleneck -> level num_downs-2
        for j, layer in enumerate(self.up[1:]):
            level = self.num_downs - 2 - j
            x = layer(torch.cat([x, skips[level]], dim=1))   # skip connection
        return (x + inp).clamp(-1, 1) if self.global_residual else x


def init_weights(net, gain=0.02):
    # Official Pix2Pix initialisation: conv weights ~ N(0, 0.02), BatchNorm weights ~ N(1, 0.02)
    for m in net.modules():
        if isinstance(m, (nn.Conv2d, nn.ConvTranspose2d)):
            nn.init.normal_(m.weight, 0.0, gain)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.BatchNorm2d):
            nn.init.normal_(m.weight, 1.0, gain)
            nn.init.zeros_(m.bias)
    return net


def pad_to_square(x, multiple):
    # Pad right/bottom to a square whose side is a multiple of `multiple` (mirror padding, as in training).
    h, w = x.shape[-2:]
    side = math.ceil(max(h, w) / multiple) * multiple
    ph, pw = side - h, side - w
    if ph or pw:
        mode = 'reflect' if ph < h and pw < w else 'replicate'
        x = F.pad(x, (0, pw, 0, ph), mode=mode)
    return x, (h, w)


def build_generator(config=None):
    cfg = {**DEFAULT_CONFIG, **(config or {})}
    model = UNetGenerator(cfg['in_ch'], cfg['out_ch'], cfg['ngf'], cfg['num_downs'], cfg['norm'], cfg['use_dropout'],
                          cfg.get('global_residual', False))
    model.config = cfg
    return model


def load_generator(weights_path, device='cpu'):
    ckpt = torch.load(weights_path, map_location='cpu', weights_only=True)
    state, cfg = (ckpt['state_dict'], ckpt.get('config', {})) if 'state_dict' in ckpt else (ckpt, {})
    model = build_generator(cfg)
    model.load_state_dict(state)
    return model.to(device).eval()


def load_image(source):
    # Path, bytes or PIL image -> RGB PIL image (phone EXIF rotation applied). Raises ValueError if unreadable.
    try:
        if isinstance(source, Image.Image):
            img = source
        elif isinstance(source, (bytes, bytearray)):
            img = Image.open(io.BytesIO(source))
        else:
            img = Image.open(source)
        img = ImageOps.exif_transpose(img)
        return img.convert('RGB')
    except Exception as error:
        raise ValueError(f'Not a readable image: {error}') from error


def resize_whole(img, size):
    scale = size / max(img.size)
    new_size = (max(8, round(img.width * scale)), max(8, round(img.height * scale)))
    return img.resize(new_size, Image.BICUBIC) if new_size != img.size else img


def preprocess(img, img_size):
    # Whole image -> (1, 3, h, w) tensor in [-1, 1] at the working size, plus the original size.
    img = img.convert('RGB')
    original_size = img.size
    work = resize_whole(img, img_size) if img_size else img
    return (TF.to_tensor(work) * 2 - 1).unsqueeze(0), original_size


@torch.inference_mode()
def infer(model, x, amp=True):
    # Pad -> generator -> remove padding. Returns a float tensor in [-1, 1] with the input's size.
    device = next(model.parameters()).device
    xp, (h, w) = pad_to_square(x.to(device), model.multiple)
    with torch.autocast(device_type=device.type, enabled=amp and device.type == 'cuda'):
        y = model(xp)
    return y[..., :h, :w].float()


def postprocess(y, original_size):
    out = TF.to_pil_image(((y[0] + 1) / 2).clamp(0, 1).cpu())
    return out.resize(original_size, Image.BICUBIC) if out.size != original_size else out


def deblur_pil(model, image, img_size=None, amp=True):
    # PIL image in -> restored RGB PIL image out, same size as the input.
    size = img_size or model.config.get('img_size', 384)
    x, original_size = preprocess(image, size)
    return postprocess(infer(model, x, amp), original_size)


def deblur_timed(model, image, img_size=None, amp=True):
    # Same as deblur_pil, plus measured times (seconds) for each stage.
    device = next(model.parameters()).device
    sync = torch.cuda.synchronize if device.type == 'cuda' else (lambda: None)
    t0 = time.perf_counter()
    x, original_size = preprocess(image, img_size or model.config.get('img_size', 384))
    sync(); t1 = time.perf_counter()
    y = infer(model, x, amp)
    sync(); t2 = time.perf_counter()
    out = postprocess(y, original_size)
    t3 = time.perf_counter()
    return out, dict(preprocess_s=t1 - t0, inference_s=t2 - t1, postprocess_s=t3 - t2, total_s=t3 - t0)


if __name__ == '__main__':
    # Command line: python pix2pix_vehicle.py WEIGHTS INPUT_IMAGE OUTPUT_IMAGE
    weights, src, dst = sys.argv[1:4]
    net = load_generator(weights, 'cuda' if torch.cuda.is_available() else 'cpu')
    restored, times = deblur_timed(net, load_image(src))
    restored.save(dst)
    print(f'OK {restored.size[0]}x{restored.size[1]} {restored.mode} total_s={times["total_s"]:.3f}')
