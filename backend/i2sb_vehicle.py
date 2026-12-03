# I2SB (Image-to-Image Schrodinger Bridge) for deblurring, with a convolutional U-Net denoiser.
# Standalone file: copy it to the web app together with the exported .pth file.
# Bridge schedule, training label and sampler follow NVlabs/I2SB (Liu et al., 2023).
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms.functional as TF
from PIL import Image

DEFAULT_CONFIG = dict(base_ch=64, ch_mult=[1, 2, 4, 4], num_res_blocks=2, dropout=0.0,
                      interval=1000, beta_max=0.3, cond_x1=True, img_size=None)


# ---------------- U-Net denoiser (no attention) ----------------
def timestep_embedding(t, dim):
    # t: (B,) floats in [0, 1]
    half = dim // 2
    freqs = torch.exp(-math.log(10000) * torch.arange(half, device=t.device, dtype=torch.float32) / half)
    args = t.float()[:, None] * 1000 * freqs[None]
    return torch.cat([torch.cos(args), torch.sin(args)], dim=-1)


class ResBlock(nn.Module):
    def __init__(self, in_ch, out_ch, temb_dim, dropout=0.0):
        super().__init__()
        self.norm1 = nn.GroupNorm(32, in_ch)
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, padding=1)
        self.temb = nn.Linear(temb_dim, 2 * out_ch)            # scale and shift from the timestep
        self.norm2 = nn.GroupNorm(32, out_ch)
        self.dropout = nn.Dropout(dropout)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1)
        nn.init.zeros_(self.conv2.weight); nn.init.zeros_(self.conv2.bias)
        self.skip = nn.Conv2d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()

    def forward(self, x, temb):
        h = self.conv1(F.silu(self.norm1(x)))
        scale, shift = self.temb(F.silu(temb))[:, :, None, None].chunk(2, dim=1)
        h = self.norm2(h) * (1 + scale) + shift
        h = self.conv2(self.dropout(F.silu(h)))
        return self.skip(x) + h


class Downsample(nn.Module):
    def __init__(self, ch):
        super().__init__()
        self.conv = nn.Conv2d(ch, ch, 3, stride=2, padding=1)

    def forward(self, x):
        return self.conv(x)


class Upsample(nn.Module):
    def __init__(self, ch):
        super().__init__()
        self.conv = nn.Conv2d(ch, ch, 3, padding=1)

    def forward(self, x):
        return self.conv(F.interpolate(x, scale_factor=2, mode='nearest'))


class UNet(nn.Module):
    def __init__(self, in_ch=6, out_ch=3, base_ch=64, ch_mult=(1, 2, 4, 4), num_res_blocks=2, dropout=0.0):
        super().__init__()
        self.base_ch = base_ch
        temb_dim = base_ch * 4
        self.temb = nn.Sequential(nn.Linear(base_ch, temb_dim), nn.SiLU(), nn.Linear(temb_dim, temb_dim))
        self.inp = nn.Conv2d(in_ch, base_ch, 3, padding=1)
        self.down = nn.ModuleList()
        chans, ch = [base_ch], base_ch
        for i, m in enumerate(ch_mult):
            for _ in range(num_res_blocks):
                self.down.append(ResBlock(ch, base_ch * m, temb_dim, dropout)); ch = base_ch * m; chans.append(ch)
            if i != len(ch_mult) - 1:
                self.down.append(Downsample(ch)); chans.append(ch)
        self.mid = nn.ModuleList([ResBlock(ch, ch, temb_dim, dropout), ResBlock(ch, ch, temb_dim, dropout)])
        self.up = nn.ModuleList()
        for i, m in reversed(list(enumerate(ch_mult))):
            for _ in range(num_res_blocks + 1):
                self.up.append(ResBlock(ch + chans.pop(), base_ch * m, temb_dim, dropout)); ch = base_ch * m
            if i != 0:
                self.up.append(Upsample(ch))
        self.out = nn.Sequential(nn.GroupNorm(32, ch), nn.SiLU(), nn.Conv2d(ch, out_ch, 3, padding=1))
        nn.init.zeros_(self.out[-1].weight); nn.init.zeros_(self.out[-1].bias)
        self.downscale = 2 ** (len(ch_mult) - 1)                # input sides must be multiples of this

    def forward(self, x, t, cond=None):
        if cond is not None:
            x = torch.cat([x, cond], dim=1)
        temb = self.temb(timestep_embedding(t, self.base_ch))
        h = self.inp(x)
        hs = [h]
        for layer in self.down:
            h = layer(h, temb) if isinstance(layer, ResBlock) else layer(h)
            hs.append(h)
        for layer in self.mid:
            h = layer(h, temb)
        for layer in self.up:
            h = layer(torch.cat([h, hs.pop()], dim=1), temb) if isinstance(layer, ResBlock) else layer(h)
        return self.out(h)


# ---------------- I2SB bridge ----------------
def gaussian_product_coef(sigma1, sigma2):
    denom = sigma1 ** 2 + sigma2 ** 2
    return sigma2 ** 2 / denom, sigma1 ** 2 / denom, (sigma1 ** 2 * sigma2 ** 2) / denom


class I2SBBridge(nn.Module):
    # x0 = sharp image (step 0), x1 = blurred image (step interval-1)
    def __init__(self, interval=1000, beta_max=0.3):
        super().__init__()
        assert interval % 2 == 0, 'interval must be even'
        self.interval = interval
        betas = torch.linspace(1e-4 ** 0.5, (beta_max / interval) ** 0.5, interval, dtype=torch.float64) ** 2
        betas = torch.cat([betas[:interval // 2], betas[:interval // 2].flip(0)])   # symmetric schedule
        std_fwd = betas.cumsum(0).sqrt()
        std_bwd = betas.flip(0).cumsum(0).flip(0).sqrt()
        mu_x0, mu_x1, var = gaussian_product_coef(std_fwd, std_bwd)
        for name, value in dict(std_fwd=std_fwd, std_bwd=std_bwd, mu_x0=mu_x0, mu_x1=mu_x1, std_sb=var.sqrt()).items():
            self.register_buffer(name, value.float(), persistent=False)          # not saved in the .pth

    @staticmethod
    def _at(values, step):
        return values[step].view(-1, 1, 1, 1)

    def q_sample(self, step, x0, x1, ot_ode=False):
        # A point on the bridge between sharp x0 and blurred x1
        xt = self._at(self.mu_x0, step) * x0 + self._at(self.mu_x1, step) * x1
        if not ot_ode:
            xt = xt + self._at(self.std_sb, step) * torch.randn_like(xt)
        return xt.detach()

    def compute_label(self, step, x0, xt):
        # Training target: scaled direction from the sharp image to x_t
        return ((xt - x0) / self._at(self.std_fwd, step)).detach()

    def compute_pred_x0(self, step, xt, net_out):
        return (xt - self._at(self.std_fwd, step) * net_out).clamp(-1, 1)

    def p_posterior(self, nprev, n, xn, x0, ot_ode=False):
        std_n, std_nprev = self.std_fwd[n], self.std_fwd[nprev]
        std_delta = (std_n ** 2 - std_nprev ** 2).sqrt()
        mu_x0, mu_xn, var = gaussian_product_coef(std_nprev, std_delta)
        xt_prev = mu_x0 * x0 + mu_xn * xn
        if not ot_ode and nprev > 0:
            xt_prev = xt_prev + var.sqrt() * torch.randn_like(xt_prev)
        return xt_prev

    def sample_steps(self, nfe):
        return torch.linspace(0, self.interval - 1, nfe + 1).round().long().tolist()

    @torch.no_grad()
    def sample(self, net, x1, nfe=10, cond_x1=True, ot_ode=False, amp=True, return_traj=False):
        # Start at the blurred image and walk back to the sharp estimate in `nfe` steps
        steps = self.sample_steps(nfe)
        xt, traj = x1, []
        use_amp = amp and x1.device.type == 'cuda'
        for prev_step, step in zip(steps[:-1][::-1], steps[1:][::-1]):
            t = torch.full((x1.shape[0],), step, device=x1.device, dtype=torch.long)
            with torch.autocast(device_type=x1.device.type, enabled=use_amp):
                out = net(xt, t.float() / self.interval, x1 if cond_x1 else None)
            pred_x0 = self.compute_pred_x0(t, xt, out.float())
            xt = self.p_posterior(prev_step, step, xt, pred_x0, ot_ode)
            if return_traj:
                traj.append((step, xt.detach().cpu(), pred_x0.detach().cpu()))
        xt = xt.clamp(-1, 1)
        return (xt, traj) if return_traj else xt


# ---------------- Full model ----------------
class I2SBDeblurrer(nn.Module):
    def __init__(self, config=None):
        super().__init__()
        cfg = {**DEFAULT_CONFIG, **(config or {})}
        self.config = cfg
        self.net = UNet(in_ch=6 if cfg['cond_x1'] else 3, base_ch=cfg['base_ch'], ch_mult=tuple(cfg['ch_mult']),
                        num_res_blocks=cfg['num_res_blocks'], dropout=cfg['dropout'])
        self.bridge = I2SBBridge(cfg['interval'], cfg['beta_max'])

    def _restore_full(self, x1, nfe, ot_ode, amp, margin=16):
        # Pad right/bottom by mirroring (same as training), plus a margin that is cropped away again
        m = self.net.downscale
        h, w = x1.shape[-2:]
        ph = margin + (-(h + margin)) % m
        pw = margin + (-(w + margin)) % m
        mode = 'reflect' if ph < h and pw < w else 'replicate'
        x = F.pad(x1, (0, pw, 0, ph), mode=mode)
        out = self.bridge.sample(self.net, x, nfe=nfe, cond_x1=self.config['cond_x1'], ot_ode=ot_ode, amp=amp)
        return out[..., :h, :w]

    @staticmethod
    def _window(h, w, overlap, device):
        def ramp(n):
            r = torch.ones(n)
            k = min(overlap, n // 2)
            if k > 0:
                r[:k] = torch.linspace(0.1, 1, k); r[-k:] = torch.linspace(1, 0.1, k)
            return r
        return (ramp(h)[:, None] * ramp(w)[None]).to(device)

    @torch.no_grad()
    def restore(self, x1, nfe=10, ot_ode=False, tile=None, overlap=64, amp=True, oom_tile=768):
        # x1: (B, 3, H, W) blurred images in [-1, 1]. Returns restored images in [-1, 1].
        # If the whole image does not fit in GPU memory, falls back to overlapping tiles of `oom_tile` px.
        H, W = x1.shape[-2:]
        if tile is None or (H <= tile and W <= tile):
            try:
                return self._restore_full(x1, nfe, ot_ode, amp)
            except torch.cuda.OutOfMemoryError:
                if oom_tile is None or (H <= oom_tile and W <= oom_tile):
                    raise
                torch.cuda.empty_cache()
                tile = oom_tile
        th, tw = min(tile, H), min(tile, W)
        overlap = min(overlap, th // 4, tw // 4)
        def starts(length, t):
            s = list(range(0, length - t + 1, t - overlap))
            return s if s[-1] == length - t else s + [length - t]
        out = torch.zeros_like(x1)
        weight = torch.zeros(1, 1, H, W, device=x1.device)
        win = self._window(th, tw, overlap, x1.device)
        for top in starts(H, th):
            for left in starts(W, tw):
                patch = x1[..., top:top + th, left:left + tw]
                out[..., top:top + th, left:left + tw] += self._restore_full(patch, nfe, ot_ode, amp) * win
                weight[..., top:top + th, left:left + tw] += win
        return out / weight


# ---------------- Helpers for inference / web apps ----------------
def load_i2sb(weights_path, device='cpu'):
    ckpt = torch.load(weights_path, map_location=device, weights_only=True)
    model = I2SBDeblurrer(ckpt.get('config'))
    model.load_state_dict(ckpt['model'])
    return model.to(device).eval()


@torch.no_grad()
def deblur_pil(model, image, nfe=10, max_side=None, tile=None, seed=None):
    # Deblur a PIL image and return a PIL image of the same size.
    # By default the image is processed at the resolution used in training (config img_size),
    # then enlarged back to its original size.
    if max_side is None:
        max_side = model.config.get('img_size')
    if seed is not None:
        torch.manual_seed(seed)
    device = next(model.parameters()).device
    image = image.convert('RGB')
    orig_size = image.size
    if max_side and max(orig_size) > max_side:
        scale = max_side / max(orig_size)
        image = image.resize((round(orig_size[0] * scale), round(orig_size[1] * scale)), Image.BICUBIC)
    x = (TF.to_tensor(image) * 2 - 1).unsqueeze(0).to(device)
    y = model.restore(x, nfe=nfe, tile=tile)
    out = TF.to_pil_image(((y[0].float() + 1) / 2).clamp(0, 1).cpu())
    return out.resize(orig_size, Image.BICUBIC) if out.size != orig_size else out
