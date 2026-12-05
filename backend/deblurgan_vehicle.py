# DeblurGAN-v2 generator with an FPN + MobileNetV2 backbone.
# Standalone file: copy it to your web app together with the exported .pth weights.
from pathlib import Path
from PIL import Image
import numpy as np

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms.functional as TF
from torchvision.models import mobilenet_v2, MobileNet_V2_Weights


def conv_norm_relu(in_ch, out_ch):
    return nn.Sequential(nn.Conv2d(in_ch, out_ch, 3, padding=1),
                         nn.InstanceNorm2d(out_ch, affine=True),
                         nn.ReLU(inplace=True))


def upsample_to(x, ref):
    return F.interpolate(x, size=ref.shape[-2:], mode='nearest')


class FPNHead(nn.Module):
    def __init__(self, in_ch, mid_ch, out_ch):
        super().__init__()
        self.block0 = nn.Conv2d(in_ch, mid_ch, 3, padding=1, bias=False)
        self.block1 = nn.Conv2d(mid_ch, out_ch, 3, padding=1, bias=False)

    def forward(self, x):
        x = F.relu(self.block0(x), inplace=True)
        return F.relu(self.block1(x), inplace=True)


class FPN(nn.Module):
    def __init__(self, num_filters=128, pretrained=True):
        super().__init__()
        weights = MobileNet_V2_Weights.IMAGENET1K_V1 if pretrained else None
        features = mobilenet_v2(weights=weights).features
        # Encoder stages (output channels / stride)
        self.enc0 = features[0:2]    # 16  ch, 1/2
        self.enc1 = features[2:4]    # 24  ch, 1/4
        self.enc2 = features[4:7]    # 32  ch, 1/8
        self.enc3 = features[7:11]   # 64  ch, 1/16
        self.enc4 = features[11:16]  # 160 ch, 1/32
        # 1x1 lateral connections
        self.lateral4 = nn.Conv2d(160, num_filters, 1, bias=False)
        self.lateral3 = nn.Conv2d(64, num_filters, 1, bias=False)
        self.lateral2 = nn.Conv2d(32, num_filters, 1, bias=False)
        self.lateral1 = nn.Conv2d(24, num_filters, 1, bias=False)
        self.lateral0 = nn.Conv2d(16, num_filters // 2, 1, bias=False)
        # Top-down smoothing
        self.td1 = conv_norm_relu(num_filters, num_filters)
        self.td2 = conv_norm_relu(num_filters, num_filters)
        self.td3 = conv_norm_relu(num_filters, num_filters)

    def encoders(self):
        return [self.enc0, self.enc1, self.enc2, self.enc3, self.enc4]

    def forward(self, x):
        e0 = self.enc0(x); e1 = self.enc1(e0); e2 = self.enc2(e1); e3 = self.enc3(e2); e4 = self.enc4(e3)
        lat3, lat2, lat1 = self.lateral3(e3), self.lateral2(e2), self.lateral1(e1)
        map4 = self.lateral4(e4)
        map3 = self.td1(lat3 + upsample_to(map4, lat3))
        map2 = self.td2(lat2 + upsample_to(map3, lat2))
        map1 = self.td3(lat1 + upsample_to(map2, lat1))
        return self.lateral0(e0), map1, map2, map3, map4


class DeblurGANv2MobileNet(nn.Module):
    # Input/output: (B, 3, H, W) tensors in [-1, 1]. Any H, W works (multiples of 32 are most efficient).
    def __init__(self, num_filters=64, num_filters_fpn=128, pretrained_backbone=True):
        super().__init__()
        self.fpn = FPN(num_filters_fpn, pretrained_backbone)
        self.head1 = FPNHead(num_filters_fpn, num_filters, num_filters)
        self.head2 = FPNHead(num_filters_fpn, num_filters, num_filters)
        self.head3 = FPNHead(num_filters_fpn, num_filters, num_filters)
        self.head4 = FPNHead(num_filters_fpn, num_filters, num_filters)
        self.smooth = conv_norm_relu(4 * num_filters, num_filters)
        self.smooth2 = conv_norm_relu(num_filters, num_filters // 2)
        self.final = nn.Conv2d(num_filters // 2, 3, 3, padding=1)

    def set_backbone_trainable(self, trainable):
        # Freeze/unfreeze the pretrained MobileNetV2 encoder (frozen = BatchNorm stats kept fixed too)
        for enc in self.fpn.encoders():
            enc.train(trainable and self.training)
            for p in enc.parameters():
                p.requires_grad = trainable

    def forward(self, x):
        map0, map1, map2, map3, map4 = self.fpn(x)
        map1 = self.head1(map1)
        map2 = upsample_to(self.head2(map2), map1)
        map3 = upsample_to(self.head3(map3), map1)
        map4 = upsample_to(self.head4(map4), map1)
        smoothed = self.smooth(torch.cat([map4, map3, map2, map1], dim=1))
        smoothed = self.smooth2(upsample_to(smoothed, map0) + map0)
        smoothed = upsample_to(smoothed, x)
        out = torch.tanh(self.final(smoothed)) + x          # global residual
        return torch.clamp(out, -1, 1)


# The app and notebook use this same whole-image preprocessing.
def working_rgb(image, size, jpeg_draft=True):
    if size is None or size == 0:
        return image.convert('RGB')
    scale = size / max(image.size)
    # I2SB gives the shorter side a minimum of 8 pixels for extreme aspect ratios.
    target = (max(8, round(image.width * scale)), max(8, round(image.height * scale)))
    stream = getattr(image, 'fp', None)
    if jpeg_draft and image.format == 'JPEG' and stream is not None:
        # Draft must run before convert/load. A second decoder preserves the caller's PIL image.
        position = stream.tell()
        try:
            with Image.open(stream) as decoder:
                decoder.draft('RGB', target)
                rgb = decoder.convert('RGB')
        finally:
            stream.seek(position)
    else:
        rgb = image.convert('RGB')
    return rgb.resize(target, Image.Resampling.BICUBIC) if rgb.size != target else rgb


def load_generator(weights_path, device='cpu'):
    model = DeblurGANv2MobileNet(pretrained_backbone=False)
    weights_path = Path(weights_path)
    state = torch.load(weights_path, map_location='cpu', weights_only=True)
    if 'generator' in state:                     # also accept the training checkpoint
        state = state['generator']
    model.load_state_dict(state)
    settings = getattr(state, '_metadata', {}).get('', {}).get('preprocessing', {})
    model.img_size = settings.get('IMG_SIZE', 384)
    model.jpeg_draft = settings.get('JPEG_DRAFT', True)
    model.use_amp = settings.get('USE_AMP', True)
    return model.to(device).eval()


# A deployment alternative, evaluated separately from the project's standard bicubic output.
def apply_native_residual(original, input01, restored01):
    delta = (restored01.detach().float().cpu() - input01.detach().float().cpu()).numpy()
    rgb = np.asarray(original.convert('RGB')).astype(np.float32)
    for channel, correction in enumerate(delta):
        enlarged = Image.fromarray(correction).resize(original.size, Image.Resampling.BICUBIC)
        rgb[:, :, channel] += 255. * np.asarray(enlarged)
    return Image.fromarray(np.clip(np.rint(rgb), 0, 255).astype(np.uint8))


@torch.inference_mode()
def deblur_pil(model, image, max_side=None, preserve_native_detail=False):
    """Resize the whole photo to the training size, restore it, and return an original-size RGB PIL image."""
    original_size = image.size
    size = getattr(model, 'img_size', 384) if max_side is None else max_side
    original = image
    image = working_rgb(image, size, getattr(model, 'jpeg_draft', True))
    device = next(model.parameters()).device
    x = (TF.to_tensor(image) * 2 - 1).unsqueeze(0).to(device)
    with torch.autocast(device_type=device.type, enabled=device.type == 'cuda' and getattr(model, 'use_amp', True)):
        y = model(x)
    if preserve_native_detail:
        return apply_native_residual(original, ((x[0].float()+1)/2).clamp(0,1), ((y[0].float()+1)/2).clamp(0,1))
    out = TF.to_pil_image(((y[0].float() + 1) / 2).clamp(0, 1).cpu())
    return out.resize(original_size, Image.Resampling.BICUBIC) if out.size != original_size else out
