"""HeatNet: network building blocks and the point-detector models."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn

# ======================================================================
# Int8-friendly building blocks: Conv-BN-ReLU6 and inverted residuals (no SiLU/attention, static shapes).
# ======================================================================

def make_divisible(v: float, d: int = 8) -> int:
    n = max(d, int(v + d / 2) // d * d)
    if n < 0.9 * v:
        n += d
    return n


class ConvBNAct(nn.Sequential):
    def __init__(self, cin: int, cout: int, k: int = 3, s: int = 1, groups: int = 1, act: bool = True,
                 dilation: int = 1) -> None:
        pad = (k - 1) // 2 * dilation
        layers: list[nn.Module] = [
            nn.Conv2d(cin, cout, k, s, pad, dilation=dilation, groups=groups, bias=False),
            nn.BatchNorm2d(cout),
        ]
        if act:
            layers.append(nn.ReLU6(inplace=True))
        super().__init__(*layers)


class InvertedResidual(nn.Module):
    def __init__(self, cin: int, cout: int, stride: int, expand: int, dilation: int = 1) -> None:
        super().__init__()
        hid = make_divisible(cin * expand)
        layers: list[nn.Module] = []
        if expand != 1:
            layers.append(ConvBNAct(cin, hid, 1))
        layers += [ConvBNAct(hid, hid, 3, stride, groups=hid, dilation=dilation), ConvBNAct(hid, cout, 1, act=False)]
        self.body = nn.Sequential(*layers)
        self.use_res = stride == 1 and cin == cout

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.body(x)
        return x + y if self.use_res else y


def stage(cin: int, cout: int, depth: int, stride: int, expand: int, dilation: int = 1) -> nn.Sequential:
    blocks = [InvertedResidual(cin, cout, stride, expand, 1)]
    blocks += [InvertedResidual(cout, cout, 1, expand, dilation) for _ in range(depth - 1)]
    return nn.Sequential(*blocks)


class DWSep(nn.Sequential):
    """Depthwise 3x3 + pointwise 1x1, both with BN + ReLU6."""

    def __init__(self, cin: int, cout: int, dilation: int = 1) -> None:
        super().__init__(ConvBNAct(cin, cin, 3, groups=cin, dilation=dilation), ConvBNAct(cin, cout, 1))


class ContextBlock(nn.Module):
    """Cheap multi-dilation context (sum of dilated depthwise branches) for WBC-vs-parasite disambiguation."""

    def __init__(self, c: int, dilations=(1, 2, 4)) -> None:
        super().__init__()
        self.branches = nn.ModuleList([ConvBNAct(c, c, 3, groups=c, dilation=d) for d in dilations])
        self.proj = ConvBNAct(c, c, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.branches[0](x)
        for b in self.branches[1:]:
            y = y + b(x)
        return x + self.proj(y)


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


@torch.no_grad()
def count_macs(model: nn.Module, input_hw: tuple[int, int], in_ch: int = 3) -> int:
    """Multiply-accumulates of Conv2d/Linear layers for one image (forward hooks; host-side proxy only)."""
    total = [0]

    def conv_hook(m: nn.Conv2d, _inp, out):
        kh, kw = m.kernel_size
        total[0] += out.numel() // out.shape[0] * (m.in_channels // m.groups) * kh * kw

    def lin_hook(m: nn.Linear, _inp, out):
        total[0] += out.numel() // out.shape[0] * m.in_features

    hooks = []
    for m in model.modules():
        if isinstance(m, nn.Conv2d):
            hooks.append(m.register_forward_hook(conv_hook))
        elif isinstance(m, nn.Linear):
            hooks.append(m.register_forward_hook(lin_hook))
    was_training = model.training
    model.eval()
    dev = next(model.parameters()).device
    model(torch.zeros(1, in_ch, *input_hw, device=dev))
    model.train(was_training)
    for h in hooks:
        h.remove()
    return int(total[0])


# ======================================================================
# HeatNet: a tiny point (centre-heatmap) detector for parasites and WBCs, trained from scratch.
#
# Why points, not boxes: parasites are 15-45 px blobs annotated as circles, points or loose boxes depending on the site;
# counting (density = parasites per WBC x 8,000/uL) only needs centres. A CenterNet-style head at stride 4 predicts
# per-class centre heatmaps, a sub-cell offset, the log-diameter, and (optionally) species logits at parasite centres.
#
# Design for phones: ReLU6 everywhere (int8-friendly), depthwise-separable decoder, one shared head trunk, static
# shapes (inputs padded to a multiple of 32), no attention, no SiLU. `TimmHeatNet` swaps in a timm backbone for the
# scratch-vs-ImageNet-pretrained ablation (same decoder and head).
# ======================================================================

HEAT_PRIOR = -math.log((1 - 0.1) / 0.1)  # sigmoid(-2.197) = 0.1 (CenterNet initialisation)


class Decoder(nn.Module):
    """FPN-lite: fuse strides 16 -> 8 -> 4 with nearest x2 upsampling (static, quantisation-friendly)."""

    def __init__(self, in_chs: tuple[int, int, int], ch: int) -> None:
        super().__init__()
        self.lat4, self.lat8, self.lat16 = (ConvBNAct(c, ch, 1) for c in in_chs)
        self.smooth8 = DWSep(ch, ch)
        self.smooth4 = DWSep(ch, ch)

    def forward(self, f4: torch.Tensor, f8: torch.Tensor, f16: torch.Tensor) -> torch.Tensor:
        p16 = self.lat16(f16)
        p8 = self.smooth8(self.lat8(f8) + F.interpolate(p16, scale_factor=2.0, mode="nearest"))
        return self.smooth4(self.lat4(f4) + F.interpolate(p8, scale_factor=2.0, mode="nearest"))


class Head(nn.Module):
    def __init__(self, ch: int, num_classes: int, species: bool) -> None:
        super().__init__()
        self.trunk = DWSep(ch, ch)
        self.heat = nn.Conv2d(ch, num_classes, 1)
        self.off = nn.Conv2d(ch, 2, 1)
        self.size = nn.Conv2d(ch, 1, 1)
        self.species = nn.Conv2d(ch, 2, 1) if species else None
        nn.init.constant_(self.heat.bias, HEAT_PRIOR)
        for m in (self.off, self.size):
            nn.init.normal_(m.weight, std=0.001)
            nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        t = self.trunk(x)
        out = {"heat": self.heat(t), "off": self.off(t), "logd": self.size(t)}
        if self.species is not None:
            out["species"] = self.species(t)
        return out


class HeatNet(nn.Module):
    stride = 4

    def __init__(
        self,
        num_classes: int = 2,
        width: float = 1.0,
        depths: tuple[int, int, int, int] = (1, 2, 3, 2),
        chans: tuple[int, int, int, int, int] = (16, 24, 40, 80, 112),
        expand: int | tuple[int, int, int, int] = (2, 4, 4, 4),
        dec_ch: int = 48,
        species: bool = True,
        context: bool = True,
        norm_mean: float = 0.5,
        norm_std: float = 0.25,
    ) -> None:
        super().__init__()
        c = [make_divisible(v * width) for v in chans]
        e = (expand,) * 4 if isinstance(expand, int) else tuple(expand)
        self.stem = ConvBNAct(3, c[0], 3, 2)
        self.s1 = stage(c[0], c[1], depths[0], 2, e[0])
        self.s2 = stage(c[1], c[2], depths[1], 2, e[1])
        self.s3 = stage(c[2], c[3], depths[2], 2, e[2])
        self.s4 = stage(c[3], c[4], depths[3], 1, e[3], dilation=2)
        self.ctx = ContextBlock(c[4]) if context else nn.Identity()
        self.dec = Decoder((c[1], c[2], c[4]), dec_ch)
        self.head = Head(dec_ch, num_classes, species)
        self.register_buffer("mean", torch.tensor(norm_mean).view(1, 1, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor(norm_std).view(1, 1, 1, 1), persistent=False)

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        """x: float RGB in [0, 1], NCHW, H and W multiples of 32."""
        x = (x - self.mean) / self.std
        f2 = self.stem(x)
        f4 = self.s1(f2)
        f8 = self.s2(f4)
        f16 = self.ctx(self.s4(self.s3(f8)))
        return self.head(self.dec(f4, f8, f16))


class TimmHeatNet(nn.Module):
    """Same decoder/head on a timm backbone (features at strides 4/8/16). For the init ablation only."""

    stride = 4

    def __init__(self, backbone: str = "mobilenetv4_conv_small", pretrained: bool = False, num_classes: int = 2,
                 dec_ch: int = 48, species: bool = True) -> None:
        super().__init__()
        import timm  # optional dependency, preinstalled on Kaggle

        probe = timm.create_model(backbone, pretrained=False, features_only=True)
        reds = probe.feature_info.reduction()
        idx = tuple(reds.index(r) for r in (4, 8, 16))
        del probe
        self.backbone = timm.create_model(backbone, pretrained=pretrained, features_only=True, out_indices=idx)
        chs = tuple(self.backbone.feature_info.channels())
        self.dec = Decoder(chs, dec_ch)
        self.head = Head(dec_ch, num_classes, species)
        cfg = getattr(self.backbone, "pretrained_cfg", None) or {}
        mean = cfg.get("mean", (0.485, 0.456, 0.406))
        std = cfg.get("std", (0.229, 0.224, 0.225))
        self.register_buffer("mean", torch.tensor(mean).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor(std).view(1, 3, 1, 1), persistent=False)

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        f4, f8, f16 = self.backbone((x - self.mean) / self.std)
        return self.head(self.dec(f4, f8, f16))


class Verifier(nn.Module):
    """Cascade stage 2: tiny patch classifier on candidate crops (default 48x48 at the cache scale).

    Outputs a parasite-vs-not logit and optional species logits. ~3 MMACs per crop.
    """

    def __init__(self, width: float = 1.0, species: bool = True, crop: int = 48) -> None:
        super().__init__()

        c = [make_divisible(v * width) for v in (16, 24, 40, 64, 96)]
        self.crop = crop
        self.features = nn.Sequential(
            ConvBNAct(3, c[0], 3, 2),
            InvertedResidual(c[0], c[1], 1, 3),
            InvertedResidual(c[1], c[2], 2, 3),
            InvertedResidual(c[2], c[2], 1, 3),
            InvertedResidual(c[2], c[3], 2, 3),
            InvertedResidual(c[3], c[3], 1, 3),
            ConvBNAct(c[3], c[4], 1),
        )
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.cls = nn.Linear(c[4], 1)
        self.species = nn.Linear(c[4], 2) if species else None
        self.register_buffer("mean", torch.tensor(0.5).view(1, 1, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor(0.25).view(1, 1, 1, 1), persistent=False)

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        f = self.pool(self.features((x - self.mean) / self.std)).flatten(1)
        out = {"logit": self.cls(f).squeeze(1)}
        if self.species is not None:
            out["species"] = self.species(f)
        return out


PRESETS: dict[str, dict] = {
    "heatnet_xs": {"width": 0.75, "depths": (1, 2, 2, 1), "dec_ch": 32},
    "heatnet_s": {"width": 1.0, "depths": (1, 2, 3, 2), "dec_ch": 48},
    "heatnet_m": {"width": 1.5, "depths": (2, 3, 3, 2), "dec_ch": 64},
}


def build_model(cfg: dict) -> nn.Module:
    """cfg: {name: heatnet_xs|heatnet_s|heatnet_m|timm, species: bool, backbone: str, pretrained: bool, ...}."""
    name = cfg.get("name", "heatnet_s")
    species = bool(cfg.get("species", True))
    if name == "timm":
        return TimmHeatNet(cfg.get("backbone", "mobilenetv4_conv_small"), bool(cfg.get("pretrained", False)),
                           dec_ch=int(cfg.get("dec_ch", 48)), species=species)
    if name == "verifier":
        return Verifier(float(cfg.get("width", 1.0)), species, int(cfg.get("crop", 48)))
    kw = dict(PRESETS.get(name, {}))
    for k in ("width", "depths", "dec_ch", "expand", "context", "chans"):
        if k in cfg:
            kw[k] = tuple(cfg[k]) if isinstance(cfg[k], list) else cfg[k]
    if cfg.get("pretrained"):
        raise ValueError("custom HeatNet has no pretrained weights; use name=timm for the init ablation")
    return HeatNet(species=species, **kw)
