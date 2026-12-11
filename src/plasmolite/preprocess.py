"""Image preprocessing and the capture-quality gate."""

from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn.functional as F

# ======================================================================
# Shared preprocessing (train, evaluation, export parity, and the Android port must match this file).
#
# white_balance: divide each channel by its q-quantile over bright pixels (the stained-smear background inside the field
# of view), mapping the background to `target`. This removes most colour cast between phones/stains/sites at ~zero cost.
# ======================================================================

WB_Q, WB_DARK, WB_TARGET, WB_SUB = 0.9, 0.15, 0.9, 4


def white_balance(x: torch.Tensor, q: float = WB_Q, dark: float = WB_DARK, target: float = WB_TARGET,
                  sub: int = WB_SUB) -> torch.Tensor:
    """x: [B, 3, H, W] float in [0, 1]. Returns the balanced tensor (same shape, clamped to [0, 1])."""
    b = x.shape[0]
    xs = x[:, :, ::sub, ::sub].reshape(b, 3, -1).float()
    lum = xs.mean(1, keepdim=True)
    xs = torch.where(lum > dark, xs, torch.full_like(xs, float("nan")))
    v = torch.nanquantile(xs, q, dim=-1, keepdim=True)
    v = torch.nan_to_num(v, nan=1.0).clamp(min=0.2)
    return (x * (target / v)[..., None].to(x.dtype)).clamp(0, 1)


def white_balance_np(img: np.ndarray, q: float = WB_Q, dark: float = WB_DARK, target: float = WB_TARGET,
                     sub: int = WB_SUB) -> np.ndarray:
    """Reference numpy implementation (uint8 HxWx3 -> float32 HxWx3 in [0, 1]); used for parity tests."""
    x = img.astype(np.float32) / 255.0
    xs = x[::sub, ::sub].reshape(-1, 3)
    keep = xs.mean(1) > dark
    out = np.empty_like(x)
    for c in range(3):
        v = float(np.quantile(xs[keep, c], q)) if keep.any() else 1.0
        out[..., c] = np.clip(x[..., c] * (target / max(v, 0.2)), 0, 1)
    return out


def white_balance_u8(img: np.ndarray) -> np.ndarray:
    """uint8 HxWx3 -> white-balanced uint8 (same rule as `white_balance`). Baseline tiles use it so that every
    detector is trained and evaluated on identically harmonised fields."""
    return np.clip(np.rint(white_balance_np(img) * 255.0), 0, 255).astype(np.uint8)


def pad_to_multiple(x: torch.Tensor, m: int = 32) -> tuple[torch.Tensor, tuple[int, int]]:
    """Zero-pad bottom/right so H and W are multiples of m (model needs it for exact x2 upsampling)."""
    h, w = x.shape[-2:]
    ph, pw = (m - h % m) % m, (m - w % m) % m
    if ph or pw:
        x = F.pad(x, (0, pw, 0, ph))
    return x, (h, w)


def to_tensor(img: np.ndarray, device: str | torch.device = "cpu") -> torch.Tensor:
    """uint8 HxWx3 -> float [1, 3, H, W] in [0, 1]."""
    return torch.from_numpy(np.array(img, copy=True)).to(device).permute(2, 0, 1)[None].float().div_(255.0)


def resize_for_model(img: np.ndarray, input_scale: float) -> np.ndarray:
    """Resample a cached field to the model's input scale (area/LANCZOS via PIL)."""
    if abs(input_scale - 1.0) < 1e-6:
        return img
    from PIL import Image

    h, w = img.shape[:2]
    nw, nh = max(32, round(w * input_scale)), max(32, round(h * input_scale))
    return np.asarray(Image.fromarray(img).resize((nw, nh), Image.Resampling.BILINEAR if input_scale > 1
                                                  else Image.Resampling.BOX))


def model_input(img: np.ndarray, input_scale: float, wb: bool, device: str | torch.device = "cpu",
                multiple: int = 32) -> tuple[torch.Tensor, float]:
    """Full preprocessing for one field. Returns ([1,3,H',W'] tensor, scale factor model/cache)."""
    small = resize_for_model(img, input_scale)
    f = small.shape[1] / img.shape[1]
    x = to_tensor(small, device)
    if wb:
        x = white_balance(x)
    x, _ = pad_to_multiple(x, multiple)
    return x, f


def gaussian_kernel1d(sigma: torch.Tensor, radius: int) -> torch.Tensor:
    """sigma [N] -> kernels [N, 2r+1] (normalised)."""
    t = torch.arange(-radius, radius + 1, device=sigma.device, dtype=torch.float32)
    k = torch.exp(-(t[None] ** 2) / (2 * sigma[:, None].clamp(min=1e-3) ** 2))
    return k / k.sum(1, keepdim=True)


def blur_per_sample(x: torch.Tensor, sigma: torch.Tensor) -> torch.Tensor:
    """Separable Gaussian blur with a different sigma per sample (sigma ~0 means identity)."""
    b, c, h, w = x.shape
    radius = max(1, int(math.ceil(3 * float(sigma.max()))))
    k = gaussian_kernel1d(sigma, radius).to(x.dtype)  # [B, K]
    kx = k.repeat_interleave(c, 0)[:, None, None, :]
    ky = k.repeat_interleave(c, 0)[:, None, :, None]
    y = x.reshape(1, b * c, h, w)
    y = F.conv2d(F.pad(y, (radius, radius, 0, 0), mode="reflect"), kx, groups=b * c)
    y = F.conv2d(F.pad(y, (0, 0, radius, radius), mode="reflect"), ky, groups=b * c)
    return y.reshape(b, c, h, w)


# ======================================================================
# Capture-quality features for the quality gate (shared by evaluation and the app; numpy only).
#
# Computed on the cached field (fixed physical scale), inside the field-of-view mask, so values are comparable across
# phones and sites. The gate's thresholds are set on validation data only (see eval/calibration.py).
# ======================================================================

QUALITY_FEATURES = ("fov_ok", "focus", "brightness", "contrast", "saturation", "clipped", "stain_frac")


def field_quality(img: np.ndarray, fov_c: list[float] | None, sub: int = 2) -> np.ndarray:
    """img uint8 HxWx3 at cache scale -> float32 vector in QUALITY_FEATURES order."""
    x = img[::sub, ::sub].astype(np.float32) / 255.0
    h, w = x.shape[:2]
    lum = 0.299 * x[..., 0] + 0.587 * x[..., 1] + 0.114 * x[..., 2]
    if fov_c:
        cx, cy, r = fov_c[0] / sub, fov_c[1] / sub, fov_c[2] / sub * 0.92
        yy, xx = np.mgrid[0:h, 0:w]
        mask = (xx - cx) ** 2 + (yy - cy) ** 2 < r * r
    else:
        mask = lum > 0.12
    if mask.sum() < 100:
        mask = np.ones_like(lum, dtype=bool)
    # 3x3 Laplacian (variance of Laplacian = classic focus measure)
    lap = np.zeros_like(lum)
    lap[1:-1, 1:-1] = (lum[:-2, 1:-1] + lum[2:, 1:-1] + lum[1:-1, :-2] + lum[1:-1, 2:] - 4 * lum[1:-1, 1:-1])
    inner = mask.copy()
    inner[[0, -1], :] = False
    inner[:, [0, -1]] = False
    mx, mn = x.max(-1), x.min(-1)
    sat = np.where(mx > 1e-3, (mx - mn) / np.maximum(mx, 1e-3), 0)
    stain = 1.0 - x[..., 1]
    m_lum = lum[mask]
    feats = [
        1.0 if fov_c else 0.0,
        float(lap[inner].var() * 1e4) if inner.any() else 0.0,
        float(np.median(m_lum)),
        float(m_lum.std()),
        float(sat[mask].mean()),
        float((m_lum > 0.97).mean()),
        float((stain[mask] > np.median(stain[mask]) + 0.25).mean()),
    ]
    return np.asarray(feats, dtype=np.float32)


def gate(feats: np.ndarray, thresholds: dict[str, tuple[float | None, float | None]]) -> np.ndarray:
    """feats [N, F] -> bool [N] (True = acceptable). thresholds: name -> (min or None, max or None)."""
    ok = np.ones(len(feats), dtype=bool)
    for name, (lo, hi) in thresholds.items():
        j = QUALITY_FEATURES.index(name)
        if lo is not None:
            ok &= feats[:, j] >= lo
        if hi is not None:
            ok &= feats[:, j] <= hi
    return ok


def fit_gate(feats_val: np.ndarray, q: float = 0.02) -> dict[str, tuple[float | None, float | None]]:
    """Thresholds from the validation distribution of (presumed acceptable) fields: reject the extreme q tails."""
    th: dict[str, tuple[float | None, float | None]] = {}
    for name, lo_hi in (("focus", "lo"), ("brightness", "both"), ("contrast", "lo"), ("clipped", "hi")):
        v = feats_val[:, QUALITY_FEATURES.index(name)]
        lo = float(np.quantile(v, q)) if lo_hi in ("lo", "both") else None
        hi = float(np.quantile(v, 1 - q)) if lo_hi in ("hi", "both") else None
        th[name] = (lo, hi)
    return th
