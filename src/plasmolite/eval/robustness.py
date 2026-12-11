"""Seeded corruption suite (applied to cached fields, uint8 HxWx3 -> uint8): defocus, illumination gradient,
hue/stain shift, JPEG, sensor noise, resolution drop. Severity values are physical-ish parameters (see config)."""

from __future__ import annotations

import io
import math

import numpy as np
from PIL import Image, ImageFilter


def _rng(seed: int, i: int) -> np.random.Generator:
    return np.random.default_rng([seed, i, 4242])


def defocus(img: np.ndarray, sigma: float, rng) -> np.ndarray:
    return np.asarray(Image.fromarray(img).filter(ImageFilter.GaussianBlur(radius=float(sigma))))


def illumination(img: np.ndarray, strength: float, rng) -> np.ndarray:
    h, w = img.shape[:2]
    a = rng.uniform(0, 2 * math.pi)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    ramp = ((xx - w / 2) * math.cos(a) + (yy - h / 2) * math.sin(a)) / (0.5 * math.hypot(w, h))
    gain = 1.0 + strength * ramp
    return np.clip(img.astype(np.float32) * gain[..., None], 0, 255).astype(np.uint8)


def hue(img: np.ndarray, radians: float, rng) -> np.ndarray:
    th = radians * (1 if rng.random() < 0.5 else -1)
    yiq = np.array([[0.299, 0.587, 0.114], [0.596, -0.274, -0.322], [0.211, -0.523, 0.312]], np.float32)
    c, s = math.cos(th), math.sin(th)
    rot = np.array([[1, 0, 0], [0, c, -s], [0, s, c]], np.float32)
    m = np.linalg.inv(yiq) @ rot @ yiq
    out = img.astype(np.float32) @ m.T
    return np.clip(out, 0, 255).astype(np.uint8)


def jpeg(img: np.ndarray, quality: float, rng) -> np.ndarray:
    buf = io.BytesIO()
    Image.fromarray(img).save(buf, format="JPEG", quality=int(quality))
    return np.asarray(Image.open(io.BytesIO(buf.getvalue())).convert("RGB"))


def noise(img: np.ndarray, sd: float, rng) -> np.ndarray:
    return np.clip(img.astype(np.float32) + rng.normal(0, sd, img.shape), 0, 255).astype(np.uint8)


def lowres(img: np.ndarray, factor: float, rng) -> np.ndarray:
    h, w = img.shape[:2]
    small = Image.fromarray(img).resize((max(8, int(w * factor)), max(8, int(h * factor))), Image.Resampling.BOX)
    return np.asarray(small.resize((w, h), Image.Resampling.BILINEAR))


CORRUPTIONS = {"defocus": defocus, "illumination": illumination, "hue": hue, "jpeg": jpeg, "noise": noise,
               "lowres": lowres}


def make_corruptor(name: str, severity: float, seed: int = 0):
    fn = CORRUPTIONS[name]

    def corrupt(img: np.ndarray, i: int) -> np.ndarray:
        return fn(img, severity, _rng(seed, i))

    return corrupt
