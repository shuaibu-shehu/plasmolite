"""SYNTHETIC thick-smear-like fields for unit tests and the local smoke run ONLY.

Every record has source="synthetic" and site "SYN*". Synthetic data must never support an accuracy or clinical claim
(data-governance rule); it only exercises code paths (parsing -> cache -> training -> evaluation -> export).
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
from PIL import Image

from plasmolite.data.cache import CLS_PARASITE, CLS_WBC, SHAPE_CIRCLE, make_record, species_index


def _disk(canvas: np.ndarray, cx: float, cy: float, r: float, color, alpha: float = 1.0) -> None:
    h, w = canvas.shape[:2]
    x0, x1 = max(0, int(cx - r - 2)), min(w, int(cx + r + 3))
    y0, y1 = max(0, int(cy - r - 2)), min(h, int(cy + r + 3))
    if x0 >= x1 or y0 >= y1:
        return
    yy, xx = np.mgrid[y0:y1, x0:x1]
    m = np.clip(r + 0.5 - np.hypot(xx + 0.5 - cx, yy + 0.5 - cy), 0, 1)[..., None] * alpha
    canvas[y0:y1, x0:x1] = canvas[y0:y1, x0:x1] * (1 - m) + np.asarray(color, np.float32) * m


def render_field(
    rng: np.random.Generator,
    w: int = 960,
    h: int = 720,
    n_par: int = 10,
    n_wbc: int = 4,
    par_d: float = 18.0,
    wbc_d: float = 46.0,
    tint=(232, 200, 230),
    fov_frac: float = 0.46,
    n_debris: int = 12,
) -> tuple[np.ndarray, list[list]]:
    """Return (rgb uint8, objects [cls, x, y, d, shape, species]) in pixel coordinates."""
    img = np.zeros((h, w, 3), np.float32)
    cx, cy, r = w / 2 + rng.uniform(-10, 10), h / 2 + rng.uniform(-10, 10), fov_frac * min(w, h) * 1.25
    yy, xx = np.mgrid[0:h, 0:w]
    inside = np.hypot(xx - cx, yy - cy) < r
    noise = rng.normal(0, 6, (h // 8 + 1, w // 8 + 1, 1)).repeat(8, 0).repeat(8, 1)[:h, :w]
    base = np.asarray(tint, np.float32) + noise
    img[inside] = base[inside]
    img[~inside] = 8.0
    objs: list[list] = []

    def rand_point(margin: float) -> tuple[float, float]:
        for _ in range(100):
            a, rr = rng.uniform(0, 2 * math.pi), r * math.sqrt(rng.uniform(0, 1)) - margin
            x, y = cx + rr * math.cos(a), cy + rr * math.sin(a)
            if margin < x < w - margin and margin < y < h - margin:
                return x, y
        return cx, cy

    for _ in range(n_debris):  # light-purple specks: hard negatives
        x, y = rand_point(6)
        _disk(img, x, y, rng.uniform(2, 4), (190, 150, 200), 0.8)
    for _ in range(n_wbc):
        x, y = rand_point(wbc_d)
        d = wbc_d * rng.uniform(0.85, 1.15)
        _disk(img, x, y, d / 2, (70, 40, 120))
        objs.append([CLS_WBC, x, y, d, SHAPE_CIRCLE, -1])
    for _ in range(n_par):
        x, y = rand_point(par_d)
        d = par_d * rng.uniform(0.8, 1.2)
        _disk(img, x, y, d / 2, (120, 60, 150), 0.9)
        _disk(img, x + d * 0.15, y - d * 0.1, d / 5, (60, 20, 90))  # chromatin dot
        objs.append([CLS_PARASITE, x, y, d, SHAPE_CIRCLE, 0])
    return np.clip(img, 0, 255).astype(np.uint8), objs


def make_synthetic_dataset(
    out_dir: str | Path,
    sites: tuple[str, ...] = ("SYNA", "SYNB", "SYNC"),
    patients_per_site: int = 6,
    images_per_patient: int = 4,
    seed: int = 0,
) -> list[dict]:
    """Write SYNTHETIC JPEG fields and return unified records. Every third patient is negative (no parasites)."""
    out_dir = Path(out_dir)
    rng = np.random.default_rng(seed)
    recs = []
    for si, site in enumerate(sites):
        scale = (1.0, 0.8, 1.2)[si % 3]
        tint = ((232, 200, 230), (220, 210, 240), (236, 214, 200))[si % 3]
        for p in range(patients_per_site):
            positive = p % 3 != 2
            species = "Pf" if p % 2 == 0 else "Pv"
            pid = f"{site}_P{p:02d}"
            for i in range(images_per_patient):
                w, h = int(960 * scale), int(720 * scale)
                n_par = int(rng.integers(3, 16)) if positive else 0
                rgb, objs = render_field(rng, w, h, n_par=n_par, n_wbc=int(rng.integers(2, 6)),
                                         par_d=18 * scale, wbc_d=46 * scale, tint=tint)
                for o in objs:
                    if o[0] == CLS_PARASITE:
                        o[5] = species_index(species)
                path = out_dir / site / pid / f"img_{i:02d}.jpg"
                path.parent.mkdir(parents=True, exist_ok=True)
                Image.fromarray(rgb).save(path, quality=92)
                recs.append(
                    make_record(
                        id=f"synthetic/{pid}/img_{i:02d}",
                        source="synthetic",
                        site=site,
                        patient=pid,
                        group=f"syn:{pid}",
                        group_kind="synthetic",
                        species=species if positive else None,
                        slide_label=1 if positive else 0,
                        annotated=True,
                        ann_classes=["parasite", "wbc"],
                        path=str(path),
                        rel=f"{site}/{pid}/img_{i:02d}.jpg",
                        label_frame="raw",
                        coord_mode="abs",
                        objs=objs,
                        field_label=1 if n_par else 0,
                    )
                )
    return recs
