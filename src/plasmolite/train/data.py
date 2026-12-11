"""Training data: targets, GPU augmentation and the dataset loader."""

from __future__ import annotations

import io
import math

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from plasmolite.data.cache import CLS_PARASITE, CacheReader, class_mask
from plasmolite.preprocess import blur_per_sample

# ======================================================================
# CenterNet-style targets and losses (computed in fp32 on the GPU).
#
# Object tensor layout per crop: [K, 6] = (cls, x, y, d, species, valid) in model-input pixels.
# Per-class annotation masks make partially labelled sources safe: e.g. WBCs are never annotated in the NLM P. vivax
# set, so the WBC heatmap loss is switched off for those crops instead of teaching the model that WBCs are background.
# ======================================================================

def gaussian_sigma(d_out: torch.Tensor, min_sigma: float = 0.8, factor: float = 0.15) -> torch.Tensor:
    """Sigma (output cells) grows with object diameter; small parasites keep a peaked target."""
    return torch.clamp(d_out * factor, min=min_sigma)


@torch.no_grad()
def render_targets(
    objs: torch.Tensor,
    out_hw: tuple[int, int],
    stride: int,
    num_classes: int = 2,
    default_d: tuple[float, ...] = (20.0, 48.0),
    chunk: int = 64,
) -> dict[str, torch.Tensor]:
    """objs [B, K, 6] -> heat [B, C, h, w], and per-object regression targets at integer centre cells."""
    b, k, _ = objs.shape
    h, w = out_hw
    dev = objs.device
    heat = torch.zeros(b, num_classes, h, w, device=dev)
    valid = objs[..., 5] > 0.5
    cls = objs[..., 0].long().clamp(0, num_classes - 1)
    x, y = objs[..., 1] / stride, objs[..., 2] / stride
    d = objs[..., 3].clone()
    dflt = torch.tensor(default_d, device=dev)[cls]
    d_known = d > 0
    d = torch.where(d_known, d, dflt)
    cx = x.floor().clamp(0, w - 1)
    cy = y.floor().clamp(0, h - 1)
    inside = valid & (x >= 0) & (x < w) & (y >= 0) & (y < h)
    sig = gaussian_sigma(d / stride)
    ys = torch.arange(h, device=dev, dtype=torch.float32).view(1, 1, h, 1)
    xs = torch.arange(w, device=dev, dtype=torch.float32).view(1, 1, 1, w)
    for c in range(num_classes):
        for s in range(0, k, chunk):
            sl = slice(s, s + chunk)
            m = inside[:, sl] & (cls[:, sl] == c)
            if not m.any():
                continue
            gx, gy, sg = cx[:, sl, None, None], cy[:, sl, None, None], sig[:, sl, None, None]
            g = torch.exp(-((xs - gx) ** 2 + (ys - gy) ** 2) / (2 * sg**2)) * m[:, :, None, None]
            heat[:, c] = torch.maximum(heat[:, c], g.amax(dim=1))
    ind = (cy * w + cx).long()
    return {
        "heat": heat,
        "ind": ind,
        "mask": inside.float(),
        "off": torch.stack([x - cx, y - cy], dim=-1),
        "logd": torch.log((d / stride).clamp(min=0.5)),
        "size_mask": (inside & d_known).float(),
        "cls": cls,
        "species": objs[..., 4].long(),
    }


def focal_heatmap_loss(logits: torch.Tensor, gt: torch.Tensor, cls_mask: torch.Tensor, alpha: float = 2.0,
                       beta: float = 4.0) -> torch.Tensor:
    """Penalty-reduced focal loss (CenterNet). cls_mask [B, C] switches off unannotated classes."""
    logits = logits.float()
    p = torch.sigmoid(logits).clamp(1e-4, 1 - 1e-4)
    m = cls_mask[:, :, None, None].float()
    pos = (gt >= 0.999).float() * m
    neg = (1 - (gt >= 0.999).float()) * m
    pos_loss = torch.log(p) * (1 - p) ** alpha * pos
    neg_loss = torch.log(1 - p) * p**alpha * (1 - gt) ** beta * neg
    n_pos = pos.sum().clamp(min=1.0)
    return -(pos_loss.sum() + neg_loss.sum()) / n_pos


def _gather(feat: torch.Tensor, ind: torch.Tensor) -> torch.Tensor:
    """feat [B, C, h, w], ind [B, K] -> [B, K, C]."""
    b, c, h, w = feat.shape
    f = feat.view(b, c, h * w).permute(0, 2, 1)
    return f.gather(1, ind.clamp(0, h * w - 1).unsqueeze(-1).expand(-1, -1, c))


def detection_losses(out: dict[str, torch.Tensor], tgt: dict[str, torch.Tensor], cls_mask: torch.Tensor,
                     weights: dict[str, float]) -> dict[str, torch.Tensor]:
    """All terms in fp32. Returns a dict including 'total'."""
    losses = {"heat": focal_heatmap_loss(out["heat"], tgt["heat"], cls_mask)}
    m = tgt["mask"]
    n = m.sum().clamp(min=1.0)
    off_p = _gather(out["off"].float(), tgt["ind"])
    losses["off"] = (F.l1_loss(off_p, tgt["off"], reduction="none").sum(-1) * m).sum() / n
    sm = tgt["size_mask"]
    size_p = _gather(out["logd"].float(), tgt["ind"]).squeeze(-1)
    losses["size"] = (F.smooth_l1_loss(size_p, tgt["logd"], reduction="none") * sm).sum() / sm.sum().clamp(min=1.0)
    if "species" in out:
        sp = tgt["species"]
        smask = m * (tgt["cls"] == 0).float() * (sp >= 0).float()
        if smask.sum() > 0:
            logits = _gather(out["species"].float(), tgt["ind"])
            ce = F.cross_entropy(logits.reshape(-1, 2), sp.clamp(min=0).reshape(-1), reduction="none")
            losses["species"] = (ce * smask.reshape(-1)).sum() / smask.sum()
        else:
            losses["species"] = out["species"].float().sum() * 0.0
    total = sum(weights.get(k, 1.0) * v for k, v in losses.items())
    losses["total"] = total
    return losses


# ======================================================================
# Batched GPU augmentation: exact geometric ops on images and object coordinates, plus photometric/stain jitter.
#
# The 4 Kaggle CPU cores are the bottleneck, so everything except crop sampling runs on the GPU.
# ======================================================================

def _u(gen: torch.Generator, n: int, lo: float, hi: float, device) -> torch.Tensor:
    return torch.rand(n, generator=gen, device="cpu").to(device) * (hi - lo) + lo


def geometric(x: torch.Tensor, objs: torch.Tensor, gen: torch.Generator) -> tuple[torch.Tensor, torch.Tensor]:
    """Random rot90 (k in 0..3) and horizontal flip per sample. Square inputs only. objs [B,K,6] (x at 1, y at 2)."""
    b, _, h, w = x.shape
    assert h == w, "geometric augmentation expects square crops"
    ks = torch.randint(0, 4, (b,), generator=gen).tolist()
    flips = (torch.rand(b, generator=gen) < 0.5).tolist()
    xo, oo = x.clone(), objs.clone()
    for i in range(b):
        xi, px, py = x[i], objs[i, :, 1].clone(), objs[i, :, 2].clone()
        if flips[i]:
            xi = torch.flip(xi, dims=(-1,))
            px = w - px
        for _ in range(ks[i]):
            # torch.rot90(dims=(-2,-1)): new[r, c] = old[c, W-1-r]  =>  (x, y) -> (y, W - x)
            xi = torch.rot90(xi, 1, dims=(-2, -1))
            px, py = py, w - px
        xo[i] = xi
        oo[i, :, 1], oo[i, :, 2] = px, py
    return xo, oo


def photometric(x: torch.Tensor, gen: torch.Generator, cfg: dict) -> torch.Tensor:
    """Brightness, contrast, gamma, saturation, hue (YIQ rotation), per-channel stain gain, blur, noise."""
    b, dev = x.shape[0], x.device
    if cfg.get("color", True):
        x = x * _u(gen, b, 0.85, 1.15, dev)[:, None, None, None]
        mean = x.mean(dim=(1, 2, 3), keepdim=True)
        x = (x - mean) * _u(gen, b, 0.8, 1.25, dev)[:, None, None, None] + mean
        x = x.clamp(1e-4, 1).pow(_u(gen, b, 0.8, 1.25, dev)[:, None, None, None])
        gray = (0.299 * x[:, 0:1] + 0.587 * x[:, 1:2] + 0.114 * x[:, 2:3])
        x = gray + (x - gray) * _u(gen, b, 0.7, 1.3, dev)[:, None, None, None]
    if cfg.get("stain", True):
        th = _u(gen, b, -0.2, 0.2, dev)  # radians (~ +/-11 degrees of hue)
        yiq = torch.tensor([[0.299, 0.587, 0.114], [0.596, -0.274, -0.322], [0.211, -0.523, 0.312]], device=dev)
        inv = torch.linalg.inv(yiq)
        c, s = torch.cos(th), torch.sin(th)
        rot = torch.zeros(b, 3, 3, device=dev)
        rot[:, 0, 0] = 1
        rot[:, 1, 1], rot[:, 1, 2], rot[:, 2, 1], rot[:, 2, 2] = c, -s, s, c
        m = inv[None] @ rot @ yiq[None]  # [B, 3, 3]
        x = torch.einsum("bij,bjhw->bihw", m, x)
        x = x * _u(gen, b * 3, 0.9, 1.1, dev).view(b, 3, 1, 1)
    p_blur = float(cfg.get("blur", 0.3))
    if p_blur > 0:
        on = (torch.rand(b, generator=gen) < p_blur).to(dev)
        sig = torch.where(on, _u(gen, b, 0.4, 1.6, dev), torch.full((b,), 1e-3, device=dev))
        x = blur_per_sample(x, sig)
    p_noise = float(cfg.get("noise", 0.3))
    if p_noise > 0:
        on = (torch.rand(b, generator=gen) < p_noise).to(dev).float()
        sd = _u(gen, b, 0.0, 0.03, dev) * on
        x = x + torch.randn_like(x) * sd[:, None, None, None]  # device RNG (state saved in checkpoints)
    return x.clamp(0, 1)


def augment_batch(x: torch.Tensor, objs: torch.Tensor, gen: torch.Generator, cfg: dict) -> tuple[torch.Tensor,
                                                                                                  torch.Tensor]:
    if cfg.get("geometric", True):
        x, objs = geometric(x, objs, gen)
    if cfg.get("photometric", True):
        x = photometric(x, gen, cfg)
    return x, objs


def lr_at(step: int, total: int, base: float, warmup: int, final_frac: float = 0.02) -> float:
    """Linear warmup then cosine decay to final_frac * base."""
    if step < warmup:
        return base * (step + 1) / max(1, warmup)
    t = (step - warmup) / max(1, total - warmup)
    return base * (final_frac + (1 - final_frac) * 0.5 * (1 + math.cos(math.pi * min(1.0, t))))


# ======================================================================
# Training data: random (object-biased) crops with scale jitter from the shard cache.
#
# Determinism and resume: the image order of epoch e is a pure function of (seed, e); each crop's randomness is a pure
# function of (seed, e, position). Resuming mid-epoch therefore replays exactly the remaining batches.
# ======================================================================

def epoch_order(n_items: int, weights: np.ndarray | None, seed: int, epoch: int, length: int | None = None) -> np.ndarray:
    """Indices for one epoch: a permutation, or weighted sampling with replacement when weights are given."""
    rng = np.random.default_rng([seed, epoch, 7919])
    length = n_items if length is None else length
    if weights is None:
        return rng.permutation(n_items)[:length] if length <= n_items else rng.choice(n_items, length)
    p = np.asarray(weights, dtype=np.float64)
    p = p / p.sum()
    return rng.choice(n_items, size=length, replace=True, p=p)


def balance_weights(recs: list[dict], key: str = "site") -> np.ndarray:
    """Each value of `key` (site or source) contributes equally per epoch."""
    vals = [r[key] for r in recs]
    counts = {v: vals.count(v) for v in set(vals)}
    return np.array([1.0 / counts[v] for v in vals], dtype=np.float64)


class FieldCrops(torch.utils.data.Dataset):
    """Item i -> `crops_per_image` crops of the image at order[i]. Objects in crop pixels: [cls, x, y, d, sp, valid]."""

    def __init__(self, reader: CacheReader, rec_idx: list[int], crop: int = 384, input_scale: float = 1.0,
                 scale_jitter: tuple[float, float] = (0.8, 1.25), pos_frac: float = 0.7, crops_per_image: int = 2,
                 max_objs: int = 256, seed: int = 0, jpeg_p: float = 0.0) -> None:
        self.reader, self.rec_idx = reader, list(rec_idx)
        self.crop, self.input_scale, self.scale_jitter = crop, input_scale, scale_jitter
        self.pos_frac, self.cpi, self.max_objs, self.seed, self.jpeg_p = pos_frac, crops_per_image, max_objs, seed, jpeg_p
        self.order = np.arange(len(self.rec_idx))
        self.epoch = 0

    def set_order(self, order: np.ndarray, epoch: int) -> None:
        self.order, self.epoch = np.asarray(order), epoch

    def __len__(self) -> int:
        return len(self.order)

    def _rng(self, pos: int) -> np.random.Generator:
        return np.random.default_rng([self.seed, self.epoch, int(pos), 104729])

    def __getitem__(self, pos: int):
        rec = self.reader.records[self.rec_idx[int(self.order[pos])]]
        rng = self._rng(pos)
        img = self.reader.image(rec)
        h, w = img.shape[:2]
        pil = Image.fromarray(img)
        objs = np.asarray(rec["objs_c"], dtype=np.float32).reshape(-1, 6)
        cm = class_mask(rec)
        crops, tables = [], []
        fov = rec.get("fov_c")
        for _ in range(self.cpi):
            f = self.input_scale * math.exp(rng.uniform(math.log(self.scale_jitter[0]), math.log(self.scale_jitter[1])))
            src = self.crop / f  # crop side in cache pixels
            if len(objs) and rng.random() < self.pos_frac:
                par = np.flatnonzero(objs[:, 0] == CLS_PARASITE)
                pick = rng.choice(par) if len(par) and rng.random() < 0.75 else rng.integers(len(objs))
                cx, cy = objs[pick, 1] + rng.uniform(-0.35, 0.35) * src, objs[pick, 2] + rng.uniform(-0.35, 0.35) * src
            elif fov:
                a, rr = rng.uniform(0, 2 * math.pi), fov[2] * math.sqrt(rng.uniform(0, 1))
                cx, cy = fov[0] + rr * math.cos(a), fov[1] + rr * math.sin(a)
            else:
                cx, cy = rng.uniform(0, w), rng.uniform(0, h)
            x0, y0 = cx - src / 2, cy - src / 2
            canvas = Image.new("RGB", (self.crop, self.crop))
            bx0, by0 = max(0, math.floor(x0)), max(0, math.floor(y0))
            bx1, by1 = min(w, math.ceil(x0 + src)), min(h, math.ceil(y0 + src))
            if bx1 > bx0 and by1 > by0:
                tw, th = max(1, round((bx1 - bx0) * f)), max(1, round((by1 - by0) * f))
                patch = pil.resize((tw, th), Image.Resampling.BILINEAR, box=(bx0, by0, bx1, by1))
                canvas.paste(patch, (round((bx0 - x0) * f), round((by0 - y0) * f)))
            if self.jpeg_p > 0 and rng.random() < self.jpeg_p:
                buf = io.BytesIO()
                canvas.save(buf, format="JPEG", quality=int(rng.integers(35, 90)))
                canvas = Image.open(io.BytesIO(buf.getvalue())).convert("RGB")
            crops.append(np.asarray(canvas, dtype=np.uint8))
            tab = np.zeros((self.max_objs, 6), np.float32)
            if len(objs):
                ox, oy = (objs[:, 1] - x0) * f, (objs[:, 2] - y0) * f
                keep = (ox >= 0) & (ox < self.crop) & (oy >= 0) & (oy < self.crop)
                sel = objs[keep][: self.max_objs]
                n = len(sel)
                tab[:n, 0] = sel[:, 0]
                tab[:n, 1], tab[:n, 2] = ox[keep][:n], oy[keep][:n]
                tab[:n, 3] = np.where(sel[:, 3] > 0, sel[:, 3] * f, -1.0)
                tab[:n, 4] = sel[:, 5]
                tab[:n, 5] = 1.0
            tables.append(tab)
        return np.stack(crops), np.stack(tables), np.tile(np.asarray(cm, np.float32), (self.cpi, 1))


def collate(batch):
    imgs = torch.from_numpy(np.concatenate([b[0] for b in batch]))  # [N, H, W, 3] uint8
    objs = torch.from_numpy(np.concatenate([b[1] for b in batch]))  # [N, K, 6]
    cm = torch.from_numpy(np.concatenate([b[2] for b in batch]))  # [N, 2]
    k = int(objs[..., 5].sum(1).max().item()) if objs.numel() else 0
    objs = objs[:, : max(1, k)]
    return imgs, objs, cm


class OffsetSampler(torch.utils.data.Sampler):
    """Yields positions start..len-1 (used to resume mid-epoch without re-decoding skipped images)."""

    def __init__(self, n: int, start: int = 0) -> None:
        self.n, self.start = n, start

    def __iter__(self):
        return iter(range(self.start, self.n))

    def __len__(self) -> int:
        return max(0, self.n - self.start)
