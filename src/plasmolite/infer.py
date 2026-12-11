"""Inference: decoding of network outputs into detections, and prediction over cached fields."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from plasmolite.data.cache import CacheReader
from plasmolite.preprocess import QUALITY_FEATURES, field_quality, model_input, resize_for_model
from plasmolite.utils import Heartbeat

# ======================================================================
# Peak decoding of HeatNet outputs (3x3 max-pool NMS on logits; sigmoid is monotonic so peaks are identical).
# ======================================================================

@torch.no_grad()
def decode(out: dict[str, torch.Tensor], stride: int, thresh_logit: float = -4.0, topk: int = 3000,
           nms_kernel: int = 3) -> list[np.ndarray]:
    """Return per-image float32 arrays [N, 6] = (cls, x, y, logit, d, p_pv) in model-input pixels."""
    heat = torch.as_tensor(out["heat"]).float()
    _, _, h, w = heat.shape
    # raster-order tie-break (< 1e-6 in total) makes plateau maxima unique; scores below use the untouched logits
    tb = torch.arange(h * w, device=heat.device, dtype=torch.float32).view(1, 1, h, w) * (1e-6 / (h * w))
    ht = heat + tb
    hmax = F.max_pool2d(ht, nms_kernel, 1, nms_kernel // 2)
    peaks = (ht == hmax) & (heat > thresh_logit)
    res = []
    for b in range(heat.shape[0]):
        c, yy, xx = torch.nonzero(peaks[b], as_tuple=True)
        s = heat[b, c, yy, xx]
        if s.numel() > topk:
            s, order = torch.topk(s, topk)
            c, yy, xx = c[order], yy[order], xx[order]
        off, logd = torch.as_tensor(out["off"]), torch.as_tensor(out["logd"])
        ox = off[b, 0, yy, xx].float()
        oy = off[b, 1, yy, xx].float()
        d = torch.exp(logd[b, 0, yy, xx].float().clamp(-4, 6)) * stride
        if out.get("species") is not None:
            p_pv = torch.softmax(torch.as_tensor(out["species"])[b, :, yy, xx].float(), dim=0)[1]
        else:
            p_pv = torch.full_like(s, float("nan"))
        det = torch.stack([c.float(), (xx.float() + ox) * stride, (yy.float() + oy) * stride, s, d, p_pv], dim=1)
        res.append(det.cpu().numpy().astype(np.float32))
    return res


# ======================================================================
# Full-field inference over cached records -> a compact prediction pack saved as .npz.
#
# The pack stores raw peak logits (pre-calibration) for every detection above a low floor, so all calibration,
# thresholding, slide aggregation and statistics can be redone on CPU without the GPU (and without touching the model).
# ======================================================================

def _identity(x):
    return x


class _FieldDS(torch.utils.data.Dataset):
    def __init__(self, reader: CacheReader, recs: list[dict], input_scale: float, corrupt=None) -> None:
        self.reader, self.recs, self.input_scale, self.corrupt = reader, recs, input_scale, corrupt

    def __len__(self) -> int:
        return len(self.recs)

    def __getitem__(self, i: int):
        rec = self.recs[i]
        img = self.reader.image(rec)
        if self.corrupt is not None:
            img = self.corrupt(img, i)
        q = field_quality(img, rec.get("fov_c"))
        return i, resize_for_model(img, self.input_scale), img.shape[1], q


@torch.no_grad()
def predict(model: torch.nn.Module, reader: CacheReader, recs: list[dict], input_scale: float, wb: bool,
            device: str | torch.device, thresh_logit: float = -4.0, workers: int = 3, fp16: bool = True,
            corrupt=None) -> dict:
    model.eval()
    ds = _FieldDS(reader, recs, input_scale, corrupt)
    dl = torch.utils.data.DataLoader(ds, batch_size=None, shuffle=False, num_workers=workers,
                                     persistent_workers=False, collate_fn=_identity)
    dets: list[np.ndarray] = [np.zeros((0, 6), np.float32)] * len(recs)
    qual = np.zeros((len(recs), len(QUALITY_FEATURES)), np.float32)
    hb = Heartbeat(45, "predict")
    use_amp = fp16 and torch.device(device).type == "cuda"
    stride = getattr(model, "stride", 4)
    for n, (i, small, full_w, q) in enumerate(dl):
        x, _ = model_input(small, 1.0, wb, device)
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
            out = model(x)
        det = decode(out, stride, thresh_logit)[0]
        f = small.shape[1] / full_w
        h_lim, w_lim = small.shape[0], small.shape[1]
        det = det[(det[:, 1] < w_lim) & (det[:, 2] < h_lim)]  # drop peaks in the zero padding
        det[:, 1:3] /= f
        det[:, 4] /= f
        dets[int(i)] = det
        qual[int(i)] = q
        hb.beat(lambda n=n: f"{n + 1}/{len(recs)} fields")
    ptr = np.zeros(len(recs) + 1, np.int64)
    ptr[1:] = np.cumsum([len(d) for d in dets])
    flat = np.concatenate(dets) if ptr[-1] else np.zeros((0, 6), np.float32)
    return {"ids": np.asarray([r["id"] for r in recs]), "ptr": ptr, "det": flat, "quality": qual,
            "input_scale": np.float32(input_scale)}


def save_pack(path: str | Path, pack: dict) -> None:
    import io

    from plasmolite.utils import atomic_write_bytes

    buf = io.BytesIO()
    np.savez_compressed(buf, **pack)
    atomic_write_bytes(path, buf.getvalue())


def load_pack(path: str | Path) -> dict:
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def pack_dets(pack: dict, i: int) -> np.ndarray:
    return pack["det"][pack["ptr"][i] : pack["ptr"][i + 1]]


__all__ = ["predict", "save_pack", "load_pack", "pack_dets", "model_input"]
