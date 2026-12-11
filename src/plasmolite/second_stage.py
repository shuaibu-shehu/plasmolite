"""Second-stage verifier on HeatNet candidates.

Stage 1 is the frozen HeatNet of the parent run: it is not retrained and its weights do not change. Every parasite
candidate with a raw stage-1 probability >= `floor` gets a crop of the stage-1 input tensor (same resize and white
balance), which a small CNN (model.Verifier) scores. The final parasite score is a logistic fusion of the two
logits. The verifier's epoch and the fusion weights are chosen on held-out TRAINING groups ("dev"), so validation and
test data stay untouched until the frozen analysis plan runs on the re-scored prediction packs. WBC detections pass
through unchanged. Candidates are labelled with the evaluation's own matching rule (eval/metrics.py).
"""

from __future__ import annotations

import copy
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from plasmolite.data.cache import CLS_PARASITE, CacheReader
from plasmolite.eval.metrics import average_precision, gt_points, match_image
from plasmolite.infer import decode
from plasmolite.model import build_model, count_macs, count_params
from plasmolite.preprocess import QUALITY_FEATURES, field_quality, model_input, resize_for_model
from plasmolite.train.data import lr_at, photometric
from plasmolite.utils import Heartbeat, atomic_torch_save, atomic_write_json, log

DEFAULTS = {
    "floor": 0.10,            # stage-1 raw probability below which a parasite candidate is dropped
    "crop": 48,               # crop side in model-input pixels (64 cache pixels at input scale 0.75)
    "dev_frac": 0.10,         # share of the training leakage groups of each site held out for selection and fusion
    "max_per_field": 160,     # training only: every true positive, then random false positives up to this many
    "epochs": 12,
    "epoch_crops": 400_000,   # crops drawn per epoch (with replacement; each site contributes equally)
    "batch": 512,
    "lr": 2e-3,
    "weight_decay": 1e-4,
    "warmup_steps": 200,
    "fp16": True,
    "shift": 2,               # random translation of the crop in pixels
    "aug": {"color": True, "stain": True, "blur": 0.2, "noise": 0.2},
    "min_fit": 200,           # fewer labelled candidates than this (or one class only): no verifier, stage-1 scores kept
    "workers": 3,
    "seed": 0,
    "radius_min": 8.0,        # matching rule of the frozen analysis plan (eval/analyze.py)
    "radius_frac": 0.5,
}
IDENTITY = {"w_s": 1.0, "w_v": 0.0, "b": 0.0}


def settings(train_cfg: dict, analysis_cfg: dict | None = None) -> dict:
    cfg = {**DEFAULTS, **{k: v for k, v in (train_cfg or {}).items() if k in DEFAULTS}}
    cfg["aug"] = {**DEFAULTS["aug"], **((train_cfg or {}).get("aug") or {})}
    a = analysis_cfg or {}
    if isinstance(a.get("radius_min"), dict) and "par" in a["radius_min"]:
        cfg["radius_min"] = float(a["radius_min"]["par"])
    if "radius_frac" in a:
        cfg["radius_frac"] = float(a["radius_frac"])
    return cfg


def logit(p: float) -> float:
    return math.log(p / (1.0 - p))


# ---------------------------------------------------------------- pure helpers (unit-tested)

def split_dev(recs: list[dict], frac: float, seed: int) -> tuple[list[dict], list[dict]]:
    """Hold out about `frac` of the leakage groups of every site (at least one where a site has two or more groups).
    Groups, never images, are split: no group appears on both sides."""
    by_site: dict[str, dict[str, list[dict]]] = {}
    for r in recs:
        by_site.setdefault(r["site"], {}).setdefault(str(r.get("group") or r["id"]), []).append(r)
    fit, dev = [], []
    for site in sorted(by_site):
        groups = sorted(by_site[site])
        n_dev = min(len(groups) - 1, max(1, round(frac * len(groups)))) if len(groups) > 1 and frac > 0 else 0
        rng = np.random.default_rng([int(seed), 9173, len(groups)])
        pick = set(rng.choice(len(groups), size=n_dev, replace=False).tolist()) if n_dev else set()
        for gi, g in enumerate(groups):
            (dev if gi in pick else fit).extend(by_site[site][g])
    return fit, dev


def extract_crops(x: torch.Tensor, cx, cy, size: int) -> torch.Tensor:
    """x [1, 3, H, W]; centres in pixels of x. Returns [N, 3, size, size] (same dtype and device), zero outside x.
    The crop of centre c covers [round(c) - size // 2, round(c) + size // 2)."""
    half = size // 2
    _, _, h, w = x.shape
    xp = F.pad(x[0], (half, half, half, half))
    ix = torch.as_tensor(np.rint(np.asarray(cx, np.float64)), device=x.device).long().clamp(0, w - 1)
    iy = torch.as_tensor(np.rint(np.asarray(cy, np.float64)), device=x.device).long().clamp(0, h - 1)
    ar = torch.arange(size, device=x.device)
    rows, cols = iy[:, None] + ar[None, :], ix[:, None] + ar[None, :]
    return xp[:, rows[:, :, None], cols[:, None, :]].permute(1, 0, 2, 3)


def fit_fusion(s: np.ndarray, v: np.ndarray, y: np.ndarray, weight: np.ndarray | None = None, l2: float = 1e-3,
               iters: int = 100) -> dict:
    """Logistic regression P(true positive) = sigmoid(w_s * s + w_v * v + b) by Newton steps (float64)."""
    y = np.asarray(y, np.float64)
    if len(y) < 20 or y.min() == y.max():
        return {**IDENTITY, "degenerate": True}
    x = np.stack([np.asarray(s, np.float64), np.asarray(v, np.float64), np.ones(len(y))], 1)
    sw = np.ones(len(y)) if weight is None else np.asarray(weight, np.float64)
    sw = sw / sw.sum()
    w = np.array([0.5, 0.5, 0.0])
    reg = np.diag([l2, l2, 0.0])
    for _ in range(iters):
        p = 1.0 / (1.0 + np.exp(-np.clip(x @ w, -40, 40)))
        g = x.T @ (sw * (p - y)) + reg @ w
        hess = (x * (sw * p * (1 - p))[:, None]).T @ x + reg + 1e-10 * np.eye(3)
        step = np.linalg.solve(hess, g)
        w = w - step
        if np.abs(step).max() < 1e-9:
            break
    if not np.all(np.isfinite(w)):
        return {**IDENTITY, "degenerate": True}
    return {"w_s": float(w[0]), "w_v": float(w[1]), "b": float(w[2])}


def fuse(s: np.ndarray, v: np.ndarray, f: dict) -> np.ndarray:
    return f["w_s"] * np.asarray(s, np.float64) + f["w_v"] * np.asarray(v, np.float64) + f["b"]


def site_mean_ap(scores: np.ndarray, y: np.ndarray, site: np.ndarray, sites: list[str], n_gt: dict) -> float:
    """Mean over sites of the AP of labelled candidates; candidates missed by stage 1 count through n_gt."""
    aps = [average_precision(np.asarray(scores[site == i], np.float64), np.asarray(y[site == i], bool), int(n_gt[s]))[0]
           for i, s in enumerate(sites) if n_gt.get(s, 0) > 0]
    return float(np.mean(aps)) if aps else float("nan")


# ---------------------------------------------------------------- stage 1 on whole fields

def _identity(x):
    return x


class _Fields(torch.utils.data.Dataset):
    def __init__(self, reader: CacheReader, recs: list[dict], input_scale: float, corrupt=None, quality: bool = False):
        self.reader, self.recs, self.input_scale, self.corrupt, self.quality = reader, recs, input_scale, corrupt, quality

    def __len__(self) -> int:
        return len(self.recs)

    def __getitem__(self, i: int):
        rec = self.recs[i]
        img = self.reader.image(rec)
        if self.corrupt is not None:
            img = self.corrupt(img, i)
        q = field_quality(img, rec.get("fov_c")) if self.quality else None
        return i, resize_for_model(img, self.input_scale), img.shape[1], q


def _loader(ds, workers: int):
    return torch.utils.data.DataLoader(ds, batch_size=None, shuffle=False, num_workers=workers, persistent_workers=False,
                                       collate_fn=_identity)


@torch.no_grad()
def _stage1(model, small: np.ndarray, wb: bool, device, use_amp: bool, thresh_logit: float = -4.0):
    """Stage-1 input tensor and detections [N, 6] = (cls, x, y, logit, d, p_pv) in model-input pixels."""
    x, _ = model_input(small, 1.0, wb, device)
    with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
        out = model(x)
    det = decode(out, getattr(model, "stride", 4), thresh_logit)[0]
    return x, det[(det[:, 1] < small.shape[1]) & (det[:, 2] < small.shape[0])]  # drop peaks in the zero padding


@torch.no_grad()
def mine(model, reader: CacheReader, recs: list[dict], cfg: dict, wb: bool, input_scale: float, device,
         cap: int | None, tag: str) -> dict:
    """Stage-1 parasite candidates of the annotated fields in `recs`, with crop (uint8), stage-1 logit and label."""
    recs = [r for r in recs if r.get("annotated") and "parasite" in (r.get("ann_classes") or [])]
    sites = sorted({r["site"] for r in recs})
    n_gt = dict.fromkeys(sites, 0)
    floor, size = logit(float(cfg["floor"])), int(cfg["crop"])
    use_amp = bool(cfg["fp16"]) and torch.device(device).type == "cuda"
    rng = np.random.default_rng([int(cfg["seed"]), 4441])
    crops, s, y, site, n_cand, n_kept = [], [], [], [], 0, 0
    # with a per-field cap the total is bounded: fill one preallocated buffer (untouched pages cost nothing) instead of
    # concatenating several GB at the end, which would briefly double the memory of two runs sharing a session
    buf = torch.zeros((len(recs) * int(cap), 3, size, size), dtype=torch.uint8) if cap and recs else None
    hb = Heartbeat(45, f"cascade:{tag}")
    for n, (i, small, full_w, _) in enumerate(_loader(_Fields(reader, recs, input_scale), int(cfg["workers"]))):
        rec = recs[int(i)]
        x, det = _stage1(model, small, wb, device, use_amp, thresh_logit=floor)
        par = det[det[:, 0] == CLS_PARASITE]
        gxy, gd = gt_points(rec, CLS_PARASITE)
        n_gt[rec["site"]] += len(gxy)
        n_cand += len(par)
        if len(par):
            f = small.shape[1] / full_w
            radius = np.maximum(float(cfg["radius_min"]), float(cfg["radius_frac"]) * np.where(gd > 0, gd, 0))
            tp = match_image(par[:, 1:3] / f, par[:, 3], gxy, radius)
            keep = np.arange(len(par))
            if cap and len(par) > cap:  # every true positive first, then random false positives
                pos, neg = np.flatnonzero(tp), np.flatnonzero(~tp)
                pos = rng.permutation(pos)[:cap]
                keep = np.sort(np.concatenate([pos, rng.permutation(neg)[: max(0, cap - len(pos))]]))
            c = (extract_crops(x, par[keep, 1], par[keep, 2], size) * 255.0).round_().clamp_(0, 255).to(torch.uint8).cpu()
            if buf is not None:
                buf[n_kept:n_kept + len(c)] = c
            else:
                crops.append(c)
            n_kept += len(c)
            s.append(par[keep, 3].astype(np.float32))
            y.append(tp[keep])
            site.append(np.full(len(keep), sites.index(rec["site"]), np.int64))
        hb.beat(lambda n=n, k=n_kept: f"{n + 1}/{len(recs)} fields, {k} candidates kept")
    cat = lambda a, dt: np.concatenate(a).astype(dt) if a else np.zeros(0, dt)  # noqa: E731
    all_crops = buf[:n_kept] if buf is not None else (torch.cat(crops) if crops else
                                                      torch.zeros((0, 3, size, size), dtype=torch.uint8))
    return {"crops": all_crops,
            "s": cat(s, np.float32), "y": cat(y, bool), "site": cat(site, np.int64), "sites": sites, "n_gt": n_gt,
            "n_fields": len(recs), "n_candidates": n_cand}


# ---------------------------------------------------------------- verifier

def _augment(x: torch.Tensor, gen: torch.Generator, cfg: dict) -> torch.Tensor:
    """Random flip and rot90 per sample, one random translation per batch, then photometric and stain jitter."""
    b, size = x.shape[0], x.shape[-1]
    k = torch.randint(0, 4, (b,), generator=gen)
    flip = torch.rand(b, generator=gen) < 0.5
    out = torch.empty_like(x)
    for kk in range(4):
        for ff in (False, True):
            m = ((k == kk) & (flip == ff)).to(x.device)
            if bool(m.any()):
                xi = torch.flip(x[m], dims=(-1,)) if ff else x[m]
                out[m] = torch.rot90(xi, kk, dims=(-2, -1))
    sh = int(cfg.get("shift", 0))
    if sh:
        dx, dy = (int(v) for v in torch.randint(0, 2 * sh + 1, (2,), generator=gen))
        out = F.pad(out, (sh, sh, sh, sh), mode="replicate")[:, :, dy:dy + size, dx:dx + size]
    return photometric(out, gen, cfg["aug"])


@torch.no_grad()
def score(verifier, crops: torch.Tensor, device, use_amp: bool, batch: int = 4096) -> np.ndarray:
    """Verifier logits of uint8 crops [N, 3, S, S]."""
    verifier.eval()
    out = []
    for i in range(0, len(crops), batch):
        x = crops[i:i + batch].to(device).float().div_(255.0)
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
            out.append(verifier(x)["logit"].float().cpu())
    return torch.cat(out).numpy() if out else np.zeros(0, np.float32)


def _site_weight(site: np.ndarray, n_sites: int) -> np.ndarray:
    counts = np.maximum(np.bincount(site, minlength=n_sites), 1)
    return (1.0 / counts)[site]


def train_verifier(model_cfg: dict, cfg: dict, fit: dict, dev: dict, device) -> dict:
    """Train on `fit`, keep the epoch with the best dev site-mean AP, fit the fusion on `dev`."""
    dev_t = torch.device(device)
    seed = int(cfg["seed"])
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed + 23)
    use_amp = bool(cfg["fp16"]) and dev_t.type == "cuda"
    verifier = build_model({**model_cfg, "name": "verifier", "crop": int(cfg["crop"])}).to(dev_t)
    opt = torch.optim.AdamW(verifier.parameters(), lr=float(cfg["lr"]), weight_decay=float(cfg["weight_decay"]))
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    y_fit = torch.from_numpy(fit["y"].astype(np.float32))
    w = torch.from_numpy(_site_weight(fit["site"], len(fit["sites"]))).double()
    batch = int(min(int(cfg["batch"]), len(y_fit)))
    steps = max(1, int(min(int(cfg["epoch_crops"]), 4 * len(y_fit))) // batch)
    total, step = steps * int(cfg["epochs"]), 0
    ap_stage1 = site_mean_ap(dev["s"], dev["y"], dev["site"], dev["sites"], dev["n_gt"])
    best = {"ap": -1.0, "epoch": -1, "state": copy.deepcopy(verifier.state_dict())}
    hist, hb, t0 = [], Heartbeat(45, "cascade:train"), time.time()
    for ep in range(int(cfg["epochs"])):
        verifier.train()
        idx = torch.multinomial(w, steps * batch, replacement=True, generator=gen)
        tot = 0.0
        for b in range(steps):
            bi = idx[b * batch:(b + 1) * batch]
            x = _augment(fit["crops"][bi].to(dev_t, non_blocking=True).float().div_(255.0), gen, cfg)
            t = y_fit[bi].to(dev_t)
            for g in opt.param_groups:
                g["lr"] = lr_at(step, total, float(cfg["lr"]), int(cfg["warmup_steps"]))
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
                z = verifier(x)["logit"]
            loss = F.binary_cross_entropy_with_logits(z.float(), t)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(verifier.parameters(), 10.0)
            scaler.step(opt)
            scaler.update()
            step += 1
            tot += float(loss.detach())
            hb.beat(lambda ep=ep, b=b, tot=tot: f"ep {ep} step {b + 1}/{steps} loss {tot / (b + 1):.4f}")
        ap = site_mean_ap(score(verifier, dev["crops"], dev_t, use_amp), dev["y"], dev["site"], dev["sites"], dev["n_gt"])
        hist.append({"epoch": ep, "loss": tot / steps, "dev_AP_verifier": ap})
        log(f"cascade: epoch {ep} loss {tot / steps:.4f} dev site-mean AP verifier {ap:.4f} (stage 1 alone {ap_stage1:.4f})")
        if ap == ap and ap > best["ap"]:
            best = {"ap": ap, "epoch": ep, "state": copy.deepcopy(verifier.state_dict())}
    verifier.load_state_dict(best["state"])
    v_dev = score(verifier, dev["crops"], dev_t, use_amp)
    fusion = fit_fusion(dev["s"], v_dev, dev["y"], _site_weight(dev["site"], len(dev["sites"])))
    ap_fused = site_mean_ap(fuse(dev["s"], v_dev, fusion), dev["y"], dev["site"], dev["sites"], dev["n_gt"])
    return {"verifier": verifier, "fusion": fusion, "history": hist, "best_epoch": best["epoch"],
            "dev_AP": {"stage1": ap_stage1, "verifier": best["ap"], "fused": ap_fused}, "seconds": time.time() - t0,
            "steps_per_epoch": steps, "batch": batch}


# ---------------------------------------------------------------- run stages (called from pipeline/runs.py)

def train(run: dict, run_dir: Path, parent_dir: Path, reader: CacheReader, train_recs: list[dict], device,
          analysis_cfg: dict | None = None, workers: int | None = None):
    """Mine candidates with the frozen parent, train the verifier, fit the fusion. Returns (status, info)."""
    from plasmolite.train.loop import load_trained

    if not (parent_dir / "best_ema.pt").exists():
        raise RuntimeError(f"parent run {parent_dir.name} has no best_ema.pt: train or attach it first")
    cfg = settings(run["train"], analysis_cfg)
    if workers is not None and "workers" not in run["train"]:
        cfg["workers"] = int(workers)
    wb, scale = bool(run["train"].get("wb", True)), float(run["train"].get("input_scale", 0.75))
    t0 = time.time()
    model = load_trained(parent_dir, device)
    fit_recs, dev_recs = split_dev(train_recs, float(cfg["dev_frac"]), int(cfg["seed"]))
    shared = {str(r.get("group")) for r in fit_recs} & {str(r.get("group")) for r in dev_recs}
    if shared:
        raise RuntimeError(f"leakage: {len(shared)} groups on both sides of the verifier's fit/dev split")
    fit = mine(model, reader, fit_recs, cfg, wb, scale, device, cfg.get("max_per_field"), "fit")
    dev = mine(model, reader, dev_recs, cfg, wb, scale, device, None, "dev")
    model_cfg = {"name": "verifier", "species": False, **{k: v for k, v in (run.get("model") or {}).items()
                                                          if k in ("width",)}, "crop": int(cfg["crop"])}
    info = {"parent": parent_dir.name, "floor": float(cfg["floor"]), "crop": int(cfg["crop"]),
            "fit": {"fields": fit["n_fields"], "candidates": fit["n_candidates"], "kept": int(len(fit["y"])),
                    "true_positives": int(fit["y"].sum()), "n_gt": fit["n_gt"]},
            "dev": {"fields": dev["n_fields"], "candidates": int(len(dev["y"])), "true_positives": int(dev["y"].sum()),
                    "n_gt": dev["n_gt"], "groups": len({str(r.get("group")) for r in dev_recs})},
            "mine_seconds": round(time.time() - t0, 1)}
    usable = (len(fit["y"]) >= int(cfg["min_fit"]) and 0 < fit["y"].sum() < len(fit["y"])
              and len(dev["y"]) >= 20 and 0 < dev["y"].sum() < len(dev["y"]))
    n_ver = count_params(build_model(model_cfg))
    if usable:
        res = train_verifier(model_cfg, cfg, fit, dev, device)
        state, fusion = res["verifier"].state_dict(), res["fusion"]
        info.update(history=res["history"], best_epoch=res["best_epoch"], dev_AP=res["dev_AP"],
                    steps_per_epoch=res["steps_per_epoch"], batch=res["batch"], train_seconds=round(res["seconds"], 1))
    else:  # too few candidates or one class only: keep the stage-1 score (recorded, never silent)
        state, fusion = None, {**IDENTITY, "degenerate": True}
        log("cascade: too few labelled candidates to train a verifier; stage-1 scores are kept")
    info.update(fusion=fusion, degenerate=bool(fusion.get("degenerate")), verifier_params=n_ver,
                verifier_macs_per_crop=count_macs(build_model(model_cfg), (int(cfg["crop"]), int(cfg["crop"]))))
    atomic_torch_save({"state": state, "model_cfg": model_cfg, "fusion": fusion, "floor": float(cfg["floor"]),
                       "crop": int(cfg["crop"]), "parent": parent_dir.name}, run_dir / "verifier.pt")
    atomic_write_json(run_dir / "verifier_train.json", info)
    atomic_write_json(run_dir / "train_summary.json", {
        "epochs": int(cfg["epochs"]), "best_val_score": (info.get("dev_AP") or {}).get("fused"), "skipped_steps": 0,
        "train_hours": (time.time() - t0) / 3600, "params": count_params(model) + n_ver, "verifier_params": n_ver,
        "peak_vram_gb": torch.cuda.max_memory_allocated(device) / 1e9 if torch.device(device).type == "cuda" else 0.0})
    return "done", {"kept": info["fit"]["kept"], "dev_AP": info.get("dev_AP"), "degenerate": info["degenerate"]}


def load(run_dir: Path, parent_dir: Path, device):
    """(frozen stage-1 model, verifier or None, blob with fusion/floor/crop)."""
    from plasmolite.train.loop import load_trained

    blob = torch.load(run_dir / "verifier.pt", map_location="cpu", weights_only=False)
    verifier = None
    if blob.get("state") is not None:
        verifier = build_model(blob["model_cfg"])
        verifier.load_state_dict(blob["state"])
        verifier = verifier.to(device).eval()
    return load_trained(parent_dir, device), verifier, blob


@torch.no_grad()
def predict(model, verifier, blob: dict, reader: CacheReader, recs: list[dict], input_scale: float, wb: bool, device,
            workers: int = 3, fp16: bool = True, corrupt=None) -> dict:
    """Full-field inference with re-scored parasite candidates. Same pack as infer.predict, plus the stage-1
    logit (`s1`) and the verifier logit (`v`) of every kept parasite candidate (NaN for WBC rows)."""
    model.eval()
    floor, size, fu = logit(float(blob["floor"])), int(blob["crop"]), blob["fusion"]
    use_amp = fp16 and torch.device(device).type == "cuda"
    dets: list[np.ndarray] = [np.zeros((0, 6), np.float32)] * len(recs)
    extra: list[np.ndarray] = [np.zeros((0, 2), np.float32)] * len(recs)
    qual = np.zeros((len(recs), len(QUALITY_FEATURES)), np.float32)
    hb = Heartbeat(45, "cascade:predict")
    for n, (i, small, full_w, q) in enumerate(_loader(_Fields(reader, recs, input_scale, corrupt, quality=True), workers)):
        x, det = _stage1(model, small, wb, device, use_amp)
        isp = det[:, 0] == CLS_PARASITE
        keep = ~isp | (det[:, 3] >= floor)
        det, isp = det[keep], isp[keep]
        sv = np.full((len(det), 2), np.nan, np.float32)
        if isp.any():
            s = det[isp, 3].astype(np.float64)
            v = np.zeros(len(s))
            if verifier is not None:
                c = (extract_crops(x, det[isp, 1], det[isp, 2], size) * 255.0).round_().clamp_(0, 255).div_(255.0)
                with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
                    v = verifier(c)["logit"].float().cpu().numpy().astype(np.float64)
            det[isp, 3] = fuse(s, v, fu).astype(np.float32)
            sv[isp, 0], sv[isp, 1] = s, v
        f = small.shape[1] / full_w
        det[:, 1:3] /= f
        det[:, 4] /= f
        dets[int(i)], extra[int(i)], qual[int(i)] = det, sv, q
        hb.beat(lambda n=n: f"{n + 1}/{len(recs)} fields")
    ptr = np.zeros(len(recs) + 1, np.int64)
    ptr[1:] = np.cumsum([len(d) for d in dets])
    flat = np.concatenate(dets) if ptr[-1] else np.zeros((0, 6), np.float32)
    sv = np.concatenate(extra) if ptr[-1] else np.zeros((0, 2), np.float32)
    return {"ids": np.asarray([r["id"] for r in recs]), "ptr": ptr, "det": flat, "quality": qual,
            "input_scale": np.float32(input_scale), "s1": sv[:, 0].copy(), "v": sv[:, 1].copy()}
