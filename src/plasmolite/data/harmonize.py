"""Harmonisation shared by data preparation and the on-device pipeline.

1. EXIF orientation: pixels are always kept in the RAW stored frame (never auto-rotated). Labels drawn in the
   EXIF-rotated "display" frame (e.g. browser-based annotation tools) are mapped back to raw.
2. Label frame: documented per source where known (Ghana labels are in the display frame). For "auto" sources the
   frame is the one that puts the labels inside the microscope field of view (label-free geometry); a stain score is
   only logged. `frame_qc` fails data preparation when labels of any source or device fall outside the field.
3. Field of view (FOV): phone-over-eyepiece photos show a bright circular field on a dark surround. A robust circle
   fit gives a label-free physical scale proxy (FOV diameter ~ eyepiece field number / objective magnification).
4. Scale: every field is resampled so the FOV diameter equals `target_fov_px`, which makes parasite size roughly
   constant across phones and sites without using labels (deployable on a phone).
5. Inferred leakage groups for datasets without slide ids: device + capture day (coarsest defensible grouping).
"""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

from plasmolite.data.cache import SHAPE_BOX

TAG_ORIENTATION, TAG_MAKE, TAG_MODEL, TAG_DATETIME = 274, 271, 272, 306
TAG_EXIF_IFD, TAG_DATETIME_ORIGINAL = 0x8769, 36867


# --------------------------------------------------------------------------------------------------- EXIF
def read_header(path: str | Path) -> dict:
    with Image.open(path) as im:
        w, h = im.size
        try:
            ex = im.getexif()
        except Exception:  # noqa: BLE001 - corrupt EXIF must not stop the pipeline
            ex = {}
        orient = int(ex.get(TAG_ORIENTATION, 1) or 1) if ex else 1
        dt = None
        if ex:
            try:
                dt = ex.get_ifd(TAG_EXIF_IFD).get(TAG_DATETIME_ORIGINAL)
            except Exception:  # noqa: BLE001
                dt = None
            dt = dt or ex.get(TAG_DATETIME)
        make = str(ex.get(TAG_MAKE, "") or "").strip().strip("\x00") if ex else ""
        model = str(ex.get(TAG_MODEL, "") or "").strip().strip("\x00") if ex else ""
        return {
            "raw_w": int(w),
            "raw_h": int(h),
            "orientation": orient if orient in range(1, 9) else 1,
            "make": " ".join(make.split()),
            "model": " ".join(model.split()),
            "datetime": str(dt).strip().strip("\x00") if dt else None,
            "format": im.format,
        }


def display_dims(w: float, h: float, o: int) -> tuple[float, float]:
    return (h, w) if o in (5, 6, 7, 8) else (w, h)


def raw_to_display(x, y, w: float, h: float, o: int):
    """Map continuous raw-frame coordinates to the EXIF display frame (PIL exif_transpose semantics)."""
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if o == 2:
        return w - x, y
    if o == 3:
        return w - x, h - y
    if o == 4:
        return x, h - y
    if o == 5:
        return y, x
    if o == 6:
        return h - y, x
    if o == 7:
        return h - y, w - x
    if o == 8:
        return y, w - x
    return x, y


def display_to_raw(xd, yd, w: float, h: float, o: int):
    """Inverse of raw_to_display (w, h are the RAW dimensions)."""
    xd = np.asarray(xd, dtype=np.float64)
    yd = np.asarray(yd, dtype=np.float64)
    if o == 2:
        return w - xd, yd
    if o == 3:
        return w - xd, h - yd
    if o == 4:
        return xd, h - yd
    if o == 5:
        return yd, xd
    if o == 6:
        return yd, h - xd
    if o == 7:
        return w - yd, h - xd
    if o == 8:
        return w - yd, xd
    return xd, yd


# --------------------------------------------------------------------------------------------------- pixels
def load_small(path: str | Path, max_side: int = 768) -> tuple[np.ndarray, float]:
    """Load the RAW-frame image downscaled so its longest side is <= max_side. Returns (rgb uint8, small/raw)."""
    with Image.open(path) as im:
        w, h = im.size
        if im.format == "JPEG":
            k = max(1, min(8, int(max(w, h) / max_side)))
            if k > 1:
                im.draft("RGB", (max(1, w // k), max(1, h // k)))
        im = im.convert("RGB")
        s = max_side / max(im.size)
        if s < 1:
            im = im.resize((max(1, round(im.size[0] * s)), max(1, round(im.size[1] * s))), Image.Resampling.BOX)
        arr = np.asarray(im, dtype=np.uint8)
    return arr, arr.shape[1] / w


def _otsu(values: np.ndarray) -> float:
    hist, edges = np.histogram(values, bins=256, range=(0, 256))
    p = hist.astype(np.float64) / max(1, hist.sum())
    omega = np.cumsum(p)
    mu = np.cumsum(p * np.arange(256))
    mu_t = mu[-1]
    denom = omega * (1 - omega)
    with np.errstate(divide="ignore", invalid="ignore"):
        sigma_b = np.where(denom > 0, (mu_t * omega - mu) ** 2 / denom, 0)
    return float(np.argmax(sigma_b))


def fit_circle(xs: np.ndarray, ys: np.ndarray) -> tuple[float, float, float]:
    """Algebraic (Kasa) least-squares circle fit."""
    a = np.stack([xs, ys, np.ones_like(xs)], axis=1)
    b = -(xs**2 + ys**2)
    (d, e, f), *_ = np.linalg.lstsq(a, b, rcond=None)
    cx, cy = -d / 2, -e / 2
    r2 = cx**2 + cy**2 - f
    return float(cx), float(cy), float(math.sqrt(max(r2, 0.0)))


def _boundary_fit(mask: np.ndarray) -> dict | None:
    """Robust circle fit to the bright-region boundary where it meets the dark surround (image edges excluded).

    Returns cx, cy, r, rms, n_pts, keep_frac and the angular coverage (degrees) of the kept boundary points."""
    h, w = mask.shape
    pts_x, pts_y = [], []
    for y in np.where(mask.any(axis=1))[0]:
        xs = np.flatnonzero(mask[y])
        for x in (xs[0], xs[-1]):
            if 0 < x < w - 1:
                pts_x.append(x + 0.5)
                pts_y.append(y + 0.5)
    for x in np.where(mask.any(axis=0))[0]:
        ys = np.flatnonzero(mask[:, x])
        for y in (ys[0], ys[-1]):
            if 0 < y < h - 1:
                pts_x.append(x + 0.5)
                pts_y.append(y + 0.5)
    if len(pts_x) < 20:
        return None
    xs, ys = np.asarray(pts_x), np.asarray(pts_y)
    keep = np.ones(len(xs), dtype=bool)
    cx = cy = r = 0.0
    for _ in range(3):
        cx, cy, r = fit_circle(xs[keep], ys[keep])
        res = np.abs(np.hypot(xs - cx, ys - cy) - r)
        mad = np.median(res[keep]) + 1e-6
        new_keep = res <= max(2.0, 3.0 * 1.4826 * mad)
        if new_keep.sum() < 20 or (new_keep == keep).all():
            keep = new_keep if new_keep.sum() >= 20 else keep
            break
        keep = new_keep
    res = np.abs(np.hypot(xs[keep] - cx, ys[keep] - cy) - r)
    ang = np.sort(np.degrees(np.arctan2(ys[keep] - cy, xs[keep] - cx)) % 360.0)
    gaps = np.diff(np.concatenate([ang, ang[:1] + 360.0]))
    return {"cx": cx, "cy": cy, "r": r, "rms": float(np.sqrt(np.mean(res**2))), "n_pts": int(keep.sum()),
            "keep_frac": float(keep.mean()), "coverage_deg": float(360.0 - gaps.max())}


def centred_circle_diameter(w: int, h: int, outside_frac: float) -> float:
    """Diameter of a circle centred in a w x h frame that leaves `outside_frac` of the frame outside it.

    Used when only dark frame corners are visible (zoomed captures): returns the frame diagonal when nothing is dark
    (a lower bound: the circle is at least that large)."""
    diag = math.hypot(w, h)
    if outside_frac <= 1e-4:
        return diag
    gy, gx = np.mgrid[0:64, 0:64].astype(np.float64)
    dx, dy = (gx + 0.5) / 64 * w - w / 2, (gy + 0.5) / 64 * h - h / 2
    rr = np.hypot(dx, dy)
    lo, hi = 0.0, diag / 2
    for _ in range(40):
        mid = (lo + hi) / 2
        if float((rr > mid).mean()) > outside_frac:
            lo = mid
        else:
            hi = mid
    return 2.0 * hi


def estimate_fov(rgb: np.ndarray, min_dark_frac: float = 0.03) -> dict:
    """Estimate the eyepiece field-of-view circle on a (small) RGB image, label-free (also runs on the phone).

    1. Otsu split, full/partial boundary fit (unchanged primary path).
    2. If that fails: near-black surround mask (robust to illumination gradients inside the field), arc fit accepted
       only with low residual and >= 60 degrees of arc coverage.
    3. If no usable arc: when the near-black pixels sit in the frame corners (zoomed capture, FOV >= frame), the
       centred-circle diameter that leaves exactly that corner area dark ("corner_d"; frame diagonal if none).
    Coordinates are in the given image's pixels. `ok` is True only for accepted circle fits (methods 1-2)."""
    h, w = rgb.shape[:2]
    lum = rgb[..., 0] * 0.299 + rgb[..., 1] * 0.587 + rgb[..., 2] * 0.114
    t = _otsu(lum)
    mask = lum > t
    dark_frac = 1.0 - float(mask.mean())
    out = {"ok": False, "cx": w / 2, "cy": h / 2, "r": 0.5 * math.hypot(w, h), "dark_frac": dark_frac, "rms": None,
           "method": None}
    fit = _boundary_fit(mask) if dark_frac >= min_dark_frac and t >= 8 else None
    if fit is not None:
        out.update({k: fit[k] for k in ("cx", "cy", "r", "rms", "n_pts")})
        if 0.15 * min(w, h) < fit["r"] < 1.5 * max(w, h) and fit["rms"] < 0.03 * fit["r"] and fit["keep_frac"] > 0.5:
            out.update({"ok": True, "method": "otsu"})
            return out
    # 2. near-black surround (the eyepiece field stop), robust to vignetting and stain gradients inside the field
    t_vd = 0.35 * float(np.percentile(lum, 95))
    vd = lum < t_vd
    vd_frac = float(vd.mean())
    out["vdark_frac"] = vd_frac
    if vd_frac >= 0.002:
        fit2 = _boundary_fit(~vd)
        if fit2 is not None:
            out["arc"] = {k: round(v, 3) for k, v in fit2.items()}
            if (0.3 * min(w, h) < fit2["r"] < 0.75 * math.hypot(w, h) and fit2["rms"] < 0.02 * fit2["r"]
                    and fit2["keep_frac"] > 0.6 and fit2["coverage_deg"] >= 60.0):
                out.update({k: fit2[k] for k in ("cx", "cy", "r", "rms", "n_pts")})
                out.update({"ok": True, "method": "arc"})
                return out
    # 3. zoomed capture: only corners (or nothing) dark -> centred circle implied by the dark corner area
    yy, xx = np.mgrid[0:h, 0:w]
    rr = np.hypot(xx + 0.5 - w / 2, yy + 0.5 - h / 2)
    corner_share = float((vd & (rr > 0.8 * 0.5 * math.hypot(w, h))).sum() / max(1, vd.sum())) if vd.any() else 1.0
    if vd_frac < 0.12 and corner_share > 0.7:
        out["corner_d"] = centred_circle_diameter(w, h, vd_frac)
        out["reason"] = "corner_estimate" if vd_frac > 1e-4 else "no_dark_surround(diag_lower_bound)"
    else:
        out["reason"] = "poor_fit" if fit is not None else ("no_dark_surround" if dark_frac < min_dark_frac or t < 8
                                                            else "too_few_boundary_points")
    return out


def _local_max3(a: np.ndarray) -> np.ndarray:
    p = np.pad(a, 1, mode="edge")
    stack = [p[i : i + a.shape[0], j : j + a.shape[1]] for i in range(3) for j in range(3)]
    return np.max(stack, axis=0)


def frame_score(rgb_small: np.ndarray, xs_small: np.ndarray, ys_small: np.ndarray) -> float:
    """Mean stain (255 - green) at label centres minus the field median. Higher = labels sit on stained objects."""
    h, w = rgb_small.shape[:2]
    if len(xs_small) == 0:
        return float("nan")
    inside = (xs_small >= 0) & (xs_small < w) & (ys_small >= 0) & (ys_small < h)
    if inside.mean() < 0.5:
        return float("-inf")
    stain = 255.0 - rgb_small[..., 1].astype(np.float32)
    smax = _local_max3(stain)
    xi = np.clip(xs_small[inside].astype(int), 0, w - 1)
    yi = np.clip(ys_small[inside].astype(int), 0, h - 1)
    lum = rgb_small.mean(axis=2)
    bright = lum > np.percentile(lum, 30)  # ignore the dark surround when computing the background level
    base = float(np.median(stain[bright])) if bright.any() else float(np.median(stain))
    return float(smax[yi, xi].mean() - base) * float(inside.mean())


# --------------------------------------------------------------------------------------------------- labels
def labels_to_raw(rec: dict, hdr: dict, frame: str) -> list[list]:
    """Return objects in RAW-frame absolute pixels for the given label frame hypothesis."""
    w, h, o = hdr["raw_w"], hdr["raw_h"], hdr["orientation"]
    if frame == "raw":
        fw, fh = w, h
    else:
        fw, fh = display_dims(w, h, o)
    out = []
    norm_wh = rec.get("norm_wh") or [None] * len(rec["objs"])
    for obj, wh in zip(rec["objs"], norm_wh):
        cls, x, y, d, shape, sp = obj
        if rec["coord_mode"] == "norm":
            x, y = x * fw, y * fh
            if wh is not None:
                d = (wh[0] * fw + wh[1] * fh) / 2.0
        if frame == "display":
            xr, yr = display_to_raw(x, y, w, h, o)
            x, y = float(xr), float(yr)
        out.append([int(cls), float(x), float(y), float(d), int(shape), int(sp)])
    return out


FOV_MARGIN = 1.03  # labels at the field edge may sit slightly outside the fitted circle
CONTAINMENT_MARGIN = 0.05  # minimum difference in inside-FOV share for a frame decision from geometry


def inside_fov_share(xs: np.ndarray, ys: np.ndarray, fov: dict | None, margin: float = FOV_MARGIN) -> float:
    """Share of points inside the fitted field-of-view circle (NaN without an accepted fit or without points).

    Annotators can only label what the microscope shows, so correctly framed labels lie inside the field. This is a
    label-free check of label geometry (no model, no stain assumption)."""
    if not fov or not fov.get("ok") or len(xs) == 0:
        return float("nan")
    return float((np.hypot(np.asarray(xs) - fov["cx"], np.asarray(ys) - fov["cy"]) <= fov["r"] * margin).mean())


def decide_frame(rec: dict, hdr: dict, rgb_small: np.ndarray, f_small: float,
                 fov_small: dict | None = None) -> tuple[str, dict]:
    """Choose the label frame.

    Identity orientation -> raw. A documented frame is kept. Otherwise ("auto") the frame that puts clearly more
    labels inside the field of view wins; undecided images take the device majority (resolve_ambiguous_frames), and
    the display frame by default because annotation tools draw on the EXIF-rotated image. The stain score and the
    inside-FOV share of every candidate are logged for the audit in all cases."""
    o = hdr["orientation"]
    if not rec["objs"]:
        return ("raw" if rec["label_frame"] == "auto" or o == 1 else rec["label_frame"]), {"reason": "no_objects"}
    scores, inside = {}, {}
    for fr in (["raw"] if o == 1 else ["raw", "display"]):
        objs = labels_to_raw(rec, hdr, fr)
        xs = np.array([ob[1] for ob in objs]) * f_small
        ys = np.array([ob[2] for ob in objs]) * f_small
        scores[fr] = frame_score(rgb_small, xs, ys)
        inside[fr] = inside_fov_share(xs, ys, fov_small)
    info = {"scores": scores, "inside_fov": inside}
    if o == 1:
        return "raw", {**info, "reason": "identity_orientation"}
    if rec["label_frame"] in ("raw", "display"):
        return rec["label_frame"], {**info, "reason": "documented"}
    a, b = inside["raw"], inside["display"]
    if math.isfinite(a) and math.isfinite(b) and abs(a - b) >= CONTAINMENT_MARGIN:
        return ("display" if b > a else "raw"), {**info, "reason": "fov_containment"}
    return "display", {**info, "reason": "ambiguous"}


def resolve_ambiguous_frames(recs: list[dict]) -> int:
    """Undecided images take the majority geometry-decided frame of the same source + device + orientation."""
    votes: dict[tuple, Counter] = defaultdict(Counter)
    for r in recs:
        info = r.get("frame_info", {})
        if info.get("reason") == "fov_containment":
            votes[(r["source"], r.get("model"), r.get("orientation"))][r["frame"]] += 1
    changed = 0
    for r in recs:
        info = r.get("frame_info", {})
        if info.get("reason") == "ambiguous":
            v = votes.get((r["source"], r.get("model"), r.get("orientation")))
            if v:
                fr = v.most_common(1)[0][0]
                if fr != r["frame"]:
                    r["frame"] = fr
                    changed += 1
                info["reason"] = "device_majority"
    return changed


def frame_qc(recs: list[dict], min_inside: float = 0.95, min_labels: int = 200) -> dict:
    """Label-geometry QC on finalised records (`objs_raw`, `fov` in raw pixels).

    Reports the share of labels inside the fitted field of view per source, per source/device/orientation and per
    leakage group, and lists violations:
      - a source or a source/device/orientation cell with >= min_labels labels and an inside share < min_inside;
      - a source/device/orientation cell (EXIF-rotated) whose images use more than one label frame: an annotation
        tool exports one frame, so a mix means the frame was guessed wrongly for some images.
    The caller decides whether violations stop data preparation."""
    acc: dict[tuple, list[int]] = defaultdict(lambda: [0, 0, 0])  # key -> [labels, inside, images]
    frames: dict[tuple, Counter] = defaultdict(Counter)
    for r in recs:
        objs = r.get("objs_raw") or []
        cell = (r["source"], r.get("model") or "", int(r.get("orientation") or 1))
        if objs and cell[2] != 1:
            frames[cell][r.get("frame")] += 1
        fov = r.get("fov") or {}
        if not objs or not fov.get("ok"):
            continue
        xs, ys = np.array([o[1] for o in objs]), np.array([o[2] for o in objs])
        n_in = int((np.hypot(xs - fov["cx"], ys - fov["cy"]) <= fov["r"] * FOV_MARGIN).sum())
        for key in (("source", r["source"]), ("cell", *cell), ("group", r["source"], r["group"])):
            a = acc[key]
            a[0] += len(objs)
            a[1] += n_in
            a[2] += 1

    def row(key: tuple) -> dict:
        n, k, m = acc[key]
        return {"labels": n, "images": m, "inside": round(k / n, 4) if n else None}

    out = {"min_inside": min_inside, "min_labels": min_labels,
           "sources": {k[1]: row(k) for k in sorted(acc) if k[0] == "source"},
           "cells": {"|".join(map(str, k[1:])): {**row(k), "frames": dict(frames.get(k[1:], {}))}
                     for k in sorted(acc, key=str) if k[0] == "cell"},
           "groups": {f"{k[1]}|{k[2]}": row(k) for k in sorted(acc, key=str) if k[0] == "group"},
           "violations": []}
    for kind in ("sources", "cells"):
        for name, v in out[kind].items():
            if v["labels"] >= min_labels and v["inside"] is not None and v["inside"] < min_inside:
                out["violations"].append(f"{kind[:-1]} {name}: only {v['inside']:.1%} of {v['labels']} labels lie "
                                         f"inside the field of view (< {min_inside:.0%})")
    for cell, c in sorted(frames.items(), key=str):
        if len(c) > 1:
            out["violations"].append(f"cell {'|'.join(map(str, cell))}: mixed label frames {dict(c)}")
    return out


# --------------------------------------------------------------------------------------------------- groups
def infer_groups(recs: list[dict], mode: str = "device_day") -> None:
    """Assign leakage groups to records whose group is pending (no slide ids in the public release).
    device_day: <site>:<camera model>:<capture date>; images without a date fall back to the camera model."""
    for r in recs:
        if not str(r["group"]).endswith(":pending"):
            continue
        model = (r.get("model") or "unknown").replace(" ", "_")
        dt = r.get("datetime") or ""
        day = dt[:10].replace(":", "-") if len(dt) >= 10 else "nodate"
        if mode == "device":
            r["group"] = f"{r['site'].lower()}:{model}"
        else:
            r["group"] = f"{r['site'].lower()}:{model}:{day}"
        r["group_kind"] = "device_day" if mode != "device" else "device"


# --------------------------------------------------------------------------------------------------- scale
def scale_for(rec: dict, target_fov_px: float, fallback_fov_d: float | None) -> tuple[float, str]:
    """Label-free scale (cache px per raw px) so that the FOV diameter becomes target_fov_px.

    Order: fitted circle -> centred circle implied by dark corners of a zoomed capture (frame diagonal if none)
    -> median fitted FOV of the same source/device/resolution -> 0.9 x short side (last resort, flagged)."""
    fov = rec.get("fov") or {}
    if fov.get("ok"):
        return target_fov_px / (2.0 * fov["r"]), "fov" if fov.get("method") in (None, "otsu") else f"fov_{fov['method']}"
    if fov.get("corner_d"):
        return target_fov_px / fov["corner_d"], "fov_corner"
    if fallback_fov_d:
        return target_fov_px / fallback_fov_d, "device_median_fov"
    return target_fov_px / (0.9 * min(rec["raw_w"], rec["raw_h"])), "default"


def device_fov_medians(recs: list[dict]) -> dict[tuple, float]:
    acc: dict[tuple, list[float]] = defaultdict(list)
    for r in recs:
        fov = r.get("fov") or {}
        if fov.get("ok"):
            acc[(r["source"], r.get("model"), r["raw_w"], r["raw_h"])].append(2.0 * fov["r"])
    return {k: float(np.median(v)) for k, v in acc.items() if v}


def crop_box(rec: dict, margin: float = 0.02) -> tuple[int, int, int, int]:
    """FOV bounding box in raw pixels (full image when the FOV is unknown)."""
    w, h = rec["raw_w"], rec["raw_h"]
    fov = rec.get("fov") or {}
    if not fov.get("ok"):
        return 0, 0, w, h
    r = fov["r"] * (1 + margin)
    x0, y0 = max(0, int(math.floor(fov["cx"] - r))), max(0, int(math.floor(fov["cy"] - r)))
    x1, y1 = min(w, int(math.ceil(fov["cx"] + r))), min(h, int(math.ceil(fov["cy"] + r)))
    if x1 - x0 < 32 or y1 - y0 < 32:
        return 0, 0, w, h
    return x0, y0, x1, y1


def default_diameters(recs: list[dict]) -> dict[int, float]:
    """Median diameter per class (raw px) from circle/box annotations; used for point-only labels."""
    acc: dict[int, list[float]] = defaultdict(list)
    for r in recs:
        for o in r.get("objs_raw", []):
            if o[3] > 0:
                acc[o[0]].append(o[3])
    return {k: float(np.median(v)) for k, v in acc.items() if v}


def analyse_image(rec: dict, small_side: int = 768) -> dict:
    """Pass-1 analysis of one image (header, frame, FOV). Pure function of the file -> picklable result."""
    hdr = read_header(rec["path"])
    rgb, f_small = load_small(rec["path"], small_side)
    fov = estimate_fov(rgb)  # before the frame decision: label geometry is judged against the field of view
    frame, info = decide_frame(rec, hdr, rgb, f_small, fov)
    inv = 1.0 / f_small
    fov_raw = {
        "ok": fov["ok"],
        "cx": fov["cx"] * inv,
        "cy": fov["cy"] * inv,
        "r": fov["r"] * inv,
        "rms": None if fov["rms"] is None else fov["rms"] * inv,
        "dark_frac": fov["dark_frac"],
        "reason": fov.get("reason"),
        "method": fov.get("method"),
        "corner_d": None if fov.get("corner_d") is None else fov["corner_d"] * inv,
    }
    out = dict(hdr)
    out.update({"frame": frame, "frame_info": info, "fov": fov_raw})
    return out


def finalize_objects(rec: dict) -> None:
    """Resolve labels to raw-frame pixels after the frame decision (stored as objs_raw)."""
    hdr = {"raw_w": rec["raw_w"], "raw_h": rec["raw_h"], "orientation": rec["orientation"]}
    objs = labels_to_raw(rec, hdr, rec["frame"])
    w, h = rec["raw_w"], rec["raw_h"]
    kept = []
    for o in objs:
        if -2 <= o[1] <= w + 2 and -2 <= o[2] <= h + 2:
            o[1] = float(min(max(o[1], 0.0), w - 1e-3))
            o[2] = float(min(max(o[2], 0.0), h - 1e-3))
            kept.append(o)
        else:
            rec.setdefault("dropped", []).append({"obj": o, "reason": "outside image after frame mapping"})
    rec["objs_raw"] = kept
    if rec["coord_mode"] == "norm":
        for o in rec["objs_raw"]:
            if o[4] != SHAPE_BOX:
                o[4] = SHAPE_BOX
