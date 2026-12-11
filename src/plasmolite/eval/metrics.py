"""Metrics: statistics with confidence intervals, detection matching and AP, and paired model comparisons."""

from __future__ import annotations

import math
from collections.abc import Callable

import numpy as np

from plasmolite.data.cache import CLS_PARASITE, CLS_WBC
from plasmolite.infer import pack_dets

# ======================================================================
# Statistics: cluster bootstrap, Wilson intervals, calibration error, agreement, risk-coverage (numpy only).
# ======================================================================

def wilson_ci(k: int, n: int, z: float = 1.959964) -> tuple[float, float, float]:
    if n == 0:
        return float("nan"), float("nan"), float("nan")
    p = k / n
    den = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return p, max(0.0, centre - half), min(1.0, centre + half)


def cluster_bootstrap(clusters: np.ndarray, stat: Callable[[np.ndarray], float], n_boot: int = 2000,
                      seed: int = 0, alpha: float = 0.05) -> dict:
    """Percentile CI for stat(unit_indices), resampling whole clusters (patients/slides/sessions) with replacement."""
    clusters = np.asarray(clusters)
    uniq, inv = np.unique(clusters, return_inverse=True)
    members = [np.flatnonzero(inv == g) for g in range(len(uniq))]
    point = float(stat(np.arange(len(clusters))))
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n_boot):
        pick = rng.integers(0, len(uniq), len(uniq))
        idx = np.concatenate([members[g] for g in pick]) if len(pick) else np.zeros(0, int)
        v = stat(idx)
        if v == v:  # skip NaN resamples (e.g. no positives drawn)
            vals.append(v)
    if not vals:
        return {"point": point, "lo": float("nan"), "hi": float("nan"), "n_boot": 0, "n_clusters": len(uniq)}
    lo, hi = np.quantile(vals, [alpha / 2, 1 - alpha / 2])
    return {"point": point, "lo": float(lo), "hi": float(hi), "n_boot": len(vals), "n_clusters": int(len(uniq))}


def sens_spec(pred: np.ndarray, truth: np.ndarray) -> dict:
    pred, truth = np.asarray(pred, bool), np.asarray(truth, bool)
    tp, fn = int((pred & truth).sum()), int((~pred & truth).sum())
    tn, fp = int((~pred & ~truth).sum()), int((pred & ~truth).sum())
    s = wilson_ci(tp, tp + fn)
    c = wilson_ci(tn, tn + fp)
    return {"TP": tp, "FN": fn, "TN": tn, "FP": fp, "sensitivity": s[0], "sens_wilson": [s[1], s[2]],
            "specificity": c[0], "spec_wilson": [c[1], c[2]]}


def auroc(scores: np.ndarray, labels: np.ndarray) -> float:
    scores, labels = np.asarray(scores, float), np.asarray(labels, bool)
    npos, nneg = labels.sum(), (~labels).sum()
    if npos == 0 or nneg == 0:
        return float("nan")
    order = np.argsort(scores, kind="mergesort")
    ranks = np.empty(len(scores))
    s_sorted = scores[order]
    i = 0
    while i < len(scores):  # average ranks for ties
        j = i
        while j + 1 < len(scores) and s_sorted[j + 1] == s_sorted[i]:
            j += 1
        ranks[order[i : j + 1]] = (i + j) / 2 + 1
        i = j + 1
    return float((ranks[labels].sum() - npos * (npos + 1) / 2) / (npos * nneg))


def ece(probs: np.ndarray, labels: np.ndarray, n_bins: int = 15, equal_mass: bool = True) -> dict:
    probs, labels = np.asarray(probs, float), np.asarray(labels, float)
    if len(probs) == 0:
        return {"ece": float("nan"), "bins": []}
    if equal_mass:
        edges = np.unique(np.quantile(probs, np.linspace(0, 1, n_bins + 1)))
    else:
        edges = np.linspace(0, 1, n_bins + 1)
    idx = np.clip(np.searchsorted(edges, probs, side="right") - 1, 0, len(edges) - 2)
    bins, total = [], 0.0
    for b in range(len(edges) - 1):
        m = idx == b
        if not m.any():
            continue
        conf, acc = float(probs[m].mean()), float(labels[m].mean())
        total += m.sum() / len(probs) * abs(conf - acc)
        bins.append({"lo": float(edges[b]), "hi": float(edges[b + 1]), "n": int(m.sum()), "conf": conf, "acc": acc})
    return {"ece": float(total), "bins": bins}


def bland_altman(ref: np.ndarray, est: np.ndarray, log10: bool = True, offset: float = 1.0) -> dict:
    """Agreement on the log10(x + offset) scale (offset 1/uL keeps zero estimates, i.e. missed slides, in the
    analysis instead of silently dropping them)."""
    ref, est = np.asarray(ref, float), np.asarray(est, float)
    ok = np.isfinite(ref) & np.isfinite(est) & ((ref > 0) & (est >= 0) if log10 else True)
    if ok.sum() < 2:
        return {"n": int(ok.sum())}
    a, b = (np.log10(ref[ok] + offset), np.log10(est[ok] + offset)) if log10 else (ref[ok], est[ok])
    d = b - a
    sd = float(d.std(ddof=1))
    return {"n": int(ok.sum()), "scale": f"log10(x+{offset:g})" if log10 else "linear", "bias": float(d.mean()), "sd": sd,
            "loa_lo": float(d.mean() - 1.96 * sd), "loa_hi": float(d.mean() + 1.96 * sd)}


def within_frac(ref: np.ndarray, est: np.ndarray, frac: float = 0.25) -> float:
    ref, est = np.asarray(ref, float), np.asarray(est, float)
    ok = np.isfinite(ref) & np.isfinite(est) & (ref > 0)
    if not ok.any():
        return float("nan")
    return float((np.abs(est[ok] - ref[ok]) <= frac * ref[ok]).mean())


def risk_coverage(confidence: np.ndarray, correct: np.ndarray) -> dict:
    """Accept the most confident units first; risk = error rate among accepted. Also returns AURC."""
    confidence, correct = np.asarray(confidence, float), np.asarray(correct, bool)
    n = len(confidence)
    if n == 0:
        return {"coverage": [], "risk": [], "aurc": float("nan")}
    order = np.argsort(-confidence, kind="stable")
    err = np.cumsum(~correct[order])
    k = np.arange(1, n + 1)
    risk = err / k
    return {"coverage": (k / n).tolist(), "risk": risk.tolist(), "aurc": float(risk.mean()),
            "threshold": confidence[order].tolist()}


# ======================================================================
# Point-based object evaluation (annotation-geometry agnostic: circles, points and boxes reduce to centres).
#
# A prediction is a true positive if it is the highest-scoring unmatched prediction within `radius` of a ground-truth
# centre (greedy by score, one-to-one). AP uses all-point interpolation (VOC style). Only images in which the class is
# exhaustively annotated contribute to that class.
# ======================================================================

CLASS_NAMES = {CLS_PARASITE: "parasite", CLS_WBC: "wbc"}


def match_image(pred_xy: np.ndarray, pred_score: np.ndarray, gt_xy: np.ndarray, radius: np.ndarray) -> np.ndarray:
    """Greedy one-to-one matching. Returns bool TP flags aligned with the predictions."""
    n, m = len(pred_xy), len(gt_xy)
    tp = np.zeros(n, dtype=bool)
    if n == 0 or m == 0:
        return tp
    d = np.hypot(pred_xy[:, None, 0] - gt_xy[None, :, 0], pred_xy[:, None, 1] - gt_xy[None, :, 1])
    within = d <= radius[None, :]
    cand_rows = np.flatnonzero(within.any(1))
    if len(cand_rows) == 0:
        return tp
    used = np.zeros(m, dtype=bool)
    for i in cand_rows[np.argsort(-pred_score[cand_rows], kind="stable")]:
        ok = within[i] & ~used
        if ok.any():
            j = int(np.argmin(np.where(ok, d[i], np.inf)))
            used[j] = True
            tp[i] = True
    return tp


def average_precision(scores: np.ndarray, tps: np.ndarray, n_gt: int) -> tuple[float, np.ndarray, np.ndarray]:
    if n_gt == 0:
        return float("nan"), np.zeros(0), np.zeros(0)
    if len(scores) == 0:
        return 0.0, np.zeros(1), np.zeros(1)
    order = np.argsort(-scores, kind="stable")
    tp = tps[order].astype(np.float64)
    ctp, cfp = np.cumsum(tp), np.cumsum(1 - tp)
    rec = ctp / n_gt
    prec = ctp / np.maximum(ctp + cfp, 1e-12)
    mpre = np.concatenate([[0.0], prec, [0.0]])
    mrec = np.concatenate([[0.0], rec, [rec[-1]]])
    mpre = np.maximum.accumulate(mpre[::-1])[::-1]
    idx = np.flatnonzero(mrec[1:] != mrec[:-1])
    return float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1])), prec, rec


def gt_points(rec: dict, cls: int) -> tuple[np.ndarray, np.ndarray]:
    objs = np.asarray(rec.get("objs_c") or [], dtype=np.float64).reshape(-1, 6)
    sel = objs[objs[:, 0] == cls]
    return sel[:, 1:3], sel[:, 3]


def collect(pack: dict, recs: list[dict], cls: int, radius_min: float, radius_frac: float = 0.5,
            prob=None) -> dict:
    """Match every annotated image; returns arrays for AP/threshold analysis plus per-image counts.

    prob: optional callable(logits)->probabilities (calibration); ranking is unchanged by monotone maps.
    """
    name = CLASS_NAMES[cls]
    by_id = {r["id"]: r for r in recs}
    scores, tps, img_idx = [], [], []
    n_gt_total, per_image = 0, []
    for i, rid in enumerate(pack["ids"]):
        rec = by_id.get(str(rid))
        if rec is None or not rec.get("annotated") or name not in rec["ann_classes"]:
            continue
        det = pack_dets(pack, i)
        det = det[det[:, 0] == cls]
        gxy, gd = gt_points(rec, cls)
        radius = np.maximum(radius_min, radius_frac * np.where(gd > 0, gd, 0))
        s = det[:, 3] if prob is None else prob(det[:, 3])
        tp = match_image(det[:, 1:3], s, gxy, radius)
        scores.append(s)
        tps.append(tp)
        img_idx.append(np.full(len(s), i))
        n_gt_total += len(gxy)
        per_image.append((i, len(gxy)))
    if scores:
        return {"scores": np.concatenate(scores), "tp": np.concatenate(tps), "img": np.concatenate(img_idx),
                "n_gt": n_gt_total, "per_image": per_image}
    return {"scores": np.zeros(0), "tp": np.zeros(0, bool), "img": np.zeros(0, int), "n_gt": 0, "per_image": []}


def summarize(c: dict, thr: float) -> dict:
    """AP plus precision/recall/F1 and counting error at a fixed score threshold."""
    ap, prec, rec = average_precision(c["scores"], c["tp"], c["n_gt"])
    keep = c["scores"] >= thr
    tp = int(c["tp"][keep].sum())
    fp = int(keep.sum() - tp)
    fn = int(c["n_gt"] - tp)
    p = tp / max(tp + fp, 1)
    r = tp / max(c["n_gt"], 1)
    f1 = 2 * p * r / max(p + r, 1e-12)
    pred_counts = {i: 0 for i, _ in c["per_image"]}
    for i in c["img"][keep]:
        pred_counts[int(i)] = pred_counts.get(int(i), 0) + 1
    errs = [pred_counts[i] - n for i, n in c["per_image"]]
    best_f1, best_thr = 0.0, thr
    if len(prec) and len(c["scores"]):  # ground truth without any detection: nothing to rank (best F1 = 0)
        order = np.argsort(-c["scores"], kind="stable")
        s_sorted = c["scores"][order]
        f1s = 2 * prec * rec / np.maximum(prec + rec, 1e-12)
        j = int(np.argmax(f1s))
        best_f1, best_thr = float(f1s[j]), float(s_sorted[j])
    return {
        "AP": ap,
        "n_gt": int(c["n_gt"]),
        "n_images": len(c["per_image"]),
        "thr": float(thr),
        "precision": p,
        "recall": r,
        "F1": f1,
        "TP": tp,
        "FP": fp,
        "FN": fn,
        "count_MAE": float(np.mean(np.abs(errs))) if errs else float("nan"),
        "count_bias": float(np.mean(errs)) if errs else float("nan"),
        "best_F1": best_f1,
        "best_F1_thr": best_thr,
    }


# ======================================================================
# Paired comparison of two detectors on the same test fields: difference in site-mean AP with a
# cluster-bootstrap confidence interval.
#
# Both models are evaluated on identical fields with identical matching rules. The bootstrap resamples leakage groups
# (patients, or imaging sessions where no patient ids exist) with replacement *within each site*, and applies the same
# resample to both models, so the interval is for the paired difference. Sites weigh equally (site-mean AP).
#
# To make thousands of resamples cheap, each model's detections are binned by score rank (per model and class; AP only
# depends on ranks) into per-cluster histograms of true and false positives; a resample is then a weighted sum of
# histogram rows. With 2,048 bins the binned AP differs from the exact AP by well under 0.005 (tested).
# ======================================================================

CLASSES = {"par": CLS_PARASITE, "wbc": CLS_WBC}


def ap_from_hist(tp: np.ndarray, fp: np.ndarray, n_gt: float) -> float:
    """All-point interpolated AP from histograms ordered from the HIGHEST score bin to the lowest."""
    if n_gt <= 0:
        return float("nan")
    ctp, cfp = np.cumsum(tp, dtype=np.float64), np.cumsum(fp, dtype=np.float64)
    keep = (tp + fp) > 0
    if not keep.any():
        return 0.0
    rec = ctp[keep] / n_gt
    prec = ctp[keep] / np.maximum(ctp[keep] + cfp[keep], 1e-12)
    mpre = np.concatenate([[0.0], prec, [0.0]])
    mrec = np.concatenate([[0.0], rec, [rec[-1]]])
    mpre = np.maximum.accumulate(mpre[::-1])[::-1]
    idx = np.flatnonzero(mrec[1:] != mrec[:-1])
    return float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))


def cluster_histograms(pack: dict, recs: list[dict], cls: int, radius_min: float, radius_frac: float = 0.5,
                       n_bins: int = 2048) -> dict:
    """Per (site, leakage group): histograms of true/false positives over score-rank bins and the number of objects.

    Returns {"clusters": [(site, group)], "tp": [C, B], "fp": [C, B], "n_gt": [C]} with bins from high to low score."""
    by_id = {r["id"]: r for r in recs}
    c = collect(pack, recs, cls, radius_min, radius_frac)
    keys: dict[tuple, int] = {}
    img_cluster = {}
    for i, _n in c["per_image"]:
        r = by_id[str(pack["ids"][i])]
        img_cluster[i] = keys.setdefault((r["site"], r["group"]), len(keys))
    n_c = len(keys)
    tp = np.zeros((n_c, n_bins), np.int64)
    fp = np.zeros((n_c, n_bins), np.int64)
    n_gt = np.zeros(n_c, np.int64)
    for i, n in c["per_image"]:
        n_gt[img_cluster[i]] += n
    s = c["scores"]
    if len(s):
        edges = np.unique(np.quantile(s, np.linspace(0.0, 1.0, n_bins + 1)[1:-1]))
        b = n_bins - 1 - np.searchsorted(edges, s, side="right")  # highest scores -> bin 0
        cl = np.fromiter((img_cluster[int(i)] for i in c["img"]), np.int64, len(s))
        flat = cl * n_bins + b
        hit = c["tp"].astype(bool)
        tp += np.bincount(flat[hit], minlength=n_c * n_bins).reshape(n_c, n_bins)
        fp += np.bincount(flat[~hit], minlength=n_c * n_bins).reshape(n_c, n_bins)
    return {"clusters": list(keys), "tp": tp, "fp": fp, "n_gt": n_gt}


def _site_ap(h: dict, weights: np.ndarray | None = None) -> dict[str, float]:
    """AP per site for cluster weights (None = every cluster once)."""
    w = np.ones(len(h["clusters"])) if weights is None else weights
    out = {}
    for site in sorted({s for s, _ in h["clusters"]}):
        m = np.array([s == site for s, _ in h["clusters"]])
        n = float((w[m] * h["n_gt"][m]).sum())
        out[site] = ap_from_hist(w[m] @ h["tp"][m], w[m] @ h["fp"][m], n) if n > 0 else float("nan")
    return out


def paired_ap_difference(pack_a: dict, pack_b: dict, recs: list[dict], cls_name: str = "par",
                         radius_min: float = 8.0, radius_frac: float = 0.5, n_boot: int = 2000, seed: int = 0,
                         margin: float = -0.03, n_bins: int = 2048) -> dict:
    """Site-mean AP of model A minus model B on the same fields, with a paired cluster-bootstrap 95% CI.

    `recs` must be restricted to the evaluated fields (the test partition). Non-inferiority of A at `margin` holds
    when the lower confidence limit of the difference is above the margin."""
    ids_a, ids_b = {str(i) for i in pack_a["ids"]}, {str(i) for i in pack_b["ids"]}
    common = ids_a & ids_b
    recs = [r for r in recs if r["id"] in common]
    cls = CLASSES[cls_name]
    ha = cluster_histograms(pack_a, recs, cls, radius_min, radius_frac, n_bins)
    hb = cluster_histograms(pack_b, recs, cls, radius_min, radius_frac, n_bins)
    if ha["clusters"] != hb["clusters"]:  # same records in the same pack order -> same cluster order; else realign
        order = {k: i for i, k in enumerate(hb["clusters"])}
        idx = [order[k] for k in ha["clusters"]]
        hb = {"clusters": ha["clusters"], "tp": hb["tp"][idx], "fp": hb["fp"][idx], "n_gt": hb["n_gt"][idx]}
    apa, apb = _site_ap(ha), _site_ap(hb)
    sites = [s for s in apa if apa[s] == apa[s] and apb[s] == apb[s]]
    point = float(np.mean([apa[s] - apb[s] for s in sites])) if sites else float("nan")
    site_of = np.array([s for s, _ in ha["clusters"]])
    members = {s: np.flatnonzero(site_of == s) for s in sites}
    rng = np.random.default_rng([seed, 4099])
    diffs, means_a, means_b = [], [], []
    for _ in range(n_boot):
        w = np.zeros(len(site_of))
        for s in sites:  # resample clusters within the site
            pick = rng.choice(members[s], size=len(members[s]), replace=True)
            np.add.at(w, pick, 1.0)
        a, b = _site_ap(ha, w), _site_ap(hb, w)
        ok = [s for s in sites if a[s] == a[s] and b[s] == b[s]]
        if ok:
            means_a.append(np.mean([a[s] for s in ok]))
            means_b.append(np.mean([b[s] for s in ok]))
            diffs.append(means_a[-1] - means_b[-1])
    lo, hi = (float(x) for x in np.quantile(diffs, [0.025, 0.975])) if diffs else (float("nan"), float("nan"))
    return {
        "class": cls_name, "n_fields": len(recs), "n_boot": len(diffs), "margin": margin,
        "sites": {s: {"AP_a": apa[s], "AP_b": apb[s], "diff": apa[s] - apb[s], "n_clusters": int(len(members[s])),
                      "n_gt": int(ha["n_gt"][members[s]].sum())} for s in sites},
        "site_mean": {"AP_a": float(np.mean([apa[s] for s in sites])) if sites else float("nan"),
                      "AP_b": float(np.mean([apb[s] for s in sites])) if sites else float("nan"),
                      "diff": point, "ci95": [lo, hi],
                      "ci95_a": [float(x) for x in np.quantile(means_a, [0.025, 0.975])] if means_a else None,
                      "ci95_b": [float(x) for x in np.quantile(means_b, [0.025, 0.975])] if means_b else None},
        "non_inferior": bool(lo > margin) if diffs else None,
        "note": "cluster bootstrap over leakage groups within site; sites with few clusters give wide intervals",
    }
