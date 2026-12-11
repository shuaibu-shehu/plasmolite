"""Slide/patient-level aggregation: counts, parasite density (per WBC x 8,000/uL), species, abstention.

Unit = record["patient"] for sources with real patient ids (NLM, Sudan); field-level analysis is used elsewhere.
Decision rule: a slide is positive if its estimated density >= tau, where tau is the
false-positive ("noise") floor of the detector: the `spec_target` quantile of the density estimated on simulated
negative slides built from validation fields known to be parasite-free (fit_noise_floor). It depends on negatives
only, so it does not move with the parasite densities of whichever positives happen to be in validation, and it is
defined for validation folds without patients. A field is positive if its parasite count >= k_field, the smallest
count that keeps `spec_target` of validation-negative fields below it (fit_field_rule).
Abstention ("refer to expert"): too few WBCs counted, too many fields failing the quality gate, or the
field-bootstrap 95% CI of the density straddles tau (evidence insufficient either way).
"""

from __future__ import annotations

import math
from collections import defaultdict

import numpy as np

from plasmolite import WBC_PER_UL
from plasmolite.data.cache import CLS_PARASITE, CLS_WBC
from plasmolite.infer import pack_dets

LOG_OFFSET = 1.0  # parasites/uL added before log10 so that slides with zero detections stay on the scale


def field_table(pack: dict, recs_by_id: dict, cal: dict, thr: dict, gate_ok: np.ndarray | None) -> list[dict]:
    """One row per field: predicted parasite/WBC counts (hard at thr, soft = sum of calibrated p >= 0.05),
    reference counts (boxes or expert image-level counts), parasite-weighted P(vivax)."""
    rows = []
    for i, rid in enumerate(pack["ids"]):
        rec = recs_by_id.get(str(rid))
        if rec is None:
            continue
        det = pack_dets(pack, i)
        row = {"i": i, "id": str(rid), "unit": rec.get("patient") or rec["group"], "group": rec["group"],
               "site": rec["site"],
               "source": rec["source"], "annotated": bool(rec.get("annotated")), "gate_ok": True if gate_ok is None
               else bool(gate_ok[i]), "slide_label": rec.get("slide_label"), "species": rec.get("species"),
               "field_label": rec.get("field_label")}
        for cls, name in ((CLS_PARASITE, "par"), (CLS_WBC, "wbc")):
            d = det[det[:, 0] == cls]
            p = cal[name](d[:, 3]) if len(d) else np.zeros(0)
            row[f"{name}_hard"] = int((p >= thr[name]).sum())
            row[f"{name}_soft"] = float(p[p >= 0.05].sum())
            if name == "par":
                keep = p >= thr[name]
                pv = d[keep, 5]
                w = p[keep]
                row["p_pv"] = float(np.nansum(pv * w) / max(w.sum(), 1e-9)) if keep.any() and np.isfinite(pv).any() \
                    else float("nan")
                row["max_p"] = float(p.max()) if len(p) else 0.0
        if rec.get("unit_counts"):  # a reference counted for the whole unit, not for this field (UCL)
            row["unit_ref"] = {"parasite": rec["unit_counts"].get("parasite"), "wbc": rec["unit_counts"].get("wbc")}
        objs = rec.get("objs_c") or []
        both = {"parasite", "wbc"} <= set(rec.get("ann_classes", []))
        if rec.get("counts"):
            row["ref_par"], row["ref_wbc"] = rec["counts"].get("parasite"), rec["counts"].get("wbc")
        elif rec.get("annotated") and both:
            row["ref_par"] = sum(1 for o in objs if o[0] == CLS_PARASITE)
            row["ref_wbc"] = sum(1 for o in objs if o[0] == CLS_WBC)
        else:
            row["ref_par"] = row["ref_wbc"] = None
        rows.append(row)
    return rows


def density(par: float, wbc: float, wbc_floor: float = 1.0) -> float:
    """Parasites/uL = parasites per WBC x 8,000 (WHO convention).

    No pseudo-count, so that the estimate does not depend on how many fields a slide has. Logarithms use
    `log_density` (offset of 1/uL) instead."""
    return WBC_PER_UL * par / max(wbc, wbc_floor)


def log_density(d: float) -> float:
    return math.log10(max(float(d), 0.0) + LOG_OFFSET)


def _boot_density_ci(par: np.ndarray, wbc: np.ndarray, n_boot: int, rng: np.random.Generator) -> tuple[float, float]:
    if len(par) < 2:
        return float("nan"), float("nan")
    idx = rng.integers(0, len(par), (n_boot, len(par)))
    dens = WBC_PER_UL * par[idx].sum(1) / np.maximum(wbc[idx].sum(1), 1.0)
    lo, hi = np.quantile(dens, [0.025, 0.975])
    return float(lo), float(hi)


def unit_table(fields: list[dict], count: str = "hard", n_boot: int = 300, seed: int = 0) -> list[dict]:
    """Aggregate fields into units (patients). Reference density uses only fields with reference counts.

    A unit-level reference (`unit_ref` on its fields: one count for the whole sample, made at the microscope rather
    than on these images) replaces field references: its density is compared with the estimate over the unit's fields
    (the same estimate the decision uses). Units without it are aggregated exactly as before."""
    rng = np.random.default_rng(seed)
    by_unit: dict[str, list[dict]] = defaultdict(list)
    for f in fields:
        by_unit[f["unit"]].append(f)
    out = []
    for unit, fs in sorted(by_unit.items()):
        ok = [f for f in fs if f["gate_ok"]] or fs
        par = np.array([f[f"par_{count}"] for f in ok], float)
        wbc = np.array([f[f"wbc_{count}"] for f in ok], float)
        urefs = [f["unit_ref"] for f in fs if f.get("unit_ref") is not None]
        if urefs:
            if any(u != urefs[0] for u in urefs) or len(urefs) != len(fs):
                raise ValueError(f"unit {unit}: fields disagree on the unit-level reference")
            ref = fs
            ref_par, ref_wbc = urefs[0]["parasite"], urefs[0]["wbc"]
            est_ref = density(par.sum(), wbc.sum())
        else:
            ref = [f for f in fs if f.get("ref_par") is not None and f.get("ref_wbc") is not None]
            ref_par, ref_wbc = sum(f["ref_par"] for f in ref), sum(f["ref_wbc"] for f in ref)
            # estimate on the SAME fields as the reference (comparability), when references exist
            if ref:
                rp = np.array([f[f"par_{count}"] for f in ref], float)
                rw = np.array([f[f"wbc_{count}"] for f in ref], float)
                est_ref = density(rp.sum(), rw.sum())
            else:
                est_ref = float("nan")
        lo, hi = _boot_density_ci(par, wbc, n_boot, rng)
        pv = np.array([f["p_pv"] for f in ok], float)
        w = np.array([f["par_hard"] for f in ok], float)
        p_pv = float(np.nansum(pv * w) / w[np.isfinite(pv)].sum()) if (np.isfinite(pv) & (w > 0)).any() else float("nan")
        out.append({
            "unit": unit, "group": fs[0].get("group", unit), "site": fs[0]["site"], "source": fs[0]["source"],
            "n_fields": len(fs),
            "n_fields_ok": sum(1 for f in fs if f["gate_ok"]), "par": float(par.sum()), "wbc": float(wbc.sum()),
            "est_density": density(par.sum(), wbc.sum()), "ci_lo": lo, "ci_hi": hi,
            "est_density_ref_fields": est_ref,
            "ref_density": WBC_PER_UL * ref_par / ref_wbc if ref and ref_wbc > 0 else float("nan"),
            "ref_par": ref_par if ref else None, "ref_wbc": ref_wbc if ref else None,
            "slide_label": fs[0]["slide_label"], "species": fs[0]["species"], "p_pv": p_pv,
            "max_p": float(max(f["max_p"] for f in fs)),
        })
        if urefs:
            out[-1]["ref_level"] = "unit"
    return out


def is_negative_field(f: dict) -> bool:
    """Field known to be parasite-free: an image-level negative label or a field of a reference-negative slide."""
    return f.get("field_label") == 0 or f.get("slide_label") == 0


def fit_field_rule(fields: list[dict], spec_target: float = 0.95, min_neg_fields: int = 20,
                   count: str = "hard") -> dict:
    """Field positivity threshold k: the smallest parasite count >= 1 such that at least `spec_target` of the
    validation-negative fields count fewer than k. k = 1 (any detection) when too few negatives are available."""
    neg = np.sort(np.array([f[f"par_{count}"] for f in fields if is_negative_field(f)], float))
    if len(neg) < min_neg_fields:
        return {"k": 1, "rule": "default(any detection)", "n_neg_fields": int(len(neg))}
    m = int(math.ceil(spec_target * len(neg)))  # this many negatives must stay below k
    k = int(math.floor(neg[m - 1])) + 1
    return {"k": max(1, k), "rule": "noise_floor", "n_neg_fields": int(len(neg)), "spec_target": spec_target,
            "val_specificity": float((neg < max(1, k)).mean())}


def fit_noise_floor(fields: list[dict], spec_target: float = 0.95, n_fields: int = 15, n_boot: int = 2000,
                    min_neg_fields: int = 20, min_cluster_fields: int = 5, min_clusters: int = 3, seed: int = 0,
                    count: str = "hard") -> dict | None:
    """Slide threshold tau from parasite-free validation fields only.

    Simulated negative slides: `n_fields` fields drawn with replacement from ONE randomly chosen negative cluster
    (a patient, or an imaging session for sources without patient ids) so that between-slide differences in the
    false-positive rate are kept; when fewer than `min_clusters` clusters have `min_cluster_fields` fields, fields are
    pooled. tau = the `spec_target` quantile of the simulated densities. Returns None with too few negative fields."""
    neg = [f for f in fields if is_negative_field(f)]
    if len(neg) < min_neg_fields:
        return None
    by: dict[str, list[dict]] = defaultdict(list)
    for f in neg:
        by[f["unit"]].append(f)
    clusters = [v for _, v in sorted(by.items()) if len(v) >= min_cluster_fields]
    pooled = len(clusters) < min_clusters
    if pooled:
        clusters = [neg]
    par = [np.array([f[f"par_{count}"] for f in c], float) for c in clusters]
    wbc = [np.array([f[f"wbc_{count}"] for f in c], float) for c in clusters]
    rng = np.random.default_rng([seed, 9173])
    dens = np.empty(n_boot)
    for b in range(n_boot):
        c = int(rng.integers(len(clusters)))
        idx = rng.integers(0, len(par[c]), n_fields)
        dens[b] = density(par[c][idx].sum(), wbc[c][idx].sum())
    return {"tau": float(np.quantile(dens, spec_target)), "rule": "noise_floor", "unit": "simulated_negative_slide",
            "spec_target": spec_target, "n_fields": n_fields, "n_neg_fields": len(neg),
            "n_clusters": 1 if pooled else len(clusters), "pooled": pooled,
            "null_median": float(np.median(dens)), "n_boot": n_boot}


def fit_density_threshold(units: list[dict], label_key: str = "slide_label") -> dict:
    """Youden-optimal threshold on log density (kept for the comparison of threshold rules only)."""
    lab = np.array([u[label_key] for u in units if u.get(label_key) is not None], int)
    sc = np.array([log_density(u["est_density"]) for u in units if u.get(label_key) is not None])
    if len(lab) < 4 or lab.min() == lab.max():
        return {"tau": 40.0, "method": "default(1 parasite per 200 WBC)", "n": int(len(lab))}
    cands = np.unique(sc)
    # candidate cut points halfway between adjacent observed scores (plus both ends)
    mids = np.concatenate([[cands[0] - 0.5], (cands[1:] + cands[:-1]) / 2, [cands[-1] + 0.5]])
    best, best_j = mids[0], -1.0
    for t in mids:
        pred = sc > t
        sens = (pred & (lab == 1)).sum() / max((lab == 1).sum(), 1)
        spec = (~pred & (lab == 0)).sum() / max((lab == 0).sum(), 1)
        if sens + spec - 1 > best_j + 1e-12:
            best_j, best = sens + spec - 1, t
    return {"tau": float(max(10**best - LOG_OFFSET, 0.0)), "method": "youden_midpoint", "J": float(best_j),
            "n": int(len(lab))}


def decide(units: list[dict], tau: float, min_wbc: float = 100.0, max_bad_field_frac: float = 0.5,
           use_ci: bool = True) -> None:
    """Adds 'pred' (0/1), 'refer' (bool) and 'confidence' to each unit in place.

    Positive if the estimated density is strictly above tau: tau is a quantile of the parasite-free null, and it
    is 0 when validation negatives show no false alarm (then any detection makes a slide positive)."""
    lt = log_density(tau)
    for u in units:
        u["pred"] = int(u["est_density"] > tau)
        reasons = []
        if u["wbc"] < min_wbc:
            reasons.append("few_wbc")
        if u["n_fields"] and 1 - u["n_fields_ok"] / u["n_fields"] > max_bad_field_frac:
            reasons.append("quality")
        if use_ci and np.isfinite(u["ci_lo"]) and u["ci_lo"] <= tau < u["ci_hi"]:
            reasons.append("ci_straddles_threshold")
        u["refer"] = bool(reasons)
        u["refer_reasons"] = reasons
        width = (log_density(u["ci_hi"]) - log_density(u["ci_lo"])) if np.isfinite(u["ci_lo"]) else 1.0
        u["confidence"] = abs(log_density(u["est_density"]) - lt) / max(width, 0.05)
