"""Validation-fitted, frozen analysis: predictions (raw logits) -> metrics at field, slide and patient level.

fit_analysis() sees validation predictions only and returns a JSON-serialisable parameter set with a hash.
evaluate() applies those frozen parameters to any split (test, external). The hash is stored with every metrics file
so that a test-set evaluation can always be traced to exactly one frozen configuration.

- Calibration: Platt scaling (slope + intercept) fitted on the common candidate set of each class: detections whose
  raw probability is >= cal_floor.
- ECE: on the same candidate set, with equal-width bins.
- Operating threshold: maximises the mean per-site F1 on validation, so that every site weighs equally. AP is reported
  per site and as their mean.
- Field rule and slide threshold: from parasite-free validation fields only (eval/slide.py); never a field-level
  threshold applied to patients. A fold without such fields has no frozen threshold ("not estimable").
"""

from __future__ import annotations

import math
from collections import defaultdict

import numpy as np

from plasmolite.data.cache import CLS_PARASITE, CLS_WBC
from plasmolite.data.splits import density_band
from plasmolite.eval.calibration import Calibrator, sigmoid
from plasmolite.eval.metrics import (
    auroc,
    average_precision,
    bland_altman,
    cluster_bootstrap,
    collect,
    ece,
    risk_coverage,
    sens_spec,
    summarize,
    within_frac,
)
from plasmolite.eval.slide import (
    decide,
    field_table,
    fit_density_threshold,
    fit_field_rule,
    fit_noise_floor,
    log_density,
    unit_table,
)
from plasmolite.preprocess import fit_gate, gate
from plasmolite.utils import stable_hash

PLAN = "v2"
PV_THRESHOLD = 0.5  # a positive patient is called P. vivax when its parasite-weighted mean P(vivax) >= this
DEFAULT_ANALYSIS = {
    "radius_min": {"par": 8.0, "wbc": 16.0},  # cache pixels (parasite diameter ~23 px at target_fov_px=1400)
    "radius_frac": 0.5,
    "calibration": "platt",
    "cal_floor": 0.05,  # raw-probability floor of the common candidate set (calibration fit and ECE)
    "ece_bins": 15,
    "thr_rule": "macro_f1",  # macro_f1 (mean per-site F1) | micro_f1 (all objects pooled)
    "count": "hard",
    "min_wbc": 100.0,
    "max_bad_field_frac": 0.5,
    "use_ci": True,
    "gate_q": 0.02,
    "spec_target": 0.95,  # validation specificity targeted by the field rule and the slide threshold
    "tau_rule": "noise_floor",  # noise_floor | youden (kept to compare threshold rules)
    "tau_fields": 15,  # fields per simulated negative slide
    "tau_boot": 2000,
    "min_neg_fields": 20,
    "n_boot": 2000,
    "seed": 0,
}
CLS = ((CLS_PARASITE, "par"), (CLS_WBC, "wbc"))
THR_GRID = np.round(np.arange(0.02, 0.991, 0.01), 2)


def _calibrators(params: dict) -> dict:
    return {k: Calibrator.from_dict(v) for k, v in params["calibration"].items()}


def _by_site(recs: list[dict]) -> dict[str, list[dict]]:
    out: dict[str, list[dict]] = defaultdict(list)
    for r in recs:
        out[r["site"]].append(r)
    return dict(sorted(out.items()))


def f1_curve(p: np.ndarray, tp: np.ndarray, n_gt: int, grid: np.ndarray = THR_GRID) -> np.ndarray:
    """F1 at every threshold of `grid` (a detection counts when p >= threshold)."""
    order = np.argsort(p, kind="stable")
    ps, tps = np.asarray(p, float)[order], np.asarray(tp, float)[order]
    tp_from = np.concatenate([np.cumsum(tps[::-1])[::-1], [0.0]])  # true positives among ps[i:]
    i = np.searchsorted(ps, grid, side="left")
    tpk, k = tp_from[i], len(ps) - i
    prec, rec = tpk / np.maximum(k, 1), tpk / max(n_gt, 1)
    return 2 * prec * rec / np.maximum(prec + rec, 1e-12)


def fit_threshold(per_site: dict[str, dict], calib: Calibrator, rule: str = "macro_f1") -> tuple[float, dict]:
    """Operating threshold on calibrated probabilities from per-site `collect()` results (validation only)."""
    sites = {s: c for s, c in per_site.items() if c["n_gt"] > 0}
    if not sites:
        return 0.5, {"thr_rule": "default(no objects)"}
    per = {s: f1_curve(calib(c["scores"]), c["tp"], c["n_gt"]) for s, c in sites.items()}
    if rule == "micro_f1":
        sc = np.concatenate([c["scores"] for c in sites.values()])
        tp = np.concatenate([c["tp"] for c in sites.values()])
        curve = f1_curve(calib(sc), tp, sum(c["n_gt"] for c in sites.values()))
    else:
        curve = np.mean(list(per.values()), axis=0)
    j = int(np.argmax(curve))
    return float(THR_GRID[j]), {"thr_rule": rule, "val_F1_at_thr": float(curve[j]),
                                "val_F1_by_site": {s: float(v[j]) for s, v in per.items()}}


def fit_tau(fields: list[dict], a: dict) -> dict:
    """Slide threshold. Noise floor from parasite-free validation fields; otherwise Youden on validation PATIENTS;
    otherwise not estimable. A threshold is never fitted on single fields and applied to patients."""
    if a["tau_rule"] == "noise_floor":
        nf = fit_noise_floor(fields, float(a["spec_target"]), int(a["tau_fields"]), int(a["tau_boot"]),
                             int(a["min_neg_fields"]), seed=int(a["seed"]), count=a["count"])
        if nf is not None:
            return nf
    units = [u for u in unit_table(fields, a["count"], n_boot=50) if u["slide_label"] is not None]
    if len({u["slide_label"] for u in units}) == 2 and len(units) >= 8:
        return {**fit_density_threshold(units), "rule": "youden", "unit": "patient"}
    return {"tau": None, "rule": "not_estimable", "unit": None,
            "reason": "validation has neither enough parasite-free fields nor labelled patients of both classes"}


def fit_analysis(pack_val: dict, recs: list[dict], acfg: dict | None = None) -> dict:
    a = {**DEFAULT_ANALYSIS, **(acfg or {})}
    by_id = {r["id"]: r for r in recs}
    val = [by_id[str(i)] for i in pack_val["ids"] if str(i) in by_id]
    sites = _by_site(val)
    cal, thr, info = {}, {}, {}
    for cls, name in CLS:
        rmin = a["radius_min"][name]
        per_site = {s: collect(pack_val, rs, cls, rmin, a["radius_frac"]) for s, rs in sites.items()}
        scores = np.concatenate([c["scores"] for c in per_site.values()]) if per_site else np.zeros(0)
        tps = np.concatenate([c["tp"] for c in per_site.values()]) if per_site else np.zeros(0, bool)
        n_gt = sum(c["n_gt"] for c in per_site.values())
        m = sigmoid(scores) >= a["cal_floor"]
        calib = Calibrator(a["calibration"]).fit(scores[m], tps[m].astype(float))
        thr[name], tinfo = fit_threshold(per_site, calib, a["thr_rule"])
        cal[name] = calib.to_dict()
        aps = {s: average_precision(c["scores"], c["tp"], c["n_gt"])[0] for s, c in per_site.items() if c["n_gt"]}
        info[name] = {"n_gt": int(n_gt), "n_candidates_cal": int(m.sum()),
                      "val_AP_micro": average_precision(scores, tps, n_gt)[0] if n_gt else float("nan"),
                      "val_AP_macro": float(np.mean(list(aps.values()))) if aps else float("nan"),
                      "val_AP_by_site": aps, **tinfo}
    q = pack_val["quality"]
    gate_th = fit_gate(q, a["gate_q"]) if len(q) else {}
    params = {"plan": PLAN, "analysis": a, "calibration": cal, "thr": thr, "gate": gate_th, "val_info": info}
    ok = gate(q, gate_th) if len(q) else None
    fields = field_table(pack_val, by_id, _calibrators(params), thr, ok)
    params["field_rule"] = fit_field_rule(fields, float(a["spec_target"]), int(a["min_neg_fields"]), a["count"])
    params["tau"] = fit_tau(fields, a)
    params["hash"] = stable_hash({k: v for k, v in params.items() if k != "val_info"})
    return params


def _object_metrics(pack: dict, recs: list[dict], params: dict) -> dict:
    a, cals = params["analysis"], _calibrators(params)
    floor, bins = float(a.get("cal_floor", 0.05)), int(a.get("ece_bins", 15))
    out = {}
    for cls, name in CLS:
        rmin = a["radius_min"][name]
        c = collect(pack, recs, cls, rmin, a["radius_frac"])
        if c["n_gt"] == 0:
            continue
        p = cals[name](c["scores"])
        s = summarize({**c, "scores": p}, params["thr"][name])
        raw = sigmoid(c["scores"])
        m = raw >= floor  # common candidate set: easy negatives below the floor would dominate the bins
        cal_e = ece(p[m], c["tp"][m], bins, equal_mass=False)
        s["ECE_calibrated"] = cal_e["ece"]
        s["ECE_uncalibrated"] = ece(raw[m], c["tp"][m], bins, equal_mass=False)["ece"]
        s["reliability"] = cal_e["bins"]
        s["ece_candidates"] = int(m.sum())
        per_site = {}
        for site, rs in _by_site(recs).items():
            cs = collect(pack, rs, cls, rmin, a["radius_frac"])
            if cs["n_gt"]:
                ss = summarize({**cs, "scores": cals[name](cs["scores"])}, params["thr"][name])
                per_site[site] = {k: ss[k] for k in ("AP", "F1", "precision", "recall", "count_MAE", "count_bias",
                                                     "n_gt", "n_images")}
        s["per_site"] = per_site
        s["AP_macro"] = float(np.mean([v["AP"] for v in per_site.values()])) if per_site else float("nan")
        s["F1_macro"] = float(np.mean([v["F1"] for v in per_site.values()])) if per_site else float("nan")
        out[name] = s
    return out


def _field_metrics(fields: list[dict], recs_by_id: dict, params: dict, n_boot: int, seed: int) -> dict:
    """Field-level sensitivity/specificity for fields with an image-level label. A class that is absent is reported
    as not estimable (counts are always given, so a missing estimate is never mistaken for a missing analysis)."""
    fl = [f for f in fields if f.get("field_label") is not None]
    k = int((params.get("field_rule") or {}).get("k", 1))
    if not fl:
        return {}
    pred = np.array([f["par_hard"] >= k for f in fl])
    truth = np.array([f["field_label"] == 1 for f in fl])
    groups = np.array([recs_by_id[f["id"]]["group"] for f in fl])
    res = {"k_field": k, "n_fields": len(fl), "n_pos": int(truth.sum()), "n_neg": int((~truth).sum()),
           "n_groups": int(len(set(groups))), "n_groups_neg": int(len(set(groups[~truth]))),
           "n_groups_pos": int(len(set(groups[truth])))}
    res.update(sens_spec(pred, truth))

    def sens(idx):
        t = truth[idx]
        return float((pred[idx] & t).sum() / t.sum()) if t.sum() else float("nan")

    def spec(idx):
        t = ~truth[idx]
        return float((~pred[idx] & t).sum() / t.sum()) if t.sum() else float("nan")

    if res["n_pos"]:
        res["sens_cluster_ci"] = cluster_bootstrap(groups, sens, n_boot, seed)
    else:
        res["sensitivity"] = None
    if res["n_neg"]:
        res["spec_cluster_ci"] = cluster_bootstrap(groups, spec, n_boot, seed + 1)
    else:
        res["specificity"] = None
    res["auroc_count"] = auroc(np.array([f["par_soft"] for f in fl]), truth)
    return res


def sens_at_spec(scores: np.ndarray, truth: np.ndarray, targets: tuple[float, ...] = (0.90, 0.95)) -> dict:
    """Sensitivity at the lowest threshold reaching each specificity ON THIS SET. Descriptive (like the AUROC): the
    threshold is read off the evaluated data, so it is not an operating point that was fixed in advance."""
    scores, truth = np.asarray(scores, float), np.asarray(truth, bool)
    neg, pos = np.sort(scores[~truth]), scores[truth]
    if len(neg) == 0 or len(pos) == 0:
        return {}
    out = {}
    for t in targets:
        cut = neg[int(math.ceil(t * len(neg))) - 1]  # predictions strictly above this negative are positive
        out[f"{t:.2f}"] = {"sensitivity": float((pos > cut).mean()), "specificity": float((neg <= cut).mean())}
    return out


def _unit_metrics(units: list[dict], params: dict, n_boot: int, seed: int) -> dict:
    lab = [u for u in units if u["slide_label"] is not None]
    if not lab:
        return {}
    a, tinfo = params["analysis"], params.get("tau") or {}
    tau = tinfo.get("tau")
    truth = np.array([u["slide_label"] == 1 for u in lab])
    dens = np.array([log_density(u["est_density"]) for u in lab])
    res = {"n_units": len(lab), "n_pos": int(truth.sum()), "n_neg": int((~truth).sum()), "tau_density": tau,
           "tau_rule": tinfo.get("rule"), "auroc": auroc(dens, truth), "sens_at_spec": sens_at_spec(dens, truth)}
    if tau is None:
        res["thresholded"] = "not estimable: no frozen slide threshold for this fold"
    else:
        decide(lab, tau, a["min_wbc"], a["max_bad_field_frac"], a["use_ci"])
        pred = np.array([u["pred"] == 1 for u in lab])
        refer = np.array([u["refer"] for u in lab])
        clusters = np.array([u.get("group", u["unit"]) for u in lab])  # folders sharing an NLM sample code resample together
        res["all"] = sens_spec(pred, truth)
        res["all"]["sens_boot"] = cluster_bootstrap(clusters, lambda i: float(pred[i][truth[i]].mean())
                                                    if truth[i].any() else float("nan"), n_boot, seed)
        res["all"]["spec_boot"] = cluster_bootstrap(clusters, lambda i: float((~pred[i])[~truth[i]].mean())
                                                    if (~truth[i]).any() else float("nan"), n_boot, seed + 1)
        acc = ~refer
        res["referral_rate"] = float(refer.mean())
        res["accepted"] = sens_spec(pred[acc], truth[acc]) if acc.any() else {}
        res["refer_reasons"] = dict(_count(r for u in lab for r in u["refer_reasons"]))
        rc = risk_coverage(np.array([u["confidence"] for u in lab]), pred == truth)
        res["risk_coverage"] = {"aurc": rc["aurc"], "coverage": rc["coverage"], "risk": rc["risk"]}
        bands = defaultdict(lambda: [0, 0])
        for u, p in zip(lab, pred):
            if u["slide_label"] == 1 and np.isfinite(u["ref_density"]):
                b = density_band(u["ref_density"])
                bands[b][0] += int(p)
                bands[b][1] += 1
        res["sensitivity_by_density_band"] = {b: {"detected": k, "n": n, "sensitivity": k / n}
                                              for b, (k, n) in bands.items()}
    with_ref = [u for u in lab if np.isfinite(u["ref_density"]) and u["ref_density"] > 0]
    if with_ref:
        ref = np.array([u["ref_density"] for u in with_ref])
        est = np.array([u["est_density_ref_fields"] for u in with_ref])
        res["density"] = {"n": len(with_ref), "within_25pct": within_frac(ref, est, 0.25),
                          "bland_altman_log10": bland_altman(ref, est, True),
                          "median_abs_rel_error": float(np.median(np.abs(est - ref) / ref)),
                          "median_ratio": float(np.median(est / ref))}
    sp = [u for u in lab if u["slide_label"] == 1 and u["species"] in ("Pf", "Pv") and np.isfinite(u["p_pv"])
          and (tau is None or u["pred"] == 1)]
    if sp:
        true_pv = np.array([u["species"] == "Pv" for u in sp])
        pred_pv = np.array([u["p_pv"] >= PV_THRESHOLD for u in sp])
        res["species"] = {"n": len(sp), "accuracy": float((true_pv == pred_pv).mean()),
                          "confusion": {"Pf->Pf": int((~true_pv & ~pred_pv).sum()), "Pf->Pv": int((~true_pv & pred_pv).sum()),
                                        "Pv->Pf": int((true_pv & ~pred_pv).sum()), "Pv->Pv": int((true_pv & pred_pv).sum())}}
    return res


def _count(it):
    d: dict = defaultdict(int)
    for x in it:
        d[x] += 1
    return d


def _count_agreement(fields: list[dict]) -> dict:
    out = {}
    for name in ("par", "wbc"):
        fr = [f for f in fields if f.get(f"ref_{name}") is not None]
        if len(fr) < 3:
            continue
        ref = np.array([f[f"ref_{name}"] for f in fr], float)
        est = np.array([f[f"{name}_hard"] for f in fr], float)
        r = float(np.corrcoef(ref, est)[0, 1]) if ref.std() > 0 and est.std() > 0 else float("nan")
        out[name] = {"n_fields": len(fr), "MAE": float(np.abs(est - ref).mean()), "bias": float((est - ref).mean()),
                     "pearson_r": r}
    return out


def evaluate(pack: dict, recs: list[dict], params: dict) -> dict:
    a = params["analysis"]
    by_id = {r["id"]: r for r in recs}
    recs_in = [by_id[str(i)] for i in pack["ids"] if str(i) in by_id]
    ok = gate(pack["quality"], params["gate"]) if len(pack["quality"]) else None
    fields = field_table(pack, by_id, _calibrators(params), params["thr"], ok)
    units = unit_table(fields, a["count"], n_boot=300, seed=a["seed"])
    return {
        "analysis_hash": params["hash"],
        "plan": params.get("plan", "v1"),
        "n_fields": len(fields),
        "gate_pass_rate": float(np.mean(ok)) if ok is not None and len(ok) else float("nan"),
        "objects": _object_metrics(pack, recs_in, params),
        "fields": _field_metrics(fields, by_id, params, a["n_boot"], a["seed"]),
        "counts": _count_agreement(fields),
        "patients": _unit_metrics([u for u in units if by_id_has_patient(u, recs_in)], params, a["n_boot"], a["seed"]),
        "units_table": units,
    }


def by_id_has_patient(u: dict, recs: list[dict]) -> bool:
    return u["source"] not in ("lacuna_ug", "lacuna_gh") and u["slide_label"] is not None
