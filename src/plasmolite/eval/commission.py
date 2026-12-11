"""Commissioning at an external site from saved predictions (CPU only).

A site that starts using the tool can image a few negative control slides. Their fields re-estimate the detector's
false-positive floor at that site, which moves only the slide threshold tau and the field rule k; the detector, its
calibration and its object threshold stay frozen, and no local positive labels or training are needed.

Protocol for sets without a fixed commissioning pool (the Sudan hospitals): repeated disjoint draws. For each site and
each draw, m reference-negative patients are chosen at random; their fields set tau and k; the draw is evaluated on all
OTHER patients of that site, so no patient informs a threshold it is scored with. m = 0 is the frozen development
threshold evaluated on every patient of the site.
"""

from __future__ import annotations

from collections import defaultdict

import numpy as np

from plasmolite.eval.analyze import _calibrators, evaluate
from plasmolite.eval.slide import field_table, fit_field_rule, fit_noise_floor
from plasmolite.preprocess import gate
from plasmolite.utils import stable_hash


def subpack(pack: dict, idx: list[int]) -> dict:
    """Prediction pack restricted to the fields at positions `idx`."""
    dets = [pack["det"][pack["ptr"][i]: pack["ptr"][i + 1]] for i in idx]
    ptr = np.zeros(len(idx) + 1, np.int64)
    ptr[1:] = np.cumsum([len(d) for d in dets])
    return {"ids": pack["ids"][idx], "ptr": ptr,
            "det": np.concatenate(dets) if ptr[-1] else np.zeros((0, 6), np.float32),
            "quality": pack["quality"][idx] if len(pack["quality"]) else pack["quality"],
            "input_scale": pack["input_scale"]}


def recalibrated(base: dict, neg_fields: list[dict], source: str) -> dict:
    """Frozen parameters with tau and the field rule re-estimated from parasite-free local fields (pooled)."""
    a = base["analysis"]
    tau = fit_noise_floor(neg_fields, float(a["spec_target"]), int(a["tau_fields"]), int(a["tau_boot"]),
                          min_neg_fields=1, min_clusters=10**9, seed=int(a["seed"]), count=a["count"])
    params = {**base, "tau": {**tau, "source": source},
              "field_rule": fit_field_rule(neg_fields, float(a["spec_target"]), min_neg_fields=1, count=a["count"])}
    params["hash"] = stable_hash({k: v for k, v in params.items() if k != "val_info"})
    return params


def _summary(m: dict) -> dict:
    pat = m.get("patients") or {}
    al, acc = pat.get("all") or {}, pat.get("accepted") or {}
    return {"n_pos": pat.get("n_pos"), "n_neg": pat.get("n_neg"), "tau": pat.get("tau_density"),
            "sensitivity": al.get("sensitivity"), "specificity": al.get("specificity"), "auroc": pat.get("auroc"),
            "referral_rate": pat.get("referral_rate"), "accepted_sensitivity": acc.get("sensitivity"),
            "accepted_specificity": acc.get("specificity")}


def commission_by_site(pack: dict, recs: list[dict], base: dict, ms: tuple[int, ...] = (1, 2, 4), draws: int = 20,
                       seed: int = 0, n_boot: int = 200) -> dict:
    """Repeated disjoint-draw commissioning for every site in `pack` that has reference-negative patients.

    Returns {site: {"frozen": summary, "m": {m: {"draws": [...], "mean": {...}, "sd": {...}}}}}."""
    by_id = {r["id"]: r for r in recs}
    pos = {str(rid): i for i, rid in enumerate(pack["ids"])}
    ok = gate(pack["quality"], base["gate"]) if len(pack["quality"]) else None
    fields = field_table(pack, by_id, _calibrators(base), base["thr"], ok)
    eval_base = {**base, "analysis": {**base["analysis"], "n_boot": n_boot}}
    by_site: dict[str, dict[str, list[dict]]] = defaultdict(lambda: defaultdict(list))
    for f in fields:
        by_site[f["site"]][f["unit"]].append(f)
    out = {}
    for si, site in enumerate(sorted(by_site)):
        units = by_site[site]
        neg_units = sorted(u for u, fs in units.items() if fs[0].get("slide_label") == 0)
        all_idx = [pos[f["id"]] for fs in units.values() for f in fs]
        res = {"n_patients": len(units), "n_negative_patients": len(neg_units),
               "frozen": _summary(evaluate(subpack(pack, sorted(all_idx)), recs, eval_base)), "m": {}}
        for m in ms:
            if len(neg_units) <= m + 1:
                res["m"][str(m)] = {"skipped": f"only {len(neg_units)} negative patients"}
                continue
            rows = []
            for d in range(draws):
                rng = np.random.default_rng([int(seed), int(m), d, si])  # site index: stable across processes
                chosen = sorted(rng.choice(neg_units, size=m, replace=False).tolist())  # ordered: the fields' order
                # feeds the seeded bootstrap below, so it must not depend on Python's per-process hashing
                local = [f for u in chosen for f in units[u]]
                params = recalibrated(eval_base, local, f"commissioning: {m} negative patient(s) at {site}")
                rest = sorted(pos[f["id"]] for u, fs in units.items() if u not in chosen for f in fs)
                s = _summary(evaluate(subpack(pack, rest), recs, params))
                s.update({"draw": d, "n_local_fields": len(local), "k_field": params["field_rule"]["k"]})
                rows.append(s)
            keys = ("tau", "sensitivity", "specificity", "referral_rate", "accepted_sensitivity", "accepted_specificity")
            arr = {k: np.array([r[k] for r in rows if r.get(k) is not None], float) for k in keys}
            res["m"][str(m)] = {"draws": rows,
                                "mean": {k: float(v.mean()) if len(v) else None for k, v in arr.items()},
                                "sd": {k: float(v.std(ddof=1)) if len(v) > 1 else None for k, v in arr.items()}}
        out[site] = res
    return out
