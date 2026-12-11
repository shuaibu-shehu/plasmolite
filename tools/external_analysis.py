"""External-setting analyses from saved per-patient files (CPU; nothing is fitted or retrained).

    python tools/external_analysis.py sudan [NBOOT=2000]
        subgroups and paired AUROC differences at the Sudan hospitals
    python tools/external_analysis.py bangladesh [NBOOT=2000]
        Bangladesh held out as an unseen site
    python tools/external_analysis.py without-ghana MODEL=<name> POOLED=<run dirs> NOGH=<run dirs> [CONFIRM=1,2]
        training with and without the Ghana source
    python tools/external_analysis.py size-auroc [NBOOT=2000]
        patient-level AUROC of each model in each external setting
"""

from __future__ import annotations

import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tools"))

import numpy as np

from plasmolite.data.splits import density_band
from plasmolite.eval.metrics import auroc
from plasmolite.eval.slide import log_density
from plasmolite.report.tables import (
    aggregate,
    collect_runs,
    discover_states,
)
from plasmolite.utils import (
    atomic_write_json,
    atomic_write_text,
    read_json,
)

# ======================================================================
# Extra analyses at the Sudan hospitals from saved per-patient files (CPU, no GPU).
#
# 1. Subgroups: sensitivity at each run's frozen threshold by reference species (P. falciparum, P. vivax, mixed) and by
#    reference parasite density, per hospital and for both hospitals together; specificity alongside. Mean over seeds.
# 2. Paired AUROC differences between model configurations on the same patients: patient scores are the log estimated
#    density averaged over each configuration's available seeds; 95% CI from a patient bootstrap per hospital.
# Runs are selected as for the tables (report/tables.py). Nothing is fitted here.
# Writes results/diagnostics/sudan_subgroups.{json,md} and sudan_auroc_pairs.{json,md}.
# ======================================================================

SITES = ("SD-GS", "SD-SOR")
SPECIES = ("Pf", "Pv", "mixed")
BANDS = ("<200", "200-2000", "2000-20000", ">20000")
SUDAN_CONFIGS = (("E1_heatnet_s", "pooled"), ("E1_heatnet_s", "loso_GH"), ("B1_yolo26n", "pooled"), ("B1_yolo26n", "loso_GH"),
           ("B2_rfdetr_nano", "pooled"), ("A1_mnv4_scratch", "pooled"), ("A1_mnv4_scratch", "loso_GH"),
           ("A2_mnv4_imagenet", "pooled"), ("A2_mnv4_imagenet", "loso_GH"), ("C1_cascade_s", "pooled"),
           ("C1_cascade_s", "loso_GH"), ("B2_rfdetr_nano", "loso_GH"))
SUDAN_PAIRS = ((("E1_heatnet_s", "pooled"), ("B1_yolo26n", "pooled")),
         (("E1_heatnet_s", "pooled"), ("B2_rfdetr_nano", "pooled")),
         (("B1_yolo26n", "pooled"), ("B2_rfdetr_nano", "pooled")),
         (("E1_heatnet_s", "loso_GH"), ("B1_yolo26n", "loso_GH")),
         (("E1_heatnet_s", "loso_GH"), ("B1_yolo26n", "pooled")),
         (("E1_heatnet_s", "loso_GH"), ("B2_rfdetr_nano", "pooled")),
         (("C1_cascade_s", "pooled"), ("E1_heatnet_s", "pooled")),       # second stage
         (("C1_cascade_s", "pooled"), ("B1_yolo26n", "pooled")),
         (("C1_cascade_s", "pooled"), ("B2_rfdetr_nano", "pooled")),
         (("C1_cascade_s", "loso_GH"), ("E1_heatnet_s", "loso_GH")),     # second stage without Ghana
         (("C1_cascade_s", "loso_GH"), ("B1_yolo26n", "pooled")),
         (("C1_cascade_s", "loso_GH"), ("B1_yolo26n", "loso_GH")),
         (("C1_cascade_s", "loso_GH"), ("B2_rfdetr_nano", "pooled")),
         (("C1_cascade_s", "loso_GH"), ("B2_rfdetr_nano", "loso_GH")),
         (("E1_heatnet_s", "loso_GH"), ("B2_rfdetr_nano", "loso_GH")))


# ---------------------------------------------------------------- pure helpers (unit-tested)

def subgroup_counts(units: list[dict], site: str | None) -> dict:
    """{subgroup: [detected, n]} for positives by species and density band, plus [true negatives, n] for 'negative'.
    `pred` is the frozen-threshold decision stored with each patient; referred patients keep their decision."""
    out: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    for u in units:
        if u.get("slide_label") is None or (site and u.get("site") != site):
            continue
        if u["slide_label"] == 1:
            keys = ["positive"]
            if u.get("species") in SPECIES:
                keys.append(f"species:{u['species']}")
            ref = u.get("ref_density")
            if ref is not None and np.isfinite(ref):
                keys.append(f"band:{density_band(ref)}")
            for k in keys:
                out[k][0] += int(u["pred"] == 1)
                out[k][1] += 1
        else:
            out["negative"][0] += int(u["pred"] == 0)
            out["negative"][1] += 1
    return dict(out)


def mean_over_seeds(per_seed: list[dict]) -> dict:
    """[{subgroup: [k, n]}] -> {subgroup: {"rate": mean of k/n over seeds, "n": n, "rates": [...]}}."""
    keys = sorted({k for d in per_seed for k in d})
    res = {}
    for k in keys:
        rates = [d[k][0] / d[k][1] for d in per_seed if k in d and d[k][1]]
        ns = {d[k][1] for d in per_seed if k in d}
        if rates:
            res[k] = {"rate": float(np.mean(rates)), "n": max(ns), "rates": [float(r) for r in rates]}
    return res


def ensemble_scores(seed_units: list[dict], site: str) -> dict[str, tuple[float, bool]]:
    """Patients of `site` present in every seed -> (mean log estimated density over seeds, positive?)."""
    common = set.intersection(*[{k for k, u in s.items() if u.get("site") == site and u.get("slide_label") is not None}
                                for s in seed_units]) if seed_units else set()
    return {k: (float(np.mean([log_density(s[k]["est_density"]) for s in seed_units])), seed_units[0][k]["slide_label"] == 1)
            for k in sorted(common)}


def paired_auroc(a: dict, b: dict, n_boot: int = 2000, seed: int = 0) -> dict:
    """AUROC(a) - AUROC(b) on the patients both score; patient bootstrap (same resamples for both)."""
    ids = sorted(set(a) & set(b))
    xa, xb = np.array([a[k][0] for k in ids]), np.array([b[k][0] for k in ids])
    y = np.array([a[k][1] for k in ids])
    pa, pb = auroc(xa, y), auroc(xb, y)
    rng = np.random.default_rng([seed, 7177])
    diffs = []
    for _ in range(n_boot):
        i = rng.integers(0, len(ids), len(ids))
        d = auroc(xa[i], y[i]) - auroc(xb[i], y[i])
        if d == d:
            diffs.append(d)
    lo, hi = (float(v) for v in np.quantile(diffs, [0.025, 0.975])) if diffs else (float("nan"), float("nan"))
    return {"n_patients": len(ids), "n_pos": int(y.sum()), "n_neg": int((~y).sum()), "auroc_a": pa, "auroc_b": pb,
            "diff": pa - pb, "ci95": [lo, hi], "n_boot": len(diffs)}


# ---------------------------------------------------------------- analysis

def _units_by_config() -> dict[tuple[str, str], list[tuple[int, dict]]]:
    rows, _ = collect_runs(discover_states(ROOT))
    out: dict[tuple[str, str], list[tuple[int, dict]]] = defaultdict(list)
    for r in rows:
        key = (r["run"]["exp"], r["run"]["split"])
        if key not in SUDAN_CONFIGS:
            continue
        us = read_json(Path(r["dir"]) / "units_sudan.json")
        if us:
            out[key].append((int(r["run"]["seed"]), {u["unit"]: u for u in us}))
    return {k: sorted(v, key=lambda t: t[0]) for k, v in out.items()}


def name(cfg: tuple[str, str]) -> str:
    return f"{cfg[0]}/{cfg[1]}"


def main_sudan(argv: list[str]) -> int:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            pass
    kv = dict(a.split("=", 1) for a in argv if "=" in a)
    n_boot = int(kv.get("NBOOT", 2000))
    data = _units_by_config()
    sub: dict = {"note": "sensitivity / specificity at each run's frozen threshold; mean over seeds", "configs": {}}
    md = ["# Sudan subgroups (generated by tools/external_analysis.py)", "",
          "| configuration | seeds | hospital | " + " | ".join(SPECIES) + " | " + " | ".join(BANDS) + " | specificity |",
          "|---|---|---|" + "---|" * (len(SPECIES) + len(BANDS) + 1)]
    for cfg in SUDAN_CONFIGS:
        if cfg not in data:
            continue
        seeds = [s for s, _ in data[cfg]]
        rec = {"seeds": seeds}
        for site in (*SITES, None):
            res = mean_over_seeds([subgroup_counts(list(u.values()), site) for _, u in data[cfg]])
            rec[site or "both"] = res
            cell = lambda k, res=res: (f"{res[k]['rate'] * 100:.0f} ({res[k]['n']})" if k in res else "–")  # noqa: E731
            md.append(f"| {name(cfg)} | {','.join(map(str, seeds))} | {site or 'both'} | "
                      + " | ".join(cell(f"species:{s}") for s in SPECIES) + " | "
                      + " | ".join(cell(f"band:{b}") for b in BANDS) + f" | {cell('negative')} |")
        sub["configs"][name(cfg)] = rec
    pairs: dict = {"note": "AUROC(a) - AUROC(b), seed-averaged log density, patient bootstrap", "n_boot": n_boot,
                   "pairs": []}
    md2 = ["# Paired AUROC differences at the Sudan hospitals (generated by tools/external_analysis.py)", "",
           "| A | B | hospital | patients | AUROC A | AUROC B | A − B [95% CI] |", "|---|---|---|---|---|---|---|"]
    for a, b in SUDAN_PAIRS:
        if a not in data or b not in data:
            continue
        rec = {"a": name(a), "b": name(b), "seeds_a": [s for s, _ in data[a]], "seeds_b": [s for s, _ in data[b]],
               "sites": {}}
        for site in SITES:
            r = paired_auroc(ensemble_scores([u for _, u in data[a]], site), ensemble_scores([u for _, u in data[b]], site),
                             n_boot)
            rec["sites"][site] = r
            md2.append(f"| {name(a)} ({len(rec['seeds_a'])}) | {name(b)} ({len(rec['seeds_b'])}) | {site} | "
                       f"{r['n_patients']} ({r['n_pos']}/{r['n_neg']}) | {r['auroc_a']:.3f} | {r['auroc_b']:.3f} | "
                       f"{r['diff']:+.3f} [{r['ci95'][0]:+.3f}, {r['ci95'][1]:+.3f}] |")
        pairs["pairs"].append(rec)
    out = ROOT / "results" / "diagnostics"
    atomic_write_json(out / "sudan_subgroups.json", sub)
    atomic_write_json(out / "sudan_auroc_pairs.json", pairs)
    atomic_write_text(out / "sudan_subgroups.md", "\n".join(md) + "\n")
    atomic_write_text(out / "sudan_auroc_pairs.md", "\n".join(md2) + "\n")
    print("\n".join(md) + "\n\n" + "\n".join(md2))
    return 0


# ======================================================================
# Bangladesh as an unseen site: patient-level comparisons on the held-out Bangladesh test patients.
#
# Configurations trained with Bangladesh held out (`loso_BD`): HeatNet-S, YOLO26n and RF-DETR-N on Uganda + Ghana, and
# HeatNet-S and YOLO26n on Uganda only (`*_noGH`). Patient score = log estimated density averaged over a configuration's
# seeds; paired AUROC difference with a bootstrap over leakage groups (NLM folders that share a sample code resample
# together). Held-out parasite AP per run, as mean ± sd over seeds. Nothing is fitted here.
# Writes results/diagnostics/bd_transfer.{json,md}.
# ======================================================================

SITE = "BD"
BD_CONFIGS = ("E1_heatnet_s", "B1_yolo26n", "B2_rfdetr_nano", "E1_heatnet_s_noGH", "B1_yolo26n_noGH", "C1_cascade_s_noGH")
LABELS = {"E1_heatnet_s": "HeatNet-S (UG+GH)", "B1_yolo26n": "YOLO26n (UG+GH)", "B2_rfdetr_nano": "RF-DETR-N (UG+GH)",
          "E1_heatnet_s_noGH": "HeatNet-S (UG only)", "B1_yolo26n_noGH": "YOLO26n (UG only)",
          "C1_cascade_s_noGH": "HeatNet-S + second stage (UG only)"}
BD_PAIRS = (("E1_heatnet_s", "B1_yolo26n"), ("E1_heatnet_s", "B2_rfdetr_nano"), ("E1_heatnet_s_noGH", "E1_heatnet_s"),
         ("B1_yolo26n_noGH", "B1_yolo26n"), ("E1_heatnet_s_noGH", "B1_yolo26n_noGH"),
         ("E1_heatnet_s_noGH", "B2_rfdetr_nano"),
         # does the second stage also help on these patients?
         ("C1_cascade_s_noGH", "E1_heatnet_s_noGH"), ("C1_cascade_s_noGH", "B2_rfdetr_nano"),
         ("C1_cascade_s_noGH", "B1_yolo26n_noGH"), ("C1_cascade_s_noGH", "B1_yolo26n"))


def paired_auroc_grouped(a: dict, b: dict, groups: dict[str, str], n_boot: int = 2000, seed: int = 0) -> dict:
    """AUROC(a) - AUROC(b) on the units both score; bootstrap resamples whole groups (same resamples for a and b).
    a, b: {unit: (score, positive?)}; groups: {unit: group}."""
    ids = sorted(set(a) & set(b))
    xa, xb = np.array([a[k][0] for k in ids]), np.array([b[k][0] for k in ids])
    y = np.array([a[k][1] for k in ids])
    by_group: dict[str, list[int]] = defaultdict(list)
    for i, k in enumerate(ids):
        by_group[groups.get(k, k)].append(i)
    members = list(by_group.values())
    pa, pb = auroc(xa, y), auroc(xb, y)
    rng = np.random.default_rng([seed, 8191])
    diffs = []
    for _ in range(n_boot):
        pick = rng.integers(0, len(members), len(members))
        i = np.fromiter((j for g in pick for j in members[g]), dtype=int)
        d = auroc(xa[i], y[i]) - auroc(xb[i], y[i])
        if d == d:
            diffs.append(d)
    lo, hi = (float(v) for v in np.quantile(diffs, [0.025, 0.975])) if diffs else (float("nan"), float("nan"))
    return {"n_patients": len(ids), "n_groups": len(members), "n_pos": int(y.sum()), "n_neg": int((~y).sum()),
            "auroc_a": pa, "auroc_b": pb, "diff": pa - pb, "ci95": [lo, hi], "n_boot": len(diffs)}


def main_bangladesh(argv: list[str]) -> int:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            pass
    kv = dict(x.split("=", 1) for x in argv if "=" in x)
    n_boot = int(kv.get("NBOOT", 2000))
    rows, _ = collect_runs(discover_states(ROOT))
    units: dict[str, list[tuple[int, dict]]] = defaultdict(list)
    ap: dict[str, list[float]] = defaultdict(list)
    for r in rows:
        exp = r["run"]["exp"]
        if r["run"]["split"] != "loso_BD" or exp not in BD_CONFIGS:
            continue
        us = read_json(Path(r["dir"]) / "units_test.json") or []
        units[exp].append((int(r["run"]["seed"]), {u["unit"]: u for u in us if u.get("slide_label") is not None}))
        site_ap = (((r.get("metrics_test") or {}).get("objects") or {}).get("par") or {}).get("per_site", {}).get(SITE, {})
        if "AP" in site_ap:
            ap[exp].append(float(site_ap["AP"]))
    out: dict = {"site": SITE, "n_boot": n_boot, "configs": {}, "pairs": []}
    md = ["# Bangladesh as an unseen site (generated by tools/external_analysis.py)", "",
          "| configuration | seeds | held-out parasite AP | patient AUROC (seed-averaged) |", "|---|---|---|---|"]
    scores, groups = {}, {}
    for exp in BD_CONFIGS:
        if exp not in units:
            continue
        seed_units = [u for _, u in sorted(units[exp], key=lambda t: t[0])]
        sc = ensemble_scores(seed_units, SITE)
        scores[exp] = sc
        for u in seed_units[0].values():
            groups[u["unit"]] = u.get("group", u["unit"])
        ids = sorted(sc)
        a = auroc(np.array([sc[k][0] for k in ids]), np.array([sc[k][1] for k in ids]))
        aps = ap.get(exp, [])
        out["configs"][exp] = {"seeds": sorted(s for s, _ in units[exp]), "AP": aps, "auroc": a,
                               "AP_mean": float(np.mean(aps)) if aps else None,
                               "AP_sd": float(np.std(aps, ddof=1)) if len(aps) > 1 else None}
        ap_txt = (f"{np.mean(aps) * 100:.1f}" + (f" ± {np.std(aps, ddof=1) * 100:.1f}" if len(aps) > 1 else "")) if aps else "–"
        md.append(f"| {LABELS[exp]} | {','.join(str(s) for s, _ in sorted(units[exp]))} | {ap_txt} | {a:.3f} |")
    md += ["", "| A | B | patients (pos/neg; groups) | AUROC A | AUROC B | A − B [95% CI] |", "|---|---|---|---|---|---|"]
    for a, b in BD_PAIRS:
        if a not in scores or b not in scores:
            continue
        r = paired_auroc_grouped(scores[a], scores[b], groups, n_boot)
        out["pairs"].append({"a": a, "b": b, **r})
        md.append(f"| {LABELS[a]} | {LABELS[b]} | {r['n_patients']} ({r['n_pos']}/{r['n_neg']}; {r['n_groups']}) | "
                  f"{r['auroc_a']:.3f} | {r['auroc_b']:.3f} | {r['diff']:+.3f} [{r['ci95'][0]:+.3f}, {r['ci95'][1]:+.3f}] |")
    d = ROOT / "results" / "diagnostics"
    atomic_write_json(d / "bd_transfer.json", out)
    atomic_write_text(d / "bd_transfer.md", "\n".join(md) + "\n")
    print("\n".join(md))
    return 0


# ======================================================================
# Training without the Ghana source: patient-level AUROC change at the Sudan hospitals.
#
# Question: does training without the Ghana source improve patient-level AUROC at both Sudan hospitals?
# - Score per patient = log10(estimated density + 1), averaged over the seeds being tested (seed ensemble).
# - Per hospital: AUROC(no-Ghana) - AUROC(pooled), paired; 95% CI from 2,000 bootstrap resamples of patients.
# - The CONFIRM seeds (default 1,2; stored as "confirmatory") are reported separately, alongside all available seeds.
# - Decision: "supported" if the difference over these seeds is > 0 with a CI excluding 0 at both hospitals; "supported at one
#   hospital" if at exactly one; otherwise "not supported".
# Run directories must contain run.json and units_sudan.json. Writes <MODEL>.json to REPORT (default
# results/without_ghana/heatnet_s_yolo26n) and prints a markdown table.
# ======================================================================

def load_units(run_dir: Path) -> tuple[dict, dict]:
    run = read_json(run_dir / "run.json")
    units = read_json(run_dir / "units_sudan.json")
    if not run or units is None:
        raise SystemExit(f"{run_dir}: run.json or units_sudan.json missing")
    return run, {u["unit"]: u for u in units if u.get("slide_label") is not None}


def ensemble(runs: list[tuple[dict, dict]], seeds: set[int], site: str) -> tuple[list[str], np.ndarray, np.ndarray]:
    """Patients of `site` scored by the mean log density over the runs whose seed is in `seeds`."""
    chosen = [u for r, u in runs if int(r["seed"]) in seeds]
    if not chosen:
        return [], np.zeros(0), np.zeros(0, bool)
    ids = sorted(k for k, u in chosen[0].items() if u["site"] == site and all(k in c for c in chosen))
    score = np.array([np.mean([log_density(c[k]["est_density"]) for c in chosen]) for k in ids])
    truth = np.array([chosen[0][k]["slide_label"] == 1 for k in ids])
    return ids, score, truth


def paired_difference(a: tuple, b: tuple, n_boot: int, seed: int = 0) -> dict:
    """AUROC(a) - AUROC(b) on the same patients with a patient bootstrap. a, b = (ids, score, truth)."""
    ia, sa, ya = a
    ib, sb, _ = b
    common = sorted(set(ia) & set(ib))
    pa = {k: i for i, k in enumerate(ia)}
    pb = {k: i for i, k in enumerate(ib)}
    xa = np.array([sa[pa[k]] for k in common])
    xb = np.array([sb[pb[k]] for k in common])
    y = np.array([ya[pa[k]] for k in common])
    point_a, point_b = auroc(xa, y), auroc(xb, y)
    rng = np.random.default_rng([seed, 7177])
    diffs = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(common), len(common))
        d = auroc(xa[idx], y[idx]) - auroc(xb[idx], y[idx])
        if d == d:
            diffs.append(d)
    lo, hi = (float(v) for v in np.quantile(diffs, [0.025, 0.975])) if diffs else (float("nan"), float("nan"))
    return {"n_patients": len(common), "n_pos": int(y.sum()), "n_neg": int((~y).sum()), "auroc_nogh": point_a,
            "auroc_pooled": point_b, "diff": point_a - point_b, "ci95": [lo, hi], "n_boot": len(diffs)}


def verdict(res_by_site: dict) -> str:
    excl = [s for s, r in res_by_site.items() if r["diff"] > 0 and r["ci95"][0] > 0]
    if len(excl) == len(res_by_site) and res_by_site:
        return "supported"
    return "supported at one hospital" if len(excl) == 1 else "not supported"


def main_without_ghana(argv: list[str]) -> int:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            pass
    kv = dict(a.split("=", 1) for a in argv if "=" in a)
    pooled = [load_units(Path(d)) for d in kv["POOLED"].split(",") if d]
    nogh = [load_units(Path(d)) for d in kv["NOGH"].split(",") if d]
    for r, _ in pooled:
        assert r["split"] == "pooled", r["run_id"]
    for r, _ in nogh:
        assert r["split"] == "loso_GH", r["run_id"]
    confirm = {int(x) for x in kv.get("CONFIRM", "1,2").split(",")}
    all_seeds = {int(r["seed"]) for r, _ in pooled} & {int(r["seed"]) for r, _ in nogh}
    n_boot = int(kv.get("NBOOT", 2000))
    out = {"model": kv.get("MODEL", "?"), "seeds_available": sorted(all_seeds), "sets": {}}
    lines = [f"### Without Ghana ({out['model']}): AUROC(no Ghana) − AUROC(pooled) at the Sudan hospitals; seed-ensemble scores,"
             " patient bootstrap", "", "| seeds | site | patients (pos/neg) | AUROC no-Ghana | AUROC pooled | "
             "difference [95% CI] | verdict |", "|---|---|---|---|---|---|---|"]
    for name, seeds in (("confirmatory", confirm & all_seeds), ("all", all_seeds)):
        if not seeds:
            out["sets"][name] = {"seeds": [], "verdict": "no runs"}
            continue
        res = {s: paired_difference(ensemble(nogh, seeds, s), ensemble(pooled, seeds, s), n_boot) for s in SITES}
        v = verdict(res)
        out["sets"][name] = {"seeds": sorted(seeds), "sites": res, "verdict": v}
        for s, r in res.items():
            lines.append(f"| {name} {sorted(seeds)} | {s} | {r['n_patients']} ({r['n_pos']}/{r['n_neg']}) | "
                         f"{r['auroc_nogh']:.3f} | {r['auroc_pooled']:.3f} | {r['diff']:+.3f} "
                         f"[{r['ci95'][0]:+.3f}, {r['ci95'][1]:+.3f}] | {v} |")
    report = Path(kv.get("REPORT", ROOT / "results" / "without_ghana" / "heatnet_s_yolo26n"))
    report.mkdir(parents=True, exist_ok=True)
    atomic_write_json(report / f"{out['model']}.json", out)
    print("\n".join(lines))
    return 0


# ======================================================================
# Patient-level AUROC of each model on its own, with a 95% CI, in the four external settings (for the size figure).
#
# Models: HeatNet-S, YOLO26n and RF-DETR-N trained on all sources (at Bangladesh: on Uganda and Ghana, Bangladesh held out).
# The estimator is the one of the paired comparisons: each patient's (sample's) score is the log estimated density averaged
# over the model's seeds, and the bootstrap resamples the same units as there (patients at the Sudan hospitals; folders
# sharing a sample code at Bangladesh; sample clusters at UCL). Each point estimate is checked against the AUROC that the
# paired-comparison files already hold for that model, so the figure cannot disagree with the tables. Nothing is fitted.
# Writes results/diagnostics/size_auroc.{json,md}.
# ======================================================================

MODELS = (("E1_heatnet_s", "HeatNet-S"), ("B1_yolo26n", "YOLO26n"), ("B2_rfdetr_nano", "RF-DETR-N"))
SETTINGS = (("SD-GS", "Sudan GS", "pooled", "units_sudan.json"), ("SD-SOR", "Sudan SOR", "pooled", "units_sudan.json"),
            ("BD", "Bangladesh held out", "loso_BD", "units_test.json"), ("UCL", "UCL", "pooled", "units_ucl.json"))
DIAG = ROOT / "results" / "diagnostics"


def auroc_ci(scores: dict[str, tuple[float, bool]], groups: dict[str, str] | None = None, n_boot: int = 2000,
             seed: int = 0) -> dict:
    """AUROC of {unit: (score, positive?)} with a percentile 95% CI from a bootstrap over groups (each unit its own
    group when `groups` is None)."""
    ids = sorted(scores)
    x = np.array([scores[k][0] for k in ids])
    y = np.array([scores[k][1] for k in ids])
    by_group: dict[str, list[int]] = defaultdict(list)
    for i, k in enumerate(ids):
        by_group[(groups or {}).get(k, k)].append(i)
    members = list(by_group.values())
    rng = np.random.default_rng([seed, 6007])
    boots = []
    for _ in range(n_boot):
        i = np.fromiter((j for g in rng.integers(0, len(members), len(members)) for j in members[g]), dtype=int)
        v = auroc(x[i], y[i])
        if v == v:
            boots.append(v)
    lo, hi = (float(q) for q in np.quantile(boots, [0.025, 0.975])) if boots else (float("nan"), float("nan"))
    return {"auroc": float(auroc(x, y)), "ci95": [lo, hi], "n": len(ids), "n_pos": int(y.sum()),
            "n_neg": int((~y).sum()), "n_groups": len(members), "n_boot": len(boots)}


def reference_aurocs() -> dict[tuple[str, str], float]:
    """{(setting, model): AUROC} from the paired-comparison files that the tables are built from."""
    ref: dict[tuple[str, str], float] = {}
    for p in (read_json(DIAG / "sudan_auroc_pairs.json") or {}).get("pairs") or []:
        for site, r in p["sites"].items():
            for side, cfg in (("auroc_a", p["a"]), ("auroc_b", p["b"])):
                exp, split = cfg.split("/")
                if split == "pooled":
                    ref[(site, exp)] = r[side]
    for exp, c in ((read_json(DIAG / "bd_transfer.json") or {}).get("configs") or {}).items():
        ref[("BD", exp)] = c["auroc"]
    for cfg, c in ((read_json(DIAG / "ucl_external.json") or {}).get("configs") or {}).items():
        exp, split = cfg.split("/")
        if split == "pooled":
            ref[("UCL", exp)] = c["auroc_ensemble"]
    return ref


def main_size_auroc(argv: list[str]) -> int:
    kv = dict(a.split("=", 1) for a in argv if "=" in a)
    n_boot = int(kv.get("NBOOT", 2000))
    rows, _ = collect_runs(discover_states(ROOT))
    agg = aggregate(rows)
    units: dict[tuple[str, str], list[tuple[int, dict]]] = defaultdict(list)
    files = {(sp, fname) for _s, _n, sp, fname in SETTINGS if fname != "units_ucl.json"}
    for r in rows:  # Sudan and Bangladesh: the run copies the tables use
        exp, split = r["run"]["exp"], r["run"]["split"]
        for sp, fname in files:
            if split == sp and exp in dict(MODELS) and r.get("dir"):
                us = read_json(Path(r["dir"]) / fname)
                if us:
                    units[(fname, exp)].append((int(r["run"]["seed"]), {u["unit"]: u for u in us}))
    from ucl_analysis import find_runs  # UCL: the evaluated copies, found as tools/ucl_analysis.py finds them

    for exp, _name in MODELS:
        for seed, d in sorted(find_runs(ROOT).get((exp, "pooled"), {}).items()):
            us = read_json(d / "units_ucl.json")
            if us:
                units[("units_ucl.json", exp)].append((int(seed), {u["unit"]: u for u in us}))
    ref = reference_aurocs()
    out = {"n_boot": n_boot, "models": {}, "settings": {}}
    for exp, name in MODELS:
        params = (agg.get((exp, "pooled")) or {}).get("params")
        out["models"][exp] = {"name": name, "params": params[0] if params else None}
    problems = []
    md = ["# Patient-level AUROC of each model, by external setting (generated by tools/external_analysis.py)", "",
          "| setting | model | params (M) | seeds | units (pos/neg; groups) | AUROC [95% CI] |", "|---|---|---|---|---|---|"]
    for site, sname, _sp, fname in SETTINGS:
        out["settings"][site] = {"name": sname, "models": {}}
        for exp, name in MODELS:
            seeds = sorted(units.get((fname, exp), []), key=lambda t: t[0])
            if not seeds:
                continue
            su = [u for _, u in seeds]
            sc = ensemble_scores(su, site)
            groups = None if site.startswith("SD-") else {k: u.get("group", k) for k, u in su[0].items()}
            r = auroc_ci(sc, groups, n_boot)
            r["seeds"] = [s for s, _ in seeds]
            exp_ref = ref.get((site, exp))
            r["matches_tables"] = exp_ref is not None and abs(exp_ref - r["auroc"]) < 5e-4
            if not r["matches_tables"]:
                problems.append(f"{sname} {name}: {r['auroc']:.4f} vs tables {exp_ref}")
            out["settings"][site]["models"][exp] = r
            p = out["models"][exp]["params"]
            md.append(f"| {sname} | {name} | {p / 1e6:.2f} | {','.join(map(str, r['seeds']))} | {r['n']} ({r['n_pos']}/"
                      f"{r['n_neg']}; {r['n_groups']}) | {r['auroc']:.3f} [{r['ci95'][0]:.3f}, {r['ci95'][1]:.3f}] |")
    out["problems"] = problems
    md += ["", "Point estimates match the paired-comparison files: " + ("yes" if not problems else "NO: " + "; ".join(problems))]
    atomic_write_json(DIAG / "size_auroc.json", out)
    atomic_write_text(DIAG / "size_auroc.md", "\n".join(md) + "\n")
    print("\n".join(md))
    return 1 if problems else 0


COMMANDS = {
    "sudan": main_sudan, "bangladesh": main_bangladesh, "without-ghana": main_without_ghana, "size-auroc": main_size_auroc,
}


def main(argv: list[str]) -> int:
    if not argv or argv[0] not in COMMANDS:
        raise SystemExit(__doc__)
    return COMMANDS[argv[0]](argv[1:])


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
