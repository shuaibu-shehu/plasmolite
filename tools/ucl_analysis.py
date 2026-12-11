"""UCL thick films as an external test of frozen runs. CPU only; nothing is fitted.

    python tools/ucl_analysis.py [NBOOT=2000] [INDEX=<.../external/ucl_v1/cache/index.jsonl>]

Reads, for every evaluated run (results/kaggle/**/plasmolite_state/runs/<run>/), units_ucl.json, metrics_ucl.json,
analysis.json and units_sudan.json, plus pred_ucl.npz and the UCL cache index for the object-level AP.
1. Integrity checks (reported first): the frozen analysis behind each UCL evaluation is the one behind its Sudan
   numbers; every run scored the same samples and the same number of fields; three seeds per configuration.
2. The 14 comparisons (Q1 Ghana effect for six models, Q2 second stage, Q3 against the pretrained
   detectors): sample score = log10(estimated density + 1) averaged over seeds; AUROC difference on the same samples;
   95% CI from a bootstrap over base-id clusters (repeat samples together). The Sudan counterpart of each comparison
   is recomputed from the same run copies with the same scores (patient bootstrap per hospital, as tools/external_analysis.py).
   "replicated": Sudan shows the same direction at both hospitals (both CIs exclude 0) and UCL shows it too.
3. Descriptive, mean over seeds: sensitivity/specificity at the frozen threshold, referral, sensitivity by density
   band, density agreement, gate pass rate, predicted WBCs per field, P. vivax calls, and parasite/WBC AP on the
   annotated fields with IGNORE and crowd regions removed (detections and labels centred inside them are dropped).
4. Input scale 0.5, kept apart from the 14: Q4 = HeatNet-S at input scale 0.5 - at 0.75 (both pooled), same score,
   bootstrap and rule.
Writes results/diagnostics/ucl_external.{json,md}.
"""

from __future__ import annotations

import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tools"))

import numpy as np

from external_analysis import (
    ensemble_scores,
    mean_over_seeds,
    paired_auroc,
    paired_auroc_grouped,
    subgroup_counts,
)
from plasmolite.eval.metrics import (
    auroc,
    average_precision,
    collect,
)
from plasmolite.infer import load_pack
from plasmolite.utils import atomic_write_json, atomic_write_text, read_json, read_jsonl

SITE = "UCL"
SUDAN = ("SD-GS", "SD-SOR")
MODELS = (("E1_heatnet_s", "HeatNet-S"), ("C1_cascade_s", "HeatNet-S + second stage"),
          ("A1_mnv4_scratch", "MobileNetV4 heatmap, scratch"), ("A2_mnv4_imagenet", "MobileNetV4 heatmap, ImageNet"),
          ("B1_yolo26n", "YOLO26n"), ("B2_rfdetr_nano", "RF-DETR-N"))
SPLITS = ("pooled", "loso_GH")
CONFIGS = tuple((m, s) for m, _ in MODELS for s in SPLITS)
LABEL = dict(MODELS)
PAIRS = (
    *[("Q1", (m, "loso_GH"), (m, "pooled")) for m, _ in MODELS],
    ("Q2", ("C1_cascade_s", "pooled"), ("E1_heatnet_s", "pooled")),
    ("Q2", ("C1_cascade_s", "loso_GH"), ("E1_heatnet_s", "loso_GH")),
    *[("Q3", a, (b, "pooled")) for a in (("E1_heatnet_s", "pooled"), ("E1_heatnet_s", "loso_GH"),
                                         ("C1_cascade_s", "loso_GH")) for b in ("B1_yolo26n", "B2_rfdetr_nano")],
)
SCALE_CFG = ("ABL_scale050", "pooled")
SCALE_CHECK = ("Q4", SCALE_CFG, ("E1_heatnet_s", "pooled"))
LABEL[SCALE_CFG[0]] = "HeatNet-S at input scale 0.5"


def _relative(path: Path) -> str:
    """A path inside the repository as a portable relative path (no local directory names in the outputs)."""
    try:
        return Path(path).resolve().relative_to(ROOT).as_posix()
    except ValueError:
        return Path(path).name


def name(cfg: tuple[str, str]) -> str:
    return f"{LABEL.get(cfg[0], cfg[0])} ({'all sources' if cfg[1] == 'pooled' else 'no Ghana'})"


def verdict(ci: list[float]) -> str:
    lo, hi = ci
    return "higher" if lo > 0 else "lower" if hi < 0 else "no difference"


def replication(sudan: dict[str, dict], ucl: dict) -> str:
    vs = {verdict(s["ci95"]) for s in sudan.values()} if sudan else set()
    if len(vs) != 1 or vs == {"no difference"}:
        return "Sudan: " + (" / ".join(verdict(sudan[h]["ci95"]) for h in SUDAN if h in sudan) or "n/a")
    v = vs.pop()
    return "replicated" if verdict(ucl["ci95"]) == v else "not replicated"


# ------------------------------------------------------------------------------------------------ runs
def find_runs(root: Path) -> dict[tuple[str, str], dict[int, Path]]:
    """{(exp, split): {seed: run dir}} for every run copy with a UCL evaluation; duplicates must be identical."""
    out: dict[tuple[str, str], dict[int, Path]] = defaultdict(dict)
    for f in sorted((root / "results" / "kaggle").glob("**/plasmolite_state/runs/*/units_ucl.json")):
        d = f.parent
        run = read_json(d / "run.json") or {}
        key = (run.get("exp"), run.get("split"))
        if key not in CONFIGS and key != SCALE_CFG:
            continue
        seed = int(run["seed"])
        if seed in out[key]:
            if read_json(out[key][seed] / "units_ucl.json") != read_json(f):
                raise ValueError(f"two different UCL evaluations of {run['run_id']}: {out[key][seed]} and {d}")
            continue
        out[key][seed] = d
    return dict(out)


def config_keys(root: Path) -> dict[str, str]:
    from plasmolite.pipeline.config import expand_runs, load_config

    return {r["run_id"]: r["key"] for r in expand_runs(load_config(root / "configs" / "pipeline.yaml"))}


def sudan_reference(root: Path, keys: dict[str, str]) -> tuple[dict[str, dict], list[str]]:
    """{run_id: {"hash", "units"}} from every local copy trained under the current key that holds the run's Sudan
    metrics and units (the copies behind the Sudan numbers; some evaluated copies are slim and lack them).
    All such copies must agree; a disagreement is a problem (two models or two analyses under one key)."""
    import hashlib

    ref: dict[str, dict] = {}
    problems: list[str] = []
    for f in sorted((root / "results" / "kaggle").glob("**/plasmolite_state/runs/*/units_sudan.json")):
        d = f.parent
        run = read_json(d / "run.json") or {}
        rid = run.get("run_id")
        tk = ((read_json(d / "ledger.json") or {}).get("stages", {}).get("train") or {}).get("key")
        m = read_json(d / "metrics_sudan.json") or {}
        if not rid or tk != keys.get(rid) or not m.get("analysis_hash"):
            continue
        cur = {"hash": m["analysis_hash"], "md5": hashlib.md5(f.read_bytes()).hexdigest(), "units": f}
        old = ref.setdefault(rid, cur)
        if (old["hash"], old["md5"]) != (cur["hash"], cur["md5"]):
            problems.append(f"{rid}: Sudan copies disagree ({old['units'].parts[-6]} vs {d.parts[-4]})")
    return ref, problems


def integrity(runs: dict, root: Path = ROOT, keys: dict[str, str] | None = None) -> dict:
    """Checks that must pass before any result is read: the frozen analysis of every UCL evaluation is the
    one behind the run's Sudan numbers (all current-key copies agree), every run scored the same samples and fields,
    and every configuration has seeds 0-2."""
    keys = keys if keys is not None else config_keys(root)
    ref, problems = sudan_reference(root, keys)
    n_fields, unit_sets = {}, {}
    for cfg, seeds in sorted(runs.items()):
        if sorted(seeds) != [0, 1, 2]:
            problems.append(f"{cfg}: seeds {sorted(seeds)} (expected 0-2)")
        for _s, d in sorted(seeds.items()):
            m = read_json(d / "metrics_ucl.json") or {}
            rid = (read_json(d / "run.json") or {}).get("run_id", d.name)
            tk = ((read_json(d / "ledger.json") or {}).get("stages", {}).get("train") or {}).get("key")
            if tk != keys.get(rid):
                problems.append(f"{rid}: evaluated copy trained under key {tk}, configuration key {keys.get(rid)}")
            want = (ref.get(rid) or {}).get("hash")
            if not m.get("analysis_hash") or m.get("analysis_hash") != want:
                problems.append(f"{rid}: UCL analysis hash {m.get('analysis_hash')} != Sudan reference {want}")
            n_fields[d.name] = m.get("n_fields")
            unit_sets[d.name] = frozenset(u["unit"] for u in read_json(d / "units_ucl.json") or []
                                          if u.get("slide_label") is not None)
    if len(set(n_fields.values())) > 1:
        problems.append(f"runs scored different numbers of fields: {sorted(set(n_fields.values()))}")
    if len(set(unit_sets.values())) > 1:
        problems.append("runs scored different sample sets")
    return {"ok": not problems, "problems": problems, "n_runs": len(n_fields),
            "n_fields": sorted({v for v in n_fields.values() if v is not None}),
            "n_samples": sorted({len(v) for v in unit_sets.values()})}


def seed_units(runs: dict, cfg: tuple[str, str], fname: str, sudan_ref: dict | None = None) -> list[dict]:
    """Per-seed {unit: row}. Sudan units come from the reference copy (`sudan_ref`) when given."""
    out = []
    for _, d in sorted(runs.get(cfg, {}).items()):
        path = d / fname
        if sudan_ref is not None and fname == "units_sudan.json":
            rid = (read_json(d / "run.json") or {}).get("run_id", d.name)
            path = (sudan_ref.get(rid) or {}).get("units") or path
        out.append({u["unit"]: u for u in read_json(path) or []})
    return out


# ------------------------------------------------------------------------------------------------ AP
def _inside(xy: np.ndarray, boxes: list[list]) -> np.ndarray:
    if not len(boxes) or not len(xy):
        return np.zeros(len(xy), bool)
    b = np.asarray([x[:4] for x in boxes], float)
    x, y = xy[:, :1], xy[:, 1:2]
    return ((x >= b[:, 0]) & (x <= b[:, 2]) & (y >= b[:, 1]) & (y <= b[:, 3])).any(axis=1)


def ap_with_ignore(pack: dict, recs: list[dict], cls: int, radius_min: float, radius_frac: float) -> dict:
    """AP on annotated fields; detections and labels whose centre lies in an ignore/crowd region are dropped."""
    by_id = {r["id"]: r for r in recs if r.get("annotated")}
    ids, dets, ptr, frecs = [], [], [0], []
    for i, rid in enumerate(pack["ids"]):
        rec = by_id.get(str(rid))
        if rec is None:
            continue
        ign = rec.get("ignore_c") or []
        d = pack["det"][pack["ptr"][i] : pack["ptr"][i + 1]]
        d = d[~_inside(d[:, 1:3].astype(float), ign)] if len(d) else d
        objs = np.asarray(rec.get("objs_c") or [], float).reshape(-1, 6)
        objs = objs[~_inside(objs[:, 1:3], ign)] if len(objs) else objs
        frecs.append({**rec, "objs_c": objs.tolist()})
        ids.append(str(rid))
        dets.append(d)
        ptr.append(ptr[-1] + len(d))
    fpack = {"ids": np.asarray(ids), "ptr": np.asarray(ptr, np.int64),
             "det": np.concatenate(dets) if dets and ptr[-1] else np.zeros((0, 6), np.float32)}
    c = collect(fpack, frecs, cls, radius_min, radius_frac)
    return {"AP": average_precision(c["scores"], c["tp"], c["n_gt"])[0] if c["n_gt"] else float("nan"),
            "n_gt": int(c["n_gt"]), "n_fields": len(frecs)}


# ------------------------------------------------------------------------------------------------ main
def _mean_sd(v: list[float]) -> dict:
    v = [x for x in v if x is not None and np.isfinite(x)]
    return {"mean": float(np.mean(v)) if v else float("nan"), "sd": float(np.std(v, ddof=1)) if len(v) > 1 else 0.0,
            "n": len(v), "values": v}


def describe(runs: dict, cfg: tuple[str, str], index: list[dict] | None) -> dict:
    seeds = sorted(runs.get(cfg, {}))
    per_seed_units = seed_units(runs, cfg, "units_ucl.json")
    ens = ensemble_scores(per_seed_units, SITE) if per_seed_units else {}
    y = np.array([v[1] for v in ens.values()])
    x = np.array([v[0] for v in ens.values()])
    out = {"seeds": seeds, "n_samples": len(ens), "n_pos": int(y.sum()) if len(y) else 0,
           "auroc_ensemble": auroc(x, y) if len(ens) else float("nan")}
    rows = defaultdict(list)
    for s in seeds:
        d = runs[cfg][s]
        m = read_json(d / "metrics_ucl.json") or {}
        p = m.get("patients") or {}
        rows["auroc"].append(p.get("auroc"))
        rows["sensitivity"].append((p.get("all") or {}).get("sensitivity"))
        rows["specificity"].append((p.get("all") or {}).get("specificity"))
        rows["referral"].append(p.get("referral_rate"))
        rows["within_25pct"].append((p.get("density") or {}).get("within_25pct"))
        rows["median_ratio"].append((p.get("density") or {}).get("median_ratio"))
        rows["gate_pass"].append(((m.get("by_site") or {}).get(SITE) or {}).get("gate_pass_rate"))
        us = [u for u in read_json(d / "units_ucl.json") or [] if u.get("slide_label") is not None]
        rows["wbc_per_field"].append(float(np.median([u["wbc"] / max(u["n_fields_ok"], 1) for u in us])) if us else None)
        det = [u for u in us if u["slide_label"] == 1 and u.get("pred") == 1 and np.isfinite(u.get("p_pv", np.nan))]
        rows["share_called_vivax"].append(float(np.mean([u["p_pv"] >= 0.5 for u in det])) if det else None)
        if index is not None and (d / "pred_ucl.npz").exists():
            a = (read_json(d / "analysis.json") or {}).get("analysis") or {}
            rmin, rfrac = a.get("radius_min", {"par": 8.0, "wbc": 16.0}), float(a.get("radius_frac", 0.5))
            pack = load_pack(d / "pred_ucl.npz")
            rows["AP_par"].append(ap_with_ignore(pack, index, 0, float(rmin["par"]), rfrac)["AP"] * 100)
            rows["AP_wbc"].append(ap_with_ignore(pack, index, 1, float(rmin["wbc"]), rfrac)["AP"] * 100)
    out.update({k: _mean_sd(v) for k, v in rows.items()})
    out["by_band"] = mean_over_seeds([subgroup_counts(list(u.values()), SITE) for u in per_seed_units])
    return out


def compare(runs: dict, a: tuple[str, str], b: tuple[str, str], n_boot: int, sudan_ref: dict | None = None) -> dict:
    ua, ub = seed_units(runs, a, "units_ucl.json"), seed_units(runs, b, "units_ucl.json")
    if not ua or not ub:
        return {"missing": [c for c, u in ((a, ua), (b, ub)) if not u]}
    sa, sb = ensemble_scores(ua, SITE), ensemble_scores(ub, SITE)
    groups = {k: u["group"] for k, u in ua[0].items()}
    res = {"ucl": paired_auroc_grouped(sa, sb, groups, n_boot=n_boot)}
    res["ucl"]["verdict"] = verdict(res["ucl"]["ci95"])
    sud_a = seed_units(runs, a, "units_sudan.json", sudan_ref)
    sud_b = seed_units(runs, b, "units_sudan.json", sudan_ref)
    res["sudan"] = {}
    if all(sud_a) and all(sud_b) and sud_a and sud_b:
        for h in SUDAN:
            r = paired_auroc(ensemble_scores(sud_a, h), ensemble_scores(sud_b, h), n_boot=n_boot)
            r["verdict"] = verdict(r["ci95"])
            res["sudan"][h] = r
    res["replication"] = replication(res["sudan"], res["ucl"])
    return res


def fmt(v: float, nd: int = 3, signed: bool = False) -> str:
    if v is None or not np.isfinite(v):
        return "–"
    return f"{v:+.{nd}f}" if signed else f"{v:.{nd}f}"


def main(argv: list[str]) -> int:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except AttributeError:
            pass
    args = dict(a.split("=", 1) for a in argv if "=" in a)
    n_boot = int(args.get("NBOOT", 2000))
    idx_path = Path(args["INDEX"]) if "INDEX" in args else next(iter(sorted((ROOT / "results" / "kaggle").glob(
        "**/plasmolite_state/external/ucl_v1/cache/index.jsonl"))), None)
    index = list(read_jsonl(idx_path)) if idx_path and Path(idx_path).exists() else None
    runs = find_runs(ROOT)
    chk = integrity(runs)
    ref, _ = sudan_reference(ROOT, config_keys(ROOT))
    res = {"spec": "14 comparisons", "integrity": chk,
           "index": _relative(idx_path) if index is not None else None, "n_boot": n_boot,
           "configs": {f"{m}/{s}": describe(runs, (m, s), index) for m, s in CONFIGS},
           "pairs": [{"q": q, "a": f"{a[0]}/{a[1]}", "b": f"{b[0]}/{b[1]}", **compare(runs, a, b, n_boot, ref)}
                     for q, a, b in PAIRS]}
    q, a, b = SCALE_CHECK
    res["scale_check"] = {"spec": "input scale 0.5 vs 0.75",
                          "config": describe(runs, SCALE_CFG, index) if SCALE_CFG in runs else None,
                          "pair": {"q": q, "a": f"{a[0]}/{a[1]}", "b": f"{b[0]}/{b[1]}",
                                   **compare(runs, a, b, n_boot, ref)}}
    out = ROOT / "results" / "diagnostics"
    atomic_write_json(out / "ucl_external.json", res)
    md = ["# UCL thick films: external test of frozen runs (generated by tools/ucl_analysis.py)", "",
          f"Integrity: {'OK' if chk['ok'] else 'PROBLEMS'}; runs {chk['n_runs']}; fields per run {chk['n_fields']}; "
          f"samples per run {chk['n_samples']}" + ("" if chk["ok"] else "".join(f"\n- {p}" for p in chk["problems"])),
          "", "## Comparisons (sample AUROC, seed-averaged scores; 95% CI over base-id clusters)", "",
          "| Q | A | B | samples (pos/neg) | AUROC A | AUROC B | A − B [95% CI] | UCL | Sudan GS | Sudan SOR | |",
          "|---|---|---|---|---|---|---|---|---|---|---|"]
    for p in res["pairs"]:
        if "ucl" not in p:
            md.append(f"| {p['q']} | {p['a']} | {p['b']} | missing: {p.get('missing')} | | | | | | | |")
            continue
        u = p["ucl"]
        sud = [f"{fmt(p['sudan'][h]['diff'], signed=True)} ({p['sudan'][h]['verdict']})" if h in p["sudan"] else "–"
               for h in SUDAN]
        md.append(f"| {p['q']} | {name(tuple(p['a'].split('/')))} | {name(tuple(p['b'].split('/')))} | "
                  f"{u['n_patients']} ({u['n_pos']}/{u['n_neg']}) | {fmt(u['auroc_a'])} | {fmt(u['auroc_b'])} | "
                  f"{fmt(u['diff'], signed=True)} [{fmt(u['ci95'][0], signed=True)}, {fmt(u['ci95'][1], signed=True)}]"
                  f" | {u['verdict']} | {sud[0]} | {sud[1]} | {p['replication']} |")
    md += ["", "## Per configuration (mean ± sd over seeds; AUROC also with seed-averaged scores)", "",
           "| configuration | seeds | AUROC (ensemble) | AUROC (per seed) | sensitivity | specificity | referred | "
           "density within ±25% | gate pass | WBC/field | AP parasite | AP WBC |",
           "|---|---|---|---|---|---|---|---|---|---|---|---|"]

    def ms(c: dict, key: str, pct: bool = False) -> str:
        v = c.get(key) or {}
        if not v.get("n"):
            return "–"
        return f"{v['mean'] * 100:.1f} ± {v['sd'] * 100:.1f}" if pct else f"{v['mean']:.3f} ± {v['sd']:.3f}"

    for k, c in res["configs"].items():
        md.append(f"| {name(tuple(k.split('/')))} | {','.join(map(str, c['seeds']))} | {fmt(c['auroc_ensemble'])} | "
                  f"{ms(c, 'auroc')} | {ms(c, 'sensitivity', True)} | {ms(c, 'specificity', True)} | "
                  f"{ms(c, 'referral', True)} | {ms(c, 'within_25pct', True)} | {ms(c, 'gate_pass', True)} | "
                  f"{(c.get('wbc_per_field') or {}).get('mean', float('nan')):.1f} | "
                  f"{(c.get('AP_par') or {}).get('mean', float('nan')):.1f} | "
                  f"{(c.get('AP_wbc') or {}).get('mean', float('nan')):.1f} |")
    sc = res["scale_check"]
    p, c = sc["pair"], sc["config"]
    md += ["", "## Input scale 0.5 vs the deployed 0.75 (HeatNet-S, all sources; not one of the 14)", ""]
    if "ucl" not in p:
        md.append(f"Not evaluated yet: missing {p.get('missing')}.")
    else:
        u = p["ucl"]
        sud = "; ".join(f"{h} {fmt(p['sudan'][h]['diff'], signed=True)} ({p['sudan'][h]['verdict']})"
                        for h in SUDAN if h in p["sudan"])
        md.append(f"Q4 A − B on {u['n_patients']} samples ({u['n_pos']}/{u['n_neg']}): AUROC {fmt(u['auroc_a'])} vs "
                  f"{fmt(u['auroc_b'])}, difference {fmt(u['diff'], signed=True)} [{fmt(u['ci95'][0], signed=True)}, "
                  f"{fmt(u['ci95'][1], signed=True)}] ({u['verdict']}); Sudan: {sud}; **{p['replication']}**.")
    if c:
        md.append(f"Scale 0.5, seeds {','.join(map(str, c['seeds']))}: AP parasite "
                  f"{(c.get('AP_par') or {}).get('mean', float('nan')):.1f} ± "
                  f"{(c.get('AP_par') or {}).get('sd', float('nan')):.1f}; sensitivity {ms(c, 'sensitivity', True)}; "
                  f"specificity {ms(c, 'specificity', True)}; referred {ms(c, 'referral', True)}.")
    atomic_write_text(out / "ucl_external.md", "\n".join(md) + "\n")
    print("\n".join(md))
    return 0 if chk["ok"] else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
