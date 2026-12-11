"""Analyses of finished runs from their saved predictions (CPU; nothing is retrained).

    python tools/run_analysis.py commission STATE=<plasmolite_state> [RUNS=<ids>] [EXT=<dir>]
        decision threshold re-estimated from local negative control patients at the Sudan hospitals
    python tools/run_analysis.py compare A=<run dir> B=<run dir> [DATA=<.../data/v2>] [NBOOT=2000]
        paired difference in parasite AP between two models on the same test fields
    python tools/run_analysis.py ablate STATE=<plasmolite_state> [RUNS=<ids>]
        calibration-method and quality-gate variants
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tools"))

from plasmolite.eval.analyze import (
    evaluate,
    fit_analysis,
)
from plasmolite.eval.commission import (
    commission_by_site,
    subpack,
)
from plasmolite.eval.metrics import paired_ap_difference
from plasmolite.infer import load_pack
from plasmolite.utils import (
    atomic_write_json,
    atomic_write_text,
    find_data,
    read_json,
    read_jsonl,
)

# ======================================================================
# Commissioning at the external hospitals from saved predictions (CPU; no Kaggle quota).
#
# For every run that has `pred_sudan.npz` and `analysis.json`: frozen threshold (m = 0) and thresholds re-estimated from
# m in {1, 2, 4} negative control patients of the same hospital (20 disjoint draws each). Writes
# `commissioning_sudan.json` into the run directory and `<state>/report/commissioning_sudan.md`.
# ======================================================================

def _ext_index(explicit: str | None) -> Path:
    cands = [Path(explicit)] if explicit else []
    cands += sorted((ROOT / "results" / "kaggle").glob("plasmolite-sudan*/plasmolite_state/external/sudan_v2"))
    for c in cands:
        for p in (c / "cache" / "index.jsonl", c / "index.jsonl", c):
            if p.is_file():
                return p
    raise SystemExit("external index not found; pass EXT=<.../external/sudan_v2>")


def _p(v) -> str:
    return "" if v is None else f"{float(v) * 100:.1f}"


def main_commission(argv: list[str]) -> int:
    for stream in (sys.stdout, sys.stderr):  # Windows consoles default to cp1252; tables use non-ASCII signs
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            pass
    kv = dict(a.split("=", 1) for a in argv if "=" in a)
    state = Path(kv.get("STATE", ROOT / "results" / "kaggle" / "plasmolite-pipeline" / "plasmolite_state"))
    recs = list(read_jsonl(_ext_index(kv.get("EXT"))))
    ms = tuple(int(x) for x in kv.get("M", "1,2,4").split(","))
    draws = int(kv.get("DRAWS", 20))
    only = [x for x in kv.get("RUNS", "").split(",") if x]
    md = ["# Commissioning at the external hospitals (CPU, from saved predictions)\n",
          "m = negative control patients of the same hospital whose fields re-estimate the false-positive floor; each draw "
          "is scored on all other patients. m = 0 is the frozen development threshold. Generated — do not edit.\n",
          "| run | site | m | tau /uL | sens % | spec % | referred % | sens accepted % | spec accepted % |",
          "|---|---|---|---|---|---|---|---|---|"]
    done = 0
    for rd in sorted((state / "runs").glob("*")):
        run = read_json(rd / "run.json")
        if not run or (only and run.get("run_id") not in only) or not (rd / "pred_sudan.npz").exists():
            continue
        res = commission_by_site(load_pack(rd / "pred_sudan.npz"), recs, read_json(rd / "analysis.json"), ms, draws,
                                 seed=int(run.get("seed", 0)))
        atomic_write_json(rd / "commissioning_sudan.json", {"run_id": run["run_id"], "ms": list(ms), "draws": draws,
                                                            "sites": res})
        for site, r in res.items():
            f = r["frozen"]
            md.append(f"| {run['run_id']} | {site} | 0 | {f['tau'] if f['tau'] is None else round(f['tau'])} | "
                      f"{_p(f['sensitivity'])} | {_p(f['specificity'])} | {_p(f['referral_rate'])} | "
                      f"{_p(f['accepted_sensitivity'])} | {_p(f['accepted_specificity'])} |")
            for m, v in r["m"].items():
                if "mean" not in v:
                    continue
                mu = v["mean"]
                md.append(f"| {run['run_id']} | {site} | {m} | {round(mu['tau']) if mu['tau'] is not None else ''} | "
                          f"{_p(mu['sensitivity'])} | {_p(mu['specificity'])} | {_p(mu['referral_rate'])} | "
                          f"{_p(mu['accepted_sensitivity'])} | {_p(mu['accepted_specificity'])} |")
        done += 1
    text = "\n".join(md) + "\n"
    (state / "report").mkdir(parents=True, exist_ok=True)
    atomic_write_text(state / "report" / "commissioning_sudan.md", text)
    print(text)
    print(f"commission: {done} run(s)")
    return 0 if done else 1


# ======================================================================
# Paired comparison of two runs on the same test fields (CPU).
#
# Site-mean AP of A minus B for parasites and WBCs with a paired cluster-bootstrap 95% CI (leakage groups resampled
# within each site), and the non-inferiority verdict at a margin of -0.03 for parasites. The two run
# directories may come from different Kaggle accounts as long as they used the same split. Writes
# `paired_<A>__vs__<B>.json` next to run A and prints a markdown table.
# ======================================================================

def _index(explicit: str | None) -> Path:
    if explicit and (Path(explicit) / "cache" / "index.jsonl").is_file():
        return Path(explicit) / "cache" / "index.jsonl"
    return find_data(ROOT) / "cache" / "index.jsonl"


def main_compare(argv: list[str]) -> int:
    for stream in (sys.stdout, sys.stderr):  # Windows consoles default to cp1252; tables use non-ASCII signs
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            pass
    kv = dict(a.split("=", 1) for a in argv if "=" in a)
    if "A" not in kv or "B" not in kv:
        raise SystemExit(__doc__)
    da, db = Path(kv["A"]), Path(kv["B"])
    ra, rb = read_json(da / "run.json"), read_json(db / "run.json")
    if ra["split"] != rb["split"]:
        raise SystemExit(f"runs use different splits: {ra['split']} vs {rb['split']}")
    pa, pb = load_pack(da / "pred_test.npz"), load_pack(db / "pred_test.npz")
    ids = {str(i) for i in pa["ids"]} & {str(i) for i in pb["ids"]}
    recs = [r for r in read_jsonl(_index(kv.get("DATA"))) if r["id"] in ids]
    acfg = (read_json(da / "analysis.json") or {}).get("analysis", {})
    rmin = acfg.get("radius_min", {"par": 8.0, "wbc": 16.0})
    out = {"run_a": ra["run_id"], "run_b": rb["run_id"], "split": ra["split"], "n_common_fields": len(ids), "classes": {}}
    lines = [f"### {ra['run_id']} minus {rb['run_id']} ({ra['split']} test, {len(ids)} fields; site-mean AP, "
             "paired cluster bootstrap)", "",
             "| class | AP A % | AP B % | A − B (points) | 95% CI | margin | non-inferior | per-site A − B (clusters) |",
             "|---|---|---|---|---|---|---|---|"]
    for cls, margin in (("par", -0.03), ("wbc", -0.03)):
        res = paired_ap_difference(pa, pb, recs, cls, float(rmin[cls]), float(acfg.get("radius_frac", 0.5)),
                                   int(kv.get("NBOOT", 2000)), int(kv.get("SEED", 0)), margin)
        out["classes"][cls] = res
        sm = res["site_mean"]
        per = ", ".join(f"{s} {v['diff'] * 100:+.1f} ({v['n_clusters']})" for s, v in res["sites"].items())
        lines.append(f"| {cls} | {sm['AP_a'] * 100:.1f} | {sm['AP_b'] * 100:.1f} | {sm['diff'] * 100:+.1f} | "
                     f"[{sm['ci95'][0] * 100:+.1f}, {sm['ci95'][1] * 100:+.1f}] | {margin * 100:+.0f} | "
                     f"{res['non_inferior']} | {per} |")
    atomic_write_json(da / f"paired_{ra['run_id']}__vs__{rb['run_id']}.json", out)
    print("\n".join(lines))
    return 0


# ======================================================================
# CPU-only analysis ablations from saved predictions (no Kaggle quota, test never re-predicted).
#
# For every run with `pred_val.npz` and `pred_test.npz`, refit the frozen analysis on validation under the
# calibration x quality-gate variants, evaluate the same test predictions, and write
# `ablations_analysis.json` into the run directory plus a markdown table under `<state>/report/ablations.md`.
#
# Point estimates only: `n_boot` is reduced for speed, and no confidence intervals are reported here.
# ======================================================================

VARIANTS = (  # the first row is the default analysis; the others change one choice each
    ("default (platt, gate, noise-floor tau, macro-F1 thr)", {}, False),
    ("calibration: none", {"calibration": "none"}, False),
    ("calibration: temperature", {"calibration": "temperature"}, False),
    ("calibration: isotonic", {"calibration": "isotonic"}, False),
    ("quality gate off", {}, True),
    ("tau: Youden on validation patients", {"tau_rule": "youden"}, False),
    ("threshold: pooled F1", {"thr_rule": "micro_f1"}, False),
)


def _data_dir(state: Path, explicit: str | None = None) -> Path:
    """Data scope holding cache/index.jsonl: explicit DATA=, the run's own state, or the pulled data kernel."""
    if explicit:
        p = Path(explicit)
        if (p / "cache" / "index.jsonl").exists():
            return p
        inner = sorted(p.glob("data/*/cache/index.jsonl"))
        if inner:
            return inner[0].parents[1]
        raise SystemExit(f"no cache/index.jsonl under DATA={p}")
    # only the data build the runs were trained on (configs/pipeline.yaml data.version); the pipeline attaches the
    # data kernel's output, so it is usually not inside the training session's own state
    version = _data_version()
    if (state / "data" / version / "cache" / "index.jsonl").exists():
        return state / "data" / version
    return find_data(ROOT, version)


def _data_version() -> str:
    from plasmolite.pipeline.config import load_config  # noqa: PLC0415

    return str(load_config(ROOT / "configs" / "pipeline.yaml")["data"]["version"])


def _sudan_index(explicit: str | None) -> Path | None:
    cands = [Path(explicit)] if explicit else []
    cands += sorted((ROOT / "results" / "kaggle").glob("plasmolite-sudan*/plasmolite_state/external/sudan_v2"))
    for c in cands:
        for q in (c / "cache" / "index.jsonl", c / "index.jsonl", c):
            if q.is_file():
                return q
    return None


def _sudan_by_site(pack: dict, recs: list[dict], params: dict) -> dict:
    """Patient-level results per Sudan hospital for one frozen parameter set."""
    site_of = {r["id"]: r["site"] for r in recs}
    out = {}
    for site in sorted(set(site_of.values())):
        idx = [i for i, rid in enumerate(pack["ids"]) if site_of.get(str(rid)) == site]
        pat = evaluate(subpack(pack, idx), recs, params).get("patients") or {}
        al = pat.get("all") or {}
        out[site] = {"tau": pat.get("tau_density"), "sensitivity": al.get("sensitivity"),
                     "specificity": al.get("specificity"), "auroc": pat.get("auroc"),
                     "referral_rate": pat.get("referral_rate")}
    return out


def _summary(m: dict) -> dict:
    obj = (m.get("objects") or {}).get("par") or {}
    fields = m.get("fields") or {}
    pats = m.get("patients") or {}
    pat_all = pats.get("all") or {}
    return {
        "analysis_hash": m.get("analysis_hash"),
        "gate_pass_rate": m.get("gate_pass_rate"),
        "AP_par": obj.get("AP"), "AP_par_site_mean": obj.get("AP_macro"), "F1_par": obj.get("F1"),
        "ECE_par": obj.get("ECE_calibrated"), "ECE_par_uncalibrated": obj.get("ECE_uncalibrated"),
        "field_sens": fields.get("sensitivity"), "field_spec": fields.get("specificity"),
        "patient_sens": pat_all.get("sensitivity"), "patient_spec": pat_all.get("specificity"),
        "referral_rate": pats.get("referral_rate"), "patient_auroc": pats.get("auroc"),
        "tau": pats.get("tau_density"), "k_field": fields.get("k_field"),
        "density_within_25pct": (pats.get("density") or {}).get("within_25pct"),
        "species_acc": (pats.get("species") or {}).get("accuracy"),
        "n_fields": m.get("n_fields"),
    }


def main_ablate(argv: list[str]) -> int:
    for stream in (sys.stdout, sys.stderr):  # Windows consoles default to cp1252; tables use non-ASCII signs
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            pass
    kv = dict(a.split("=", 1) for a in argv if "=" in a)
    state = Path(kv.get("STATE", ROOT / "results" / "kaggle" / "plasmolite-pipeline" / "plasmolite_state"))
    only = [x for x in kv.get("RUNS", "").split(",") if x]
    data = _data_dir(state, kv.get("DATA"))
    recs = list(read_jsonl(data / "cache" / "index.jsonl"))
    sx = _sudan_index(kv.get("EXT"))
    sudan_recs = list(read_jsonl(sx)) if sx else []
    sudan_md = ["", "## The same variants at the external Sudan hospitals (patient level)", "",
                "| run | variant | site | tau /uL | sens % | spec % | AUROC | referred % |",
                "|---|---|---|---|---|---|---|---|"]
    out_md = ["# Analysis ablations (CPU, from saved predictions)\n",
              "Point estimates; reduced bootstrap. Generated by tools/run_analysis.py — do not edit.\n",
              "| run | variant | AP par % | F1 par % | ECE % | field sens % | field spec % | patient sens % | "
              "patient spec % | referred % | gate pass % |",
              "|---|---|---|---|---|---|---|---|---|---|---|"]
    done = 0
    for rd in sorted((state / "runs").glob("*")):
        run = read_json(rd / "run.json")
        if not run or (only and run.get("run_id") not in only):
            continue
        if not (rd / "pred_val.npz").exists() or not (rd / "pred_test.npz").exists():
            print(f"skip {rd.name}: predictions not pulled")
            continue
        val, test = load_pack(rd / "pred_val.npz"), load_pack(rd / "pred_test.npz")
        acfg = (read_json(rd / "analysis.json", default={}) or {}).get("analysis", {})
        base = {**acfg, "n_boot": int(kv.get("NBOOT", 200))}
        variants = []
        for name, over, gate_off in VARIANTS:
            params = fit_analysis(val, recs, {**base, **over})
            if gate_off:
                params["gate"] = {}
            v = {"name": name, "params": {**over, "gate": "off" if gate_off else "on"},
                 **_summary(evaluate(test, recs, params))}
            if sudan_recs and (rd / "pred_sudan.npz").exists():
                v["sudan"] = _sudan_by_site(load_pack(rd / "pred_sudan.npz"), sudan_recs, params)
                for site, sv in v["sudan"].items():
                    tau = "-" if sv["tau"] is None else f"{sv['tau']:.0f}"
                    auc = "-" if sv["auroc"] is None else f"{sv['auroc']:.3f}"
                    sudan_md.append(f"| {run['run_id']} | {name} | {site} | {tau} | {_p(sv['sensitivity'])} | "
                                    f"{_p(sv['specificity'])} | {auc} | {_p(sv['referral_rate'])} |")
            variants.append(v)
        runtime = {"run_id": run["run_id"], "split": run.get("split"), "seed": run.get("seed"),
                   "variants": variants}
        atomic_write_json(rd / "ablations_analysis.json", runtime)
        for v in variants:
            out_md.append(
                f"| {run['run_id']} | {v['name']} | {_p(v['AP_par'])} | {_p(v['F1_par'])} | {_p(v['ECE_par'])} | "
                f"{_p(v['field_sens'])} | {_p(v['field_spec'])} | {_p(v['patient_sens'])} | "
                f"{_p(v['patient_spec'])} | {_p(v['referral_rate'])} | {_p(v['gate_pass_rate'])} |")
        done += 1
    text = "\n".join(out_md + (sudan_md if len(sudan_md) > 5 else [])) + "\n"
    (state / "report").mkdir(parents=True, exist_ok=True)
    atomic_write_text(state / "report" / "ablations.md", text)
    print(text)
    print(f"ablate: {done} run(s) -> {state / 'report' / 'ablations.md'}")
    return 0 if done else 1


COMMANDS = {"commission": main_commission, "compare": main_compare, "ablate": main_ablate}


def main(argv: list[str]) -> int:
    if not argv or argv[0] not in COMMANDS:
        raise SystemExit(__doc__)
    return COMMANDS[argv[0]](argv[1:])


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
