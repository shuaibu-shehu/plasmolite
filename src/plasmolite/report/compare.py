"""Comparison tables and figures generated only from run outputs (never typed by hand).

Outputs (state/report/): results_long.csv, tables.md, figures/*.png. Seeds are aggregated as mean +/- sd.
Tables cover external validity, efficiency, referral to an expert, local re-estimation of the threshold
(commissioning) and transfer across sites.
Runs whose id ends in _SMOKE or _MINI are pipeline checks: they are listed under a warning and never mixed with results.
"""

from __future__ import annotations

import csv
import math
from collections import defaultdict
from pathlib import Path

import numpy as np

from plasmolite.pipeline.runs import read_all_metrics
from plasmolite.utils import atomic_write_text, read_json

CHECK_SUFFIXES = ("_SMOKE", "_MINI")
BANDS = ("<200", "200-2000", "2000-20000", ">20000")


def is_check_run(run: dict) -> bool:
    return str(run.get("exp", "")).endswith(CHECK_SUFFIXES)


def _g(d, *path, default=float("nan")):
    for p in path:
        if not isinstance(d, dict) or p not in d or d[p] is None:
            return default
        d = d[p]
    return d


def flatten(row: dict) -> dict:
    run, mt, ms = row["run"], row.get("metrics_test") or {}, row.get("metrics_sudan") or {}
    ex, ts = row.get("export") or {}, row.get("train_summary") or {}
    out = {
        "run_id": run["run_id"], "exp": run["exp"], "kind": run["kind"], "split": run["split"], "seed": run["seed"],
        "params": ts.get("params", _g(ex, "fp32", "params")), "train_h": ts.get("train_hours"),
        "macs_G": _g(ex, "fp32", "macs") / 1e9 if ex else float("nan"),
        "int8_MB": _g(ex, "int8", "bytes") / 1e6 if ex else float("nan"),
        "AP_par": _g(mt, "objects", "par", "AP"), "F1_par": _g(mt, "objects", "par", "F1"),
        "APm_par": _g(mt, "objects", "par", "AP_macro"), "APm_wbc": _g(mt, "objects", "wbc", "AP_macro"),
        **{f"AP_par_{s}": _g(mt, "objects", "par", "per_site", s, "AP") for s in ("BD", "UG", "GH")},
        "AP_wbc": _g(mt, "objects", "wbc", "AP"), "countMAE_par": _g(mt, "objects", "par", "count_MAE"),
        "ECE_par": _g(mt, "objects", "par", "ECE_calibrated"),
        "field_sens": _g(mt, "fields", "sensitivity"), "field_spec": _g(mt, "fields", "specificity"),
        "pt_sens": _g(mt, "patients", "all", "sensitivity"), "pt_spec": _g(mt, "patients", "all", "specificity"),
        "pt_auroc": _g(mt, "patients", "auroc"), "pt_referral": _g(mt, "patients", "referral_rate"),
        "pt_tau": _g(mt, "patients", "tau_density"),
        "pt_sens_at_spec95": _g(mt, "patients", "sens_at_spec", "0.95", "sensitivity"),
        "field_k": _g(mt, "fields", "k_field"), "field_n_neg": _g(mt, "fields", "n_neg"),
        "dens_within25": _g(mt, "patients", "density", "within_25pct"),
        "species_acc": _g(mt, "patients", "species", "accuracy"),
        "ECE_par_raw": _g(mt, "objects", "par", "ECE_uncalibrated"), "ECE_wbc": _g(mt, "objects", "wbc", "ECE_calibrated"),
        "fp32_MB": _g(ex, "fp32", "bytes") / 1e6 if ex else float("nan"),
        "parity_F1_min": _g(ex, "parity", "int8_vs_fp32_detection_F1_min"),
        "plan": mt.get("plan"), "analysis_hash": mt.get("analysis_hash"),
    }
    for site in ("SD-GS", "SD-SOR"):
        sm = _g(ms, "by_site", site, default={})
        tag = site.replace("SD-", "sd_")
        out[f"{tag}_sens"] = _g(sm, "patients", "all", "sensitivity")
        out[f"{tag}_spec"] = _g(sm, "patients", "all", "specificity")
        out[f"{tag}_auroc"] = _g(sm, "patients", "auroc")
        out[f"{tag}_sens_at_spec95"] = _g(sm, "patients", "sens_at_spec", "0.95", "sensitivity")
        out[f"{tag}_ratio"] = _g(sm, "patients", "density", "median_ratio")
        out[f"{tag}_within25"] = _g(sm, "patients", "density", "within_25pct")
        out[f"{tag}_species"] = _g(sm, "patients", "species", "accuracy")
        out[f"{tag}_referral"] = _g(sm, "patients", "referral_rate")
        out[f"{tag}_acc_sens"] = _g(sm, "patients", "accepted", "sensitivity")
        out[f"{tag}_acc_spec"] = _g(sm, "patients", "accepted", "specificity")
    return out


def _fmt(vals: list[float], pct: bool = True) -> str:
    v = [x for x in vals if isinstance(x, int | float) and math.isfinite(x)]
    if not v:
        return "-"
    k = 100.0 if pct else 1.0
    if len(v) == 1:
        return f"{v[0] * k:.1f}" if pct else f"{v[0]:.3g}"
    return f"{np.mean(v) * k:.1f}±{np.std(v, ddof=1) * k:.1f}" if pct else f"{np.mean(v):.3g}±{np.std(v, ddof=1):.2g}"


def table(rows: list[dict], split_filter, cols: list[tuple[str, str, bool]], title: str) -> str:
    groups: dict[tuple, list[dict]] = defaultdict(list)
    for r in rows:
        if split_filter(r["split"]):
            groups[(r["exp"], r["split"])].append(r)
    if not groups:
        return ""
    head = "| exp | split | n_seeds | " + " | ".join(c[1] for c in cols) + " |"
    sep = "|" + "---|" * (3 + len(cols))
    lines = [f"### {title}", "", head, sep]
    for (exp, split), rs in sorted(groups.items()):
        cells = [_fmt([x[c[0]] for x in rs], c[2]) for c in cols]
        lines.append(f"| {exp} | {split} | {len(rs)} | " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def build_report(state: Path) -> str:
    raw_all = read_all_metrics(state)
    for r in raw_all:
        d = Path(r["dir"])
        r["commissioning_sudan"] = read_json(d / "commissioning_sudan.json")
        r["paired"] = [read_json(f) for f in sorted(d.glob("paired_*.json"))]
    checks = [r for r in raw_all if is_check_run(r["run"])]
    raw = [r for r in raw_all if not is_check_run(r["run"])]
    rows = [flatten(r) for r in raw] or [flatten(r) for r in checks]
    out = state / "report"
    (out / "figures").mkdir(parents=True, exist_ok=True)
    if rows:
        with open(out / "results_long.csv", "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
    md = ["# PlasmoLite results (generated from run outputs; research prototype, not a medical device)\n"]
    if checks and not raw:
        md.append("> **PIPELINE CHECK RUNS ONLY** (" + ", ".join(sorted({r["run"]["exp"] for r in checks})) + "): "
                  "tiny subsets and one epoch. These numbers are meaningless and must never be reported.\n")
        raw = checks
    elif checks:
        md.append(f"> {len(checks)} pipeline check run(s) (_SMOKE/_MINI) excluded from every table below.\n")
    plans = sorted({str(r.get("plan")) for r in rows if r.get("plan")})
    if len(plans) > 1:
        md.append(f"> **Mixed analysis plans {plans}**: compare runs within one plan only.\n")
    md.append(table(rows, lambda s: s == "pooled", [
        ("params", "params", False), ("macs_G", "GMACs", False), ("int8_MB", "int8 MB", False),
        ("APm_par", "AP parasite (site mean) %", True), ("AP_par_BD", "BD %", True), ("AP_par_UG", "UG %", True),
        ("AP_par_GH", "GH %", True), ("APm_wbc", "AP WBC (site mean) %", True),
        ("countMAE_par", "count MAE", False), ("ECE_par", "ECE %", True), ("pt_sens", "patient sens %", True),
        ("pt_spec", "patient spec %", True), ("dens_within25", "density ±25% %", True),
        ("species_acc", "species acc %", True), ("pt_referral", "referred %", True)],
        "In-distribution (pooled split, test set; AP = mean over sites; patient-level on NLM Bangladesh)"))
    md.append(table(rows, lambda s: s.startswith("loso_"), [
        ("AP_par", "AP parasite %", True), ("F1_par", "F1 parasite %", True), ("AP_wbc", "AP WBC %", True),
        ("field_sens", "field sens %", True), ("field_spec", "field spec %", True),
        ("field_n_neg", "neg fields", False), ("pt_auroc", "patient AUROC", False), ("pt_sens", "patient sens %", True),
        ("pt_spec", "patient spec %", True), ("dens_within25", "density ±25% %", True)],
        "Leave-one-site-out (held-out site = split suffix)"))
    md.append(table(rows, lambda s: True, [
        ("sd_GS_sens", "GS sens %", True), ("sd_GS_spec", "GS spec %", True), ("sd_GS_auroc", "GS AUROC", False),
        ("sd_GS_sens_at_spec95", "GS sens@95spec %", True),
        ("sd_GS_within25", "GS dens ±25% %", True), ("sd_GS_referral", "GS referred %", True),
        ("sd_SOR_sens", "SOR sens %", True), ("sd_SOR_spec", "SOR spec %", True), ("sd_SOR_auroc", "SOR AUROC", False),
        ("sd_SOR_sens_at_spec95", "SOR sens@95spec %", True),
        ("sd_SOR_within25", "SOR dens ±25% %", True), ("sd_SOR_referral", "SOR referred %", True)],
        "External sites never used for training (NLM Malaria Screener Sudan; expert microscopy counts as reference)"))
    md.append(_paired_table(raw))
    md.append(_trust_table(raw))
    md.append(_band_table(raw))
    md.append(_species_table(raw))
    md.append(_field_table(raw))
    md.append(table(rows, lambda s: s == "pooled", [
        ("params", "params", False), ("macs_G", "GMACs", False), ("fp32_MB", "fp32 MB", False),
        ("int8_MB", "int8 MB", False), ("parity_F1_min", "int8 vs fp32 detection F1 (min)", False),
        ("ECE_par", "ECE parasite %", True), ("ECE_par_raw", "ECE parasite, uncalibrated %", True),
        ("ECE_wbc", "ECE WBC %", True)],
        "Efficiency and calibration (pooled; host latency in export.json is a proxy, not a phone timing)"))
    rob = [r for r in raw if r.get("robustness")]
    if rob:
        md.append(_robustness_table(rob))
    com = [r for r in raw if r.get("commissioning")]
    if com:
        md.append(_commission_table(com))
    md.append(_sudan_commission_table(raw))
    try:
        _figures(raw, out / "figures")
    except Exception as exc:  # noqa: BLE001 - figures are optional; tables are the source of truth
        md.append(f"\n_Figures skipped: {type(exc).__name__}: {exc}_\n")
    text = "\n".join(x for x in md if x)
    atomic_write_text(out / "tables.md", text)
    return text


def _pct(x) -> str:
    return "-" if x is None or not isinstance(x, int | float) or not math.isfinite(x) else f"{x * 100:.1f}"


def _units(raw: list[dict]):
    """(run, set name, patients block) for the BD test patients and each Sudan hospital."""
    for r in raw:
        pt = _g(r.get("metrics_test") or {}, "patients", default=None)
        if pt:
            yield r, f"test ({r['run']['split']})", pt
        for site, sm in sorted(_g(r.get("metrics_sudan") or {}, "by_site", default={}).items()):
            ps = _g(sm, "patients", default=None)
            if ps:
                yield r, site, ps


def _err(block: dict | None) -> float:
    if not block or not block.get("TP", 0) + block.get("FN", 0) + block.get("TN", 0) + block.get("FP", 0):
        return float("nan")
    n = block["TP"] + block["FN"] + block["TN"] + block["FP"]
    return (block["FP"] + block["FN"]) / n


def _trust_table(raw: list[dict]) -> str:
    """Error among accepted patients vs all patients at the frozen threshold."""
    lines = ["### Abstention: error among accepted vs all patients at the frozen threshold", "",
             "| run | set | patients (pos/neg) | referred % | error all % | error accepted % | relative reduction % | "
             "sens all / accepted % | spec all / accepted % | AURC |", "|---|---|---|---|---|---|---|---|---|---|"]
    n = 0
    for r, name, pt in _units(raw):
        al, ac = pt.get("all"), pt.get("accepted")
        if not al:
            continue
        e_all, e_acc = _err(al), _err(ac)
        red = (e_all - e_acc) / e_all if e_all and math.isfinite(e_all) and math.isfinite(e_acc) else float("nan")
        lines.append(f"| {r['run']['run_id']} | {name} | {pt.get('n_units')} ({pt.get('n_pos')}/{pt.get('n_neg')}) | "
                     f"{_pct(pt.get('referral_rate'))} | {_pct(e_all)} | {_pct(e_acc)} | {_pct(red)} | "
                     f"{_pct(al.get('sensitivity'))} / {_pct((ac or {}).get('sensitivity'))} | "
                     f"{_pct(al.get('specificity'))} / {_pct((ac or {}).get('specificity'))} | "
                     f"{_g(pt, 'risk_coverage', 'aurc'):.3f} |")
        n += 1
    return "\n".join(lines) + "\n" if n else ""


def _band_table(raw: list[dict]) -> str:
    lines = ["### Sensitivity by reference parasite density band (/uL; detected / positive patients)", "",
             "| run | set | " + " | ".join(BANDS) + " |", "|---|---|" + "---|" * len(BANDS)]
    n = 0
    for r, name, pt in _units(raw):
        bands = pt.get("sensitivity_by_density_band") or {}
        if not bands:
            continue
        cells = [f"{bands[b]['detected']}/{bands[b]['n']}" if b in bands else "-" for b in BANDS]
        lines.append(f"| {r['run']['run_id']} | {name} | " + " | ".join(cells) + " |")
        n += 1
    return "\n".join(lines) + "\n" if n else ""


def _species_table(raw: list[dict]) -> str:
    lines = ["### Species (P. falciparum vs P. vivax) among detected positive patients", "",
             "| run | set | n | accuracy % | Pf->Pf | Pf->Pv | Pv->Pf | Pv->Pv |", "|---|---|---|---|---|---|---|---|"]
    n = 0
    for r, name, pt in _units(raw):
        sp = pt.get("species")
        if not sp:
            continue
        c = sp["confusion"]
        lines.append(f"| {r['run']['run_id']} | {name} | {sp['n']} | {_pct(sp['accuracy'])} | {c['Pf->Pf']} | "
                     f"{c['Pf->Pv']} | {c['Pv->Pf']} | {c['Pv->Pv']} |")
        n += 1
    return "\n".join(lines) + "\n" if n else ""


def _field_table(raw: list[dict]) -> str:
    lines = ["### Field level (fields with an image-level label; k = frozen field rule)", "",
             "| run | k | fields pos / neg | sessions with negatives | sens % [95% CI] | spec % [95% CI] | AUROC (count) |",
             "|---|---|---|---|---|---|---|"]
    n = 0
    for r in raw:
        f = _g(r.get("metrics_test") or {}, "fields", default=None)
        if not f or f.get("n_fields") is None:
            continue

        def ci(key, f=f):
            c = f.get(key)
            return f" [{_pct(c['lo'])}, {_pct(c['hi'])}]" if c and c.get("n_boot") else ""
        lines.append(f"| {r['run']['run_id']} | {f.get('k_field')} | {f.get('n_pos')} / {f.get('n_neg')} | "
                     f"{f.get('n_groups_neg')} | {_pct(f.get('sensitivity'))}{ci('sens_cluster_ci')} | "
                     f"{_pct(f.get('specificity'))}{ci('spec_cluster_ci')} | {_g(f, 'auroc_count'):.3f} |")
        n += 1
    return "\n".join(lines) + "\n" if n else ""


def _paired_table(raw: list[dict]) -> str:
    """Paired site-mean AP difference (from tools/run_analysis.py compare)."""
    lines = ["### Efficiency comparison: site-mean AP of A minus B on the same test fields, paired cluster bootstrap",
             "", "| A | B | split | class | AP A % | AP B % | A - B (points) [95% CI] | non-inferior at -3 |",
             "|---|---|---|---|---|---|---|---|"]
    n = 0
    for r in raw:
        for pr in r.get("paired") or []:
            for cls, res in (pr or {}).get("classes", {}).items():
                sm = res["site_mean"]
                lines.append(f"| {pr['run_a']} | {pr['run_b']} | {pr['split']} | {cls} | {_pct(sm['AP_a'])} | "
                             f"{_pct(sm['AP_b'])} | {sm['diff'] * 100:+.1f} [{sm['ci95'][0] * 100:+.1f}, "
                             f"{sm['ci95'][1] * 100:+.1f}] | {res['non_inferior']} |")
                n += 1
    return "\n".join(lines) + "\n" if n else ""


def _sudan_commission_table(raw: list[dict]) -> str:
    """Threshold re-estimation at the external hospitals (from tools/run_analysis.py commission)."""
    lines = ["### Commissioning at the Sudan hospitals: m negative control patients re-estimate the "
             "false-positive floor; mean over draws, scored on the other patients", "",
             "| run | site | m | tau /uL | sens % | spec % | referred % |", "|---|---|---|---|---|---|---|"]
    n = 0
    for r in raw:
        cs = r.get("commissioning_sudan")
        if not cs:
            continue
        for site, v in sorted(cs["sites"].items()):
            f = v["frozen"]
            tau = "-" if f.get("tau") is None else f"{f['tau']:.0f}"
            lines.append(f"| {r['run']['run_id']} | {site} | 0 | {tau} | {_pct(f.get('sensitivity'))} | "
                         f"{_pct(f.get('specificity'))} | {_pct(f.get('referral_rate'))} |")
            for m, mv in sorted(v["m"].items(), key=lambda kv: int(kv[0])):
                if "mean" not in mv:
                    continue
                mu = mv["mean"]
                t = "-" if mu.get("tau") is None else f"{mu['tau']:.0f}"
                lines.append(f"| {r['run']['run_id']} | {site} | {m} | {t} | {_pct(mu.get('sensitivity'))} | "
                             f"{_pct(mu.get('specificity'))} | {_pct(mu.get('referral_rate'))} |")
            n += 1
    return "\n".join(lines) + "\n" if n else ""


def _robustness_table(rob: list[dict]) -> str:
    lines = ["### Robustness (AP parasite % on a fixed test subset; gate pass %)", "",
             "| run | corruption | AP parasite | gate pass |", "|---|---|---|---|"]
    for r in rob:
        for name, v in r["robustness"].items():
            ap = _g(v, "objects", "par", "AP")
            gp = v.get("gate_pass_rate", float("nan"))
            lines.append(f"| {r['run']['run_id']} | {name} | {ap * 100:.1f} | {gp * 100:.1f} |")
    return "\n".join(lines) + "\n"


def _commission_table(com: list[dict]) -> str:
    lines = ["### Commissioning: false-positive floor re-estimated from K parasite-free local fields "
             "(mean over draws; K = 0 is the frozen development threshold)", "",
             "| run | K | tau /uL | k field | field sens % | field spec % | patient sens % | patient spec % |",
             "|---|---|---|---|---|---|---|---|"]
    for r in com:
        by_k = defaultdict(list)
        for p in r["commissioning"]["curve"]:
            by_k[p["k"]].append(p)
        for k, ps in sorted(by_k.items()):
            def m(key, ps=ps):
                v = [p[key] for p in ps if p.get(key) is not None and math.isfinite(p[key])]
                return float(np.mean(v)) if v else float("nan")
            lines.append(f"| {r['run']['run_id']} | {k} | {m('tau'):.0f} | {m('k_field'):.1f} | "
                         f"{m('field_sens') * 100:.1f} | {m('field_spec') * 100:.1f} | {m('patient_sens') * 100:.1f} | "
                         f"{m('patient_spec') * 100:.1f} |")
    return "\n".join(lines) + "\n"


def _figures(raw: list[dict], fig_dir: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # reliability diagrams (calibrated parasite probabilities on the common candidate set, equal-width bins)
    for r in raw:
        for cls in ("par", "wbc"):
            bins = _g(r.get("metrics_test") or {}, "objects", cls, "reliability", default=None)
            if not bins:
                continue
            fig, ax = plt.subplots(figsize=(4, 4))
            conf = [b["conf"] for b in bins]
            acc = [b["acc"] for b in bins]
            size = [max(4.0, 60.0 * b["n"] / max(1, max(x["n"] for x in bins))) for b in bins]
            ax.plot([0, 1], [0, 1], "k:", lw=0.8)
            ax.plot(conf, acc, "-", lw=0.8, color="tab:blue")
            ax.scatter(conf, acc, s=size, color="tab:blue")
            ece = _g(r.get("metrics_test") or {}, "objects", cls, "ECE_calibrated")
            ax.set_xlabel("predicted probability")
            ax.set_ylabel("observed share of true detections")
            ax.set_title(f"{r['run']['run_id']} {cls}: ECE {ece * 100:.1f}%", fontsize=8)
            ax.set_xlim(0, 1)
            ax.set_ylim(0, 1)
            fig.tight_layout()
            fig.savefig(fig_dir / f"reliability_{cls}_{r['run']['run_id']}.png", dpi=160)
            plt.close(fig)

    # risk-coverage on external Sudan sites for every pooled run
    fig, ax = plt.subplots(figsize=(5, 4))
    for r in raw:
        if r["run"]["split"] != "pooled":
            continue
        for site in ("SD-GS", "SD-SOR"):
            rc = _g(r.get("metrics_sudan") or {}, "by_site", site, "patients", "risk_coverage", default=None)
            if rc and rc.get("coverage"):
                ax.plot(rc["coverage"], rc["risk"], label=f"{r['run']['exp']} {site}")
    ax.set_xlabel("coverage (fraction of patients not referred)")
    ax.set_ylabel("error among accepted")
    ax.set_title("Risk-coverage, external Sudan sites")
    ax.legend(fontsize=6)
    fig.tight_layout()
    fig.savefig(fig_dir / "risk_coverage_sudan.png", dpi=160)
    plt.close(fig)
    # Bland-Altman of density on Sudan (pooled runs)
    for r in raw:
        if r["run"]["split"] != "pooled":
            continue
        units = read_json(Path(r["dir"]) / "units_sudan.json") or []
        pts = [(u["ref_density"], u["est_density_ref_fields"]) for u in units if u.get("ref_density") and
               u["ref_density"] > 0 and math.isfinite(u["ref_density"])]
        if len(pts) < 3:
            continue
        # log10(x + 1/uL), as in eval.metrics.bland_altman: slides with a zero estimate stay on the plot
        ref, est = np.log10(np.array([p[0] for p in pts]) + 1.0), np.log10(np.array([p[1] for p in pts]) + 1.0)
        fig, ax = plt.subplots(figsize=(5, 4))
        mean, diff = (ref + est) / 2, est - ref
        ax.scatter(mean, diff, s=10)
        for y in (diff.mean(), diff.mean() + 1.96 * diff.std(ddof=1), diff.mean() - 1.96 * diff.std(ddof=1)):
            ax.axhline(y, ls="--", lw=0.8)
        ax.set_xlabel("mean log10(density + 1)")
        ax.set_ylabel("log10(est + 1) - log10(ref + 1)")
        ax.set_title(f"Bland-Altman, Sudan, {r['run']['exp']}")
        fig.tight_layout()
        fig.savefig(fig_dir / f"bland_altman_sudan_{r['run']['exp']}.png", dpi=160)
        plt.close(fig)
    # robustness curves
    for r in raw:
        rob = r.get("robustness")
        if not rob:
            continue
        fig, ax = plt.subplots(figsize=(6, 4))
        by_c = defaultdict(list)
        for name, v in rob.items():
            if ":" in name:
                c, s = name.split(":")
                by_c[c].append((float(s), _g(v, "objects", "par", "AP")))
        for c, pts in by_c.items():
            pts.sort()
            ax.plot(range(1, len(pts) + 1), [p[1] for p in pts], marker="o", label=c)
        clean = _g(rob.get("clean", {}), "objects", "par", "AP")
        ax.axhline(clean, color="k", ls=":", label="clean")
        ax.set_xlabel("severity level")
        ax.set_ylabel("AP parasite")
        ax.legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(fig_dir / f"robustness_{r['run']['run_id']}.png", dpi=160)
        plt.close(fig)
