"""Further tables and figures, computed from saved run outputs only (no model is re-run): a reliability diagram
(internal test), density agreement as a Bland-Altman plot (Sudan), risk-coverage curves for referral (Sudan), the
species confusion matrix, and the calibration-method and quality-gate ablations (tools/run_analysis.py ablate).

Every number comes from files the pipeline wrote: metrics_test.json (reliability bins, species confusion),
metrics_sudan.json (species confusion), units_sudan.json (per-patient densities, decisions, confidence) and
ablations_analysis.json. Means are over the seeds available for each configuration.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from plasmolite.report import tables as T
from plasmolite.utils import read_json

SUDAN = ("SD-GS", "SD-SOR")
SITE_NAME = {"SD-GS": "Sudan GS", "SD-SOR": "Sudan SOR"}
RC_MODELS = ("E1_heatnet_s", "B1_yolo26n", "B2_rfdetr_nano")
# categorical slots 1-3 of the dataviz reference palette (validated all-pairs, light mode); the line style repeats the
# identity for greyscale and colour-vision deficiency, and a legend names every series
RC_STYLE = {"E1_heatnet_s": (T.ACCENT, "-"), "B1_yolo26n": ("#f47230", "--"), "B2_rfdetr_nano": ("#00b894", ":")}
SPECIES_KEYS = ("Pf->Pf", "Pf->Pv", "Pv->Pf", "Pv->Pv")


def _runs(rows: list[dict], exp: str, split: str = "pooled") -> list[dict]:
    return sorted((r for r in rows if (r["run"]["exp"], r["run"]["split"]) == (exp, split)),
                  key=lambda r: r["run"]["seed"])


def _units(r: dict, name: str) -> list[dict]:
    return read_json(Path(r["dir"]) / f"units_{name}.json") or []


def _log(d: float) -> float:
    return math.log10(max(float(d), 0.0) + 1.0)


# ---------------------------------------------------------------- data

def reliability(rows: list[dict], exp: str = "E1_heatnet_s") -> dict:
    """Calibrated parasite reliability bins on the internal test split, pooled over seeds (counts summed, confidence
    and accuracy weighted by count)."""
    bins: dict[tuple[float, float], list[float]] = {}
    seeds = []
    for r in _runs(rows, exp):
        rel = (((r.get("metrics_test") or {}).get("objects") or {}).get("par") or {}).get("reliability") or []
        if not rel:
            continue
        seeds.append(r["run"]["seed"])
        for b in rel:
            k = (round(float(b["lo"]), 6), round(float(b["hi"]), 6))
            n, acc = bins.setdefault(k, [0.0, 0.0, 0.0]), float(b["n"])
            n[0] += acc
            n[1] += acc * float(b["conf"])
            n[2] += acc * float(b["acc"])
    out = [{"lo": lo, "hi": hi, "n": v[0], "conf": v[1] / v[0], "acc": v[2] / v[0]}
           for (lo, hi), v in sorted(bins.items()) if v[0] > 0]
    return {"bins": out, "seeds": seeds}


def bland_altman(rows: list[dict], exp: str = "E1_heatnet_s") -> dict:
    """Microscopy-positive Sudan patients with a reference density: difference of log10(D+1) (estimate minus
    reference; the estimate averaged over seeds on the log scale) against their mean. Bias and 95% limits of
    agreement on the log scale, also as ratios (10**x)."""
    per: dict[str, dict] = {}
    seeds = []
    for r in _runs(rows, exp):
        us = _units(r, "sudan")
        if not us:
            continue
        seeds.append(r["run"]["seed"])
        for u in us:
            if u.get("slide_label") == 1 and float(u.get("ref_density") or 0) > 0:
                p = per.setdefault(u["unit"], {"site": u["site"], "ref": _log(u["ref_density"]), "est": []})
                p["est"].append(_log(u.get("est_density") or 0))
    pts = [{"site": p["site"], "mean": (p["ref"] + float(np.mean(p["est"]))) / 2,
            "diff": float(np.mean(p["est"])) - p["ref"]} for p in per.values() if len(p["est"]) == len(seeds)]
    if not pts:
        return {"points": [], "seeds": seeds}
    d = np.array([p["diff"] for p in pts])
    bias, sd = float(d.mean()), float(d.std(ddof=1)) if len(d) > 1 else 0.0
    return {"points": pts, "seeds": seeds, "n": len(pts), "bias": bias, "sd": sd,
            "loa": (bias - 1.96 * sd, bias + 1.96 * sd)}


def risk_coverage(rows: list[dict]) -> dict:
    """Per Sudan hospital and detector (all sources): patients accepted in order of decreasing confidence; risk = error
    rate among the accepted, averaged over seeds at each coverage. The point is the deployed referral rule (coverage =
    share not referred; risk = error among them), averaged over seeds."""
    out: dict[str, dict] = {}
    for exp in RC_MODELS:
        for site in SUDAN:
            curves, ops = [], []
            for r in _runs(rows, exp):
                us = [u for u in _units(r, "sudan") if u.get("site") == site and u.get("slide_label") in (0, 1)]
                if not us:
                    continue
                us.sort(key=lambda u: -float(u.get("confidence") or 0))
                err = np.array([int(u.get("pred") != u.get("slide_label")) for u in us], float)
                k = np.arange(1, len(us) + 1)
                curves.append(np.cumsum(err) / k)
                acc = [u for u in us if not u.get("refer")]
                ops.append((len(acc) / len(us), float(np.mean([u.get("pred") != u.get("slide_label") for u in acc]))
                            if acc else float("nan")))
            if curves and len({len(c) for c in curves}) == 1:
                n = len(curves[0])
                out.setdefault(site, {})[exp] = {
                    "coverage": (np.arange(1, n + 1) / n).tolist(), "risk": np.mean(curves, axis=0).tolist(),
                    "aurc": float(np.mean(curves)), "op": tuple(float(np.nanmean(v)) for v in zip(*ops, strict=True)),
                    "seeds": len(curves), "n": n}
    return out


def species(rows: list[dict], exp: str = "E1_heatnet_s") -> dict:
    """Species confusion among detected positive patients with a P. falciparum or P. vivax reference: internal test and
    each Sudan hospital, counts averaged over seeds."""
    out: dict[str, dict] = {}
    for r in _runs(rows, exp):
        cells = {"test": ((r.get("metrics_test") or {}).get("patients") or {}).get("species")}
        for site in SUDAN:
            cells[site] = ((((r.get("metrics_sudan") or {}).get("by_site") or {}).get(site) or {}).get("patients")
                           or {}).get("species")
        for where, sp in cells.items():
            conf = (sp or {}).get("confusion")
            if conf:
                out.setdefault(where, []).append([float(conf.get(k, 0)) for k in SPECIES_KEYS])
    return {w: {"mean": np.mean(v, axis=0).tolist(), "seeds": len(v)} for w, v in out.items()}


ABLATION_ROWS = (("default (platt, gate, noise-floor tau, macro-F1 thr)", "Platt scaling, gate on (deployed)"),
                 ("calibration: none", "No calibration"), ("calibration: temperature", "Temperature scaling"),
                 ("calibration: isotonic", "Isotonic regression"), ("quality gate off", "Quality gate off"))


def analysis_ablations(rows: list[dict], exp: str = "E1_heatnet_s") -> list[dict]:
    """The calibration and gate variants of tools/run_analysis.py ablate (refitted on validation, applied to the same test
    and Sudan predictions), averaged over the seeds that have them; 'seeds' says how many."""
    per_seed = []
    for r in _runs(rows, exp):
        a = read_json(Path(r["dir"]) / "ablations_analysis.json")
        if a:
            per_seed.append({v["name"]: v for v in a.get("variants") or []})
    out = []
    for name, lab in ABLATION_ROWS:
        vs = [ps[name] for ps in per_seed if name in ps]
        if not vs:
            continue

        def mean(get, vs=vs):
            vals = [x for x in (get(v) for v in vs) if isinstance(x, int | float) and math.isfinite(x)]
            return float(np.mean(vals)) if vals else float("nan")

        out.append({"label": lab, "seeds": len(vs), "ECE_par": mean(lambda v: v.get("ECE_par")),
                    "gate_pass_rate": mean(lambda v: v.get("gate_pass_rate")),
                    "referral_rate": mean(lambda v: v.get("referral_rate")),
                    "sudan": {site: {k: mean(lambda v, site=site, k=k: ((v.get("sudan") or {}).get(site) or {}).get(k))
                                     for k in ("auroc", "referral_rate")} for site in SUDAN}})
    return out


def collect(rows: list[dict]) -> dict:
    return {"reliability": reliability(rows), "bland_altman": bland_altman(rows), "risk_coverage": risk_coverage(rows),
            "species": species(rows), "ablations": analysis_ablations(rows)}


# ---------------------------------------------------------------- macros

def macros(s: dict) -> dict[str, str]:
    m: dict[str, str] = {}
    ba = s.get("bland_altman") or {}
    if ba.get("points"):
        m["supp/ba/n"] = str(ba["n"])
        m["supp/ba/bias_ratio"] = f"{10 ** ba['bias']:.2f}"
        m["supp/ba/loa_lo_ratio"], m["supp/ba/loa_hi_ratio"] = (f"{10 ** x:.2f}" for x in ba["loa"])
    for site, models in (s.get("risk_coverage") or {}).items():
        for exp, c in models.items():
            k = f"supp/rc/{T.short_id(exp)}/{site}"
            m[k + "/aurc"] = T.fmt(c["aurc"], "f3")
            m[k + "/cov"], m[k + "/risk"] = T.fmt(c["op"][0], "pct"), T.fmt(c["op"][1], "pct")
    for where, sp in (s.get("species") or {}).items():
        v = sp["mean"]
        n = sum(v)
        m[f"supp/sp/{where}/n"] = f"{n:.1f}"
        m[f"supp/sp/{where}/acc"] = T.fmt((v[0] + v[3]) / n, "pct") if n else T.NA
        m[f"supp/sp/{where}/pf_as_pv"] = T.fmt(v[1] / (v[0] + v[1]), "pct") if v[0] + v[1] else T.NA
        m[f"supp/sp/{where}/pv_as_pf"] = T.fmt(v[2] / (v[2] + v[3]), "pct") if v[2] + v[3] else T.NA
    for i, row in enumerate(s.get("ablations") or []):
        k = f"supp/abl/{i}"
        m[k + "/ece"] = T.fmt(row.get("ECE_par"), "pct")
        m[k + "/referral"] = T.fmt(row.get("referral_rate"), "pct")
        m[k + "/gate"] = T.fmt(row.get("gate_pass_rate"), "pct")
        for site in SUDAN:
            sd = (row.get("sudan") or {}).get(site) or {}
            m[f"{k}/{site}/auroc"] = T.fmt(sd.get("auroc"), "auc")
    return m


# ---------------------------------------------------------------- tables

def table_species(s: dict) -> str:
    sp = s.get("species") or {}
    rows = []
    for where, name in (("test", "Internal test"), ("SD-GS", "Sudan GS"), ("SD-SOR", "Sudan SOR")):
        if where not in sp:
            continue
        v = sp[where]["mean"]
        n = sum(v)
        rows.append([name] + [f"{x:.1f}" for x in v] + [T.fmt((v[0] + v[3]) / n, "pct") if n else T.NA])
    head = ["Setting", T._stack("Pf ref.", "Pf pred."), T._stack("Pf ref.", "Pv pred."), T._stack("Pv ref.", "Pf pred."),
            T._stack("Pv ref.", "Pv pred."), T._stack("Accuracy", "(\\%)")]
    nseeds = max((x["seeds"] for x in sp.values()), default=T.SEEDS_FULL)
    return T._tabular("lrrrrr", head, rows,
                      "HeatNet-S trained on all sources; patients called positive whose reference species is "
                      "\\textit{P.~falciparum} (Pf) or \\textit{P.~vivax} (Pv); ref.: reference, pred.: predicted. "
                      f"Counts are means over {T._seeds_text(nseeds)}. The species is read from the species map at "
                      "detected parasites (Section~\\ref{sec:protocol}).")


def table_analysis_ablations(s: dict) -> str:
    n_seeds = max((r["seeds"] for r in s.get("ablations") or []), default=1)
    rows = []
    for row in s.get("ablations") or []:
        sd = row.get("sudan") or {}
        rows.append([row["label"], T.fmt(row.get("ECE_par"), "pct"), T.fmt(row.get("gate_pass_rate"), "pct"),
                     T.fmt(row.get("referral_rate"), "pct"),
                     T.fmt((sd.get("SD-GS") or {}).get("auroc"), "auc"), T.fmt((sd.get("SD-SOR") or {}).get("auroc"), "auc"),
                     T.fmt((sd.get("SD-GS") or {}).get("referral_rate"), "pct"),
                     T.fmt((sd.get("SD-SOR") or {}).get("referral_rate"), "pct")])
    head = ["Variant", T._stack("ECE", "(\\%)"), T._stack("Fields", "passing (\\%)"), T._stack("Referred", "(\\%)"),
            T._stack("AUROC", "GS"), T._stack("AUROC", "SOR"), T._stack("Referred", "GS (\\%)"),
            T._stack("Referred", "SOR (\\%)")]
    return T._tabular("lrrrrrrr", head, rows,
                      f"HeatNet-S trained on all sources; mean over {T._seeds_text(n_seeds)} (exploratory). "
                      "Each variant changes one choice "
                      "of the analysis, which is refitted on validation data and applied to the same saved test and "
                      "Sudan predictions; nothing is retrained. ECE: expected calibration error of the parasite scores "
                      "on the pooled test split; fields passing and referred: pooled test split; AUROC and referred: "
                      "Sudan hospitals.")


# ---------------------------------------------------------------- figure

def figure(s: dict, out: Path) -> bool:
    rel, ba, rc = s.get("reliability") or {}, s.get("bland_altman") or {}, s.get("risk_coverage") or {}
    if not (rel.get("bins") and ba.get("points") and rc):
        return False
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    style = {"font.size": 7, "font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"],
             "pdf.fonttype": 42, "axes.linewidth": 0.6, "axes.edgecolor": T.MUTED, "xtick.color": T.INK2,
             "ytick.color": T.INK2, "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2.5,
             "ytick.major.size": 2.5, "text.color": T.INK, "axes.labelcolor": T.INK2}
    sites = [x for x in SUDAN if x in rc]
    with plt.rc_context(style):
        fig, axes = plt.subplots(1, 2 + len(sites), figsize=(7.0, 2.35))

        def frame(ax, title):
            ax.set_title(title, fontsize=7, color=T.INK, loc="left", pad=4)
            for side in ("top", "right"):
                ax.spines[side].set_visible(False)

        # (a) reliability: bar width = bin, height = observed share of matched detections; the diagonal is perfect
        ax = axes[0]
        ax.plot([0, 1], [0, 1], color=T.MUTED, lw=0.8, ls="--", zorder=1)
        for b in rel["bins"]:
            ax.bar((b["lo"] + b["hi"]) / 2, b["acc"], width=(b["hi"] - b["lo"]) * 0.86, color=T.ACCENT, alpha=0.85,
                   zorder=2)
        ax.set_xlim(0, 1), ax.set_ylim(0, 1)
        ax.set_xlabel("Calibrated probability"), ax.set_ylabel("Share matching an annotation")
        frame(ax, "(a) Reliability, internal test")

        # (b) Bland-Altman on log10(density + 1): GS filled, SOR open (shape carries the hospital)
        ax = axes[1]
        for site, mfc in (("SD-GS", T.ACCENT), ("SD-SOR", "white")):
            pts = [p for p in ba["points"] if p["site"] == site]
            ax.plot([p["mean"] for p in pts], [p["diff"] for p in pts], "o", ms=3.2, mew=0.8, mec=T.ACCENT, mfc=mfc,
                    alpha=0.9, ls="none", label=SITE_NAME[site], zorder=3)
        for y, lw, ls, lab in ((ba["bias"], 1.0, "-", f"bias \u00d7{10 ** ba['bias']:.2f}"),
                               (ba["loa"][0], 0.8, "--", "95% limits"), (ba["loa"][1], 0.8, "--", "")):
            ax.axhline(y, color=T.INK2, lw=lw, ls=ls, zorder=2)
            if lab:  # direct label at the right end of the line, in the text ink
                ax.annotate(lab, xy=(1, y), xycoords=("axes fraction", "data"), xytext=(0, 2),
                            textcoords="offset points", ha="right", va="bottom", fontsize=6.3, color=T.INK2)
        ax.axhline(0, color=T.GRID, lw=0.8, zorder=1)
        ax.set_xlabel("Mean of log$_{10}$(density+1)"), ax.set_ylabel("Estimate $-$ reference (log$_{10}$)")
        # the hospitals are named in the legend row under panels (a, b), clear of the points
        fig.legend(handles=[Line2D([0], [0], ls="none", marker="o", ms=3.6, mew=0.8, mec=T.ACCENT, mfc=mfc,
                                   label=f"(b) {SITE_NAME[site]}") for site, mfc in (("SD-GS", T.ACCENT),
                                                                                    ("SD-SOR", "white"))],
                   loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.27, -0.02), handletextpad=0.2,
                   columnspacing=1.4)
        frame(ax, "(b) Density agreement, Sudan")

        # (c, d) risk-coverage per hospital: one line per detector, the referral rule as a marker on the same style
        top = 1.08 * max(max(c["risk"]) for site in sites for c in rc[site].values())
        for ax, site, letter in zip(axes[2:], sites, "cd", strict=False):
            for exp, c in rc[site].items():
                col, ls = RC_STYLE[exp]
                ax.plot(c["coverage"], c["risk"], color=col, ls=ls, lw=1.4, zorder=2)
                ax.plot([c["op"][0]], [c["op"][1]], "o", ms=4.5, mec="white", mew=0.8, mfc=col, zorder=3)
            ax.set_xlim(0, 1), ax.set_ylim(0, top)  # one scale for both hospitals
            ax.set_xlabel("Coverage (share not referred)"), ax.set_ylabel("Error among accepted")
            frame(ax, f"({letter}) Risk–coverage, {site.removeprefix('SD-')}")
        handles = [Line2D([0], [0], color=RC_STYLE[e][0], ls=RC_STYLE[e][1], lw=1.4, label=T.MODELS[e][0])
                   for e in RC_MODELS if any(e in rc[s_] for s_ in sites)]
        handles.append(Line2D([0], [0], ls="none", marker="o", ms=4.5, mfc=T.INK2, mec="white", label="referral rule"))
        fig.legend(handles=handles, loc="lower center", ncol=len(handles), frameon=False,
                   bbox_to_anchor=(0.73, -0.02), handlelength=2.4, columnspacing=1.4)
        fig.subplots_adjust(left=0.065, right=0.975, top=0.88, bottom=0.27, wspace=0.48)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, metadata={"Creator": None, "Producer": None, "CreationDate": None})
        plt.close(fig)
    return True
