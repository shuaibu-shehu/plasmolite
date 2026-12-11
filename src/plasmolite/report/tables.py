"""Result tables, figures and LaTeX number macros (``make tables``), generated only from ``results/``.

The files are written to ``results/tables/`` (GENERATED). ``\\R{key}`` expands to a generated value; a missing key
renders as a bold "??key", so a pending result can never be mistaken for a number.

Run selection: every pulled pipeline state under ``results/kaggle`` is scanned. Runs without the current analysis
version are excluded, as are pipeline-check runs ending in _SMOKE or _MINI. A run ID found in several states keeps its
most complete copy. ``GENERATED/MANIFEST.json`` lists every run used, and every run excluded with the reason. Seeds are
aggregated as mean ± sd (sample sd).
"""

from __future__ import annotations

import math
import re
import subprocess
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from plasmolite.pipeline.runs import read_all_metrics
from plasmolite.report.compare import flatten, is_check_run
from plasmolite.utils import atomic_write_json, atomic_write_text, find_data, read_json

MODELS = {  # exp id -> (display name, initialisation, role)
    "E1_heatnet_s": ("HeatNet-S", "scratch", "proposed"),
    "C1_cascade_s": ("HeatNet-S + second stage$^{\\dagger}$", "scratch", "post hoc"),
    "E2_heatnet_xs": ("HeatNet-XS", "scratch", "proposed"),
    "A1_mnv4_scratch": ("MNv4-S", "scratch", "ablation"),
    "A2_mnv4_imagenet": ("MNv4-S", "ImageNet", "ablation"),
    "A2_mnv4_imagenet_lr002": ("MNv4-S", "ImageNet, lr 0.002", "ablation"),  # learning rate matched to the scratch run
    "B1_yolo26n": ("YOLO26n", "COCO", "baseline"),
    "B2_rfdetr_nano": ("RF-DETR-N", "COCO", "baseline"),
}
PRETRAINING = {"scratch": "none"}  # table display of a model's initialisation ("ImageNet", "COCO" stay as they are)
SPLITS = ("pooled", "loso_BD", "loso_UG", "loso_GH")
GENERATED = Path("results") / "tables"  # output folder, relative to the repository root
SUDAN = ("SD-GS", "SD-SOR")
NA = "--"
NOTE_MARK = "%%NOTE%% "

# per-run values (from compare.flatten + extras) exported as macros: key -> format kind
RUN_KEYS = {
    "APm_par": "pct", "APm_wbc": "pct", "AP_par": "pct", "F1_par": "pct", "AP_wbc": "pct", "Pm_par": "pct",
    "Rm_par": "pct",
    "AP_par_BD": "pct", "AP_par_UG": "pct", "AP_par_GH": "pct", "ECE_par": "pct", "ECE_par_raw": "pct",
    "ECE_wbc": "pct", "pt_auroc": "auc", "pt_sens": "pct", "pt_spec": "pct", "pt_referral": "pct",
    "field_sens": "pct", "field_spec": "pct", "dens_within25": "pct", "species_acc": "pct",
    "params": "mparams", "macs_G": "f2", "fp32_MB": "f2", "fp16_MB": "f2", "int8_MB": "f2",
    "fp16_F1_min": "f3", "int8_F1_min": "f3", "train_h": "f2", "pt_tau": "int", "field_k": "int",
    **{f"sd_{s}_{m}": k for s in ("GS", "SOR") for m, k in (
        ("auroc", "auc"), ("sens", "pct"), ("spec", "pct"), ("referral", "pct"), ("sens_at_spec95", "pct"),
        ("within25", "pct"), ("species", "pct"))},
}


# ---------------------------------------------------------------- formatting

def fmt(v, kind: str) -> str:
    if v is None or isinstance(v, bool) or not isinstance(v, int | float) or not math.isfinite(v):
        return NA
    if kind == "pct":
        return f"{v * 100:.1f}"
    if kind == "auc":
        return f"{v:.3f}"
    if kind == "mparams":
        return f"{v / 1e6:.2f}"
    if kind == "f2":
        return f"{v:.2f}"
    if kind == "f3":
        return f"{v:.3f}"
    if kind == "int":
        return f"{int(round(v)):,}".replace(",", "{,}")
    if kind == "ms":
        return f"{v:.0f}"
    if kind == "signed_pts":  # AP difference in points, with a typographic sign
        return _sign(f"{v * 100:+.1f}")
    if kind == "signed_auc":
        return _sign(f"{v:+.3f}")
    return str(v)


def _sign(s: str) -> str:
    return ("$-$" + s[1:]) if s.startswith("-") else ("$+$" + s[1:]) if s.startswith("+") else s


def cell(stat: tuple | None, kind: str, sd: bool = True) -> str:
    """(mean, sd, n) -> 'mean ± sd' (sd only when n > 1)."""
    if not stat:
        return NA
    m, s, n = stat
    out = fmt(m, kind)
    if sd and s is not None and n > 1 and out != NA:
        out += r"\,$\pm$\," + (fmt(s, kind) if kind not in ("pct",) else f"{s * 100:.1f}")
    return out


def tex_escape(s: str) -> str:
    return re.sub(r"([&%$#_{}])", r"\\\1", str(s))


# ---------------------------------------------------------------- runs

def discover_states(root: Path) -> list[Path]:
    base = root / "results" / "kaggle"
    cands = sorted(set(base.glob("*/plasmolite_state")) | set(base.glob("*/v*/plasmolite_state")))
    return [c for c in cands if (c / "runs").is_dir()]


def collect_runs(states: list[Path]) -> tuple[list[dict], list[dict]]:
    keep: dict[str, dict] = {}
    excluded: list[dict] = []
    for st in states:
        for r in read_all_metrics(st):
            rid = r["run"]["run_id"]
            mt = r.get("metrics_test") or r.get("metrics_sudan") or {}
            reason = ("pipeline check run" if is_check_run(r["run"]) else "no metrics" if not mt else
                      f"analysis version {mt.get('plan') or 'untagged'}" if mt.get("plan") != "v2" else None)
            if reason:
                excluded.append({"run_id": rid, "state": str(st), "reason": reason})
                continue
            d = Path(r["dir"])
            r["state"] = str(st)
            r["mtime"] = max((p.stat().st_mtime for p in d.glob("metrics_*.json")), default=0.0)
            r["commissioning_sudan"] = read_json(d / "commissioning_sudan.json")
            r["paired"] = [read_json(f) for f in sorted(d.glob("paired_*.json"))]
            r["log_params"] = _baseline_params(d)
            if rid in keep:
                # a later session restores finished runs from the earlier one (identical metrics), while local CPU
                # work (fp16 re-export, commissioning, paired tests) lives in the copy it was run on: prefer the most
                # complete copy, then the newest
                win, lose = (r, keep[rid]) if (_completeness(r), r["mtime"]) > (_completeness(keep[rid]),
                                                                               keep[rid]["mtime"]) else (keep[rid], r)
                excluded.append({"run_id": rid, "state": lose["state"], "reason": "duplicate (less complete or older)"})
                keep[rid] = win
            else:
                keep[rid] = r
    return sorted(keep.values(), key=lambda r: r["run"]["run_id"]), excluded


def _completeness(r: dict) -> tuple:
    ex = r.get("export") or {}
    return (bool(r.get("metrics_test")), bool(r.get("metrics_sudan")), bool(ex.get("fp16")),
            bool(r.get("commissioning_sudan")), len([p for p in r.get("paired") or [] if p]))


def _baseline_params(d: Path) -> float | None:
    """Parameter count printed by the baseline frameworks (Ultralytics: '... summary (fused): ... N parameters';
    Lightning, used by RF-DETR: 'Total params: 30.4 M')."""
    for log in sorted(d.glob("*train*.log")):
        text = log.read_text(encoding="utf-8", errors="replace")
        m = re.findall(r"summary \(fused\):[^\n]*?([\d,]+) parameters", text) or \
            re.findall(r"number of params:\s*([\d,]+)", text)
        if m:
            return float(m[-1].replace(",", ""))
        m = re.findall(r"Total params:\s*([\d.]+)\s*M", text)
        if m:
            return float(m[-1]) * 1e6
    return None


def extras(r: dict) -> dict:
    ex = r.get("export") or {}
    par = ex.get("parity") or {}
    pap = ex.get("parity_AP") or {}
    nan = float("nan")
    out = {"fp16_MB": ex["fp16"]["bytes"] / 1e6 if ex.get("fp16") else nan,
           "fp32_F1_min": par.get("fp32_vs_torch_detection_F1_min", nan),
           "fp16_F1_min": par.get("fp16_vs_torch_detection_F1_min", nan),
           "int8_F1_min": par.get("int8_vs_torch_detection_F1_min", par.get("int8_vs_fp32_detection_F1_min", nan)),
           "fp32_F1_mean": par.get("fp32_vs_torch_detection_F1_mean", nan),
           "fp16_F1_mean": par.get("fp16_vs_torch_detection_F1_mean", nan),
           "int8_F1_mean": par.get("int8_vs_torch_detection_F1_mean", par.get("int8_vs_fp32_detection_F1_mean", nan)),
           "parity_n": par.get("n_fields", nan),
           **{f"parityAP_{k}": (pap.get(k) or {}).get("par", nan) for k in ("torch", "fp16", "int8")}}
    # parasite precision and recall at the frozen object threshold, averaged over sites like the site-mean AP
    sites = ((((r.get("metrics_test") or {}).get("objects") or {}).get("par") or {}).get("per_site") or {}).values()
    for key, name in (("Pm_par", "precision"), ("Rm_par", "recall")):
        vals = [float(s[name]) for s in sites if _finite(s.get(name))]
        out[key] = float(np.mean(vals)) if vals else nan
    if r.get("log_params"):
        out["params"] = r["log_params"]
    return out


def aggregate(rows: list[dict]) -> dict[tuple[str, str], dict]:
    groups: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for r in rows:
        f = flatten(r)
        f.update({k: v for k, v in extras(r).items() if k not in f or not _finite(f.get(k))})
        groups[(r["run"]["exp"], r["run"]["split"])].append(f)
    out = {}
    for key, fl in groups.items():
        agg: dict = {"n": len(fl), "seeds": sorted(int(f["seed"]) for f in fl), "run_ids": sorted(f["run_id"] for f in fl)}
        for k in {k for f in fl for k in f}:
            vals = [float(f[k]) for f in fl if _finite(f.get(k))]
            if vals:
                agg[k] = (float(np.mean(vals)), float(np.std(vals, ddof=1)) if len(vals) > 1 else None, len(vals))
        out[key] = agg
    return out


def _finite(v) -> bool:
    return isinstance(v, int | float) and not isinstance(v, bool) and math.isfinite(v)


# ---------------------------------------------------------------- macros

SHORT = {"ABL_no_white_balance": "ABLwb", "ABL_no_stain_colour": "ABLcol",   # the ablations share the prefix "ABL"
         "ABL_scale050": "ABLs050", "ABL_scale100": "ABLs100",               # input-resolution ablation
         "E1_heatnet_s_noGH": "E1noGH", "B1_yolo26n_noGH": "B1noGH",          # Uganda-only runs share E1/B1
         "C1_cascade_s_noGH": "C1noGH",
         "A2_mnv4_imagenet_lr002": "A2lr"}                                    # must not collide with A2


def short_id(name: str) -> str:
    """Macro prefix of an experiment id or run id ("E1_heatnet_s__pooled__s0" -> "E1")."""
    exp = name.split("__")[0]
    return SHORT.get(exp, exp.split("_")[0])


def run_macros(agg: dict) -> dict[str, str]:
    m: dict[str, str] = {}
    for (exp, split), a in agg.items():
        short = short_id(exp)
        m[f"{short}/{split}/nseeds"] = str(a["n"])
        for k, kind in RUN_KEYS.items():
            if k in a:
                mean, sd, n = a[k]
                base = f"{short}/{split}/{k}"
                m[base] = fmt(mean, kind)
                m[base + "/pm"] = cell(a[k], kind)
                if sd is not None:
                    m[base + "/sd"] = fmt(sd, kind) if kind != "pct" else f"{sd * 100:.1f}"
    return m


RANGE_KEYS = ("APm_par", "sd_GS_auroc", "sd_SOR_auroc")
RANGE_RUNS = (("E1_heatnet_s", "pooled"), ("ABL_no_white_balance", "pooled"), ("ABL_scale050", "pooled"))


def range_macros(rows: list[dict]) -> dict[str, str]:
    """Lowest and highest seed of the headline metrics (<short>/<split>/<key>/min|max): shows whether two
    configurations overlap across seeds, which a mean and sd do not."""
    m = {}
    for exp, split in RANGE_RUNS:
        fl = [flatten(r) for r in rows if (r["run"]["exp"], r["run"]["split"]) == (exp, split)]
        for k in RANGE_KEYS:
            vals = [float(f[k]) for f in fl if _finite(f.get(k))]
            if len(vals) > 1:
                base = f"{short_id(exp)}/{split}/{k}"
                m[base + "/min"], m[base + "/max"] = fmt(min(vals), RUN_KEYS[k]), fmt(max(vals), RUN_KEYS[k])
    return m


def paired_macros(rows: list[dict]) -> dict[str, str]:
    m = {}
    for r in rows:
        for pr in r.get("paired") or []:
            if not pr:
                continue
            a, b = short_id(pr["run_a"]), short_id(pr["run_b"])
            sa, sb = pr["run_a"].rsplit("__s", 1)[-1], pr["run_b"].rsplit("__s", 1)[-1]
            for cls, res in (pr.get("classes") or {}).items():
                sm = res["site_mean"]
                # seed-specific keys (paired/E1-B1/pooled/s1/par/...); the unsuffixed key is the seed-0 pair
                for k in [f"paired/{a}-{b}/{pr['split']}/s{sa}" + (f"-s{sb}" if sb != sa else "") + f"/{cls}"] + \
                        ([f"paired/{a}-{b}/{pr['split']}/{cls}"] if sa == sb == "0" else []):
                    m[k + "/diff"] = fmt(sm["diff"], "signed_pts")
                    m[k + "/lo"] = fmt(sm["ci95"][0], "signed_pts")
                    m[k + "/hi"] = fmt(sm["ci95"][1], "signed_pts")
                    m[k + "/noninf"] = "yes" if res.get("non_inferior") else "no"
                    m[k + "/margin"] = fmt(res.get("margin"), "signed_pts")
    return m


def h7_macros(h7_dir: Path) -> tuple[dict[str, str], dict]:
    m, raw = {}, {}
    for f in sorted(h7_dir.glob("*.json")):
        d = read_json(f) or {}
        model = d.get("model", f.stem)
        raw[model] = d
        for set_name, s in (d.get("sets") or {}).items():
            m[f"H7/{model}/{set_name}/verdict"] = s.get("verdict", NA)
            m[f"H7/{model}/{set_name}/seeds"] = ",".join(map(str, s.get("seeds", [])))
            for site, r in (s.get("sites") or {}).items():
                k = f"H7/{model}/{set_name}/{site}"
                m[k + "/diff"] = fmt(r["diff"], "signed_auc")
                m[k + "/lo"] = fmt(r["ci95"][0], "signed_auc")
                m[k + "/hi"] = fmt(r["ci95"][1], "signed_auc")
                m[k + "/nogh"] = fmt(r["auroc_nogh"], "auc")
                m[k + "/pooled"] = fmt(r["auroc_pooled"], "auc")
    return m, raw


# Retail names for phones that report only a model code (ro.product.model). Keyed on the model, not the SoC code,
# because one SoC code covers several retail chips (MT6769 is Helio G70/G80/G85).
# TECNO KJ5 = Tecno Spark 20 with MediaTek Helio G85 (MT6769Z): GSMArena "Models: KJ5, KJ5n"
# (https://www.gsmarena.com/tecno_spark_20-12722.php), Wikipedia "Tecno Spark 20" (KJ5), DeviceAtlas KJ5.
DEVICE_NAMES = {"TECNO KJ5": {"maker": "Tecno", "model": "Spark 20", "soc": "MediaTek Helio G85"}}


def device_name(dev: dict, maker: bool = True) -> str:
    """'Google Pixel 9' / 'Tecno Spark 20' (maker=False: 'Pixel 9' / 'Spark 20')."""
    known = DEVICE_NAMES.get(str(dev.get("model") or ""))
    make, model = (known["maker"], known["model"]) if known else (dev.get("manufacturer") or "", dev.get("model") or "")
    return f"{make} {model}".strip() if maker else str(model)


def device_soc(dev: dict) -> str:
    known = DEVICE_NAMES.get(str(dev.get("model") or ""))
    return known["soc"] if known else str(dev.get("soc_model") or NA)


def bench_results(bench_dir: Path) -> list[dict]:
    """Newest benchmark per device label."""
    out = []
    for dev in sorted(p for p in bench_dir.glob("*") if p.is_dir()):
        runs = sorted(dev.glob("*/bench.json"))
        if runs:
            out.append(read_json(runs[-1]))
    return out


RAM_SIZES_GB = (1, 1.5, 2, 3, 4, 6, 8, 10, 12, 16, 18, 24, 32)  # marketed phone RAM sizes


def installed_ram_gb(mem_total_mb: float | None) -> str:
    """Installed RAM: the smallest marketed size not below MemTotal (/proc/meminfo excludes kernel-reserved memory,
    so MemTotal is always somewhat below the installed amount: 11,571 MB on a 12 GB Pixel 9)."""
    if not mem_total_mb:
        return NA
    gb = mem_total_mb / 1024
    return f"{next((s for s in RAM_SIZES_GB if s >= gb), math.ceil(gb)):g}"


def bench_macros(benches: list[dict]) -> dict[str, str]:
    m = {}
    for b in benches:
        dev = b["device_label"]
        m[f"bench/{dev}/name"] = tex_escape(device_name(b["device"]))
        m[f"bench/{dev}/soc"] = tex_escape(device_soc(b["device"]))
        m[f"bench/{dev}/ram"] = fmt(b["device"].get("ram_total_mb"), "int")
        m[f"bench/{dev}/ram_gb"] = installed_ram_gb(b["device"].get("ram_total_mb"))
        cpu_mhz = [x for x in b["device"].get("cpu_max_mhz") or [] if x]
        if cpu_mhz:
            m[f"bench/{dev}/cpu_ghz"] = f"{max(cpu_mhz) / 1000:.2f}"  # fastest core of the phone (unpinned)
        m[f"bench/{dev}/android"] = tex_escape(str(b["device"].get("android") or NA))
        m[f"bench/{dev}/airplane"] = "on" if b["device"].get("airplane_mode") else "off"
        proto = b.get("protocol") or {}
        m[f"bench/{dev}/runs"], m[f"bench/{dev}/warmup"] = fmt(proto.get("runs"), "int"), fmt(proto.get("warmup"), "int")
        therm = [s.get("thermal_status") for c in b["configs"] for s in (c.get("state_before") or {},
                                                                         c.get("state_after") or {})]
        therm = [t for t in therm if isinstance(t, int)]
        m[f"bench/{dev}/thermal_max"] = str(max(therm)) if therm else NA
        mhz = [x for x in (proto.get("affinity") or {}).get("max_mhz") or [] if x]
        if mhz:
            m[f"bench/{dev}/pinned_ghz"] = f"{max(mhz) / 1000:.2f}"
            m[f"bench/{dev}/pinned_n"] = str(len(proto["affinity"]["cpus"]))
        best: dict[str, dict] = {}
        for c in b["configs"]:
            t = c["timing"]
            if t.get("error"):
                continue
            k = f"bench/{dev}/{c['variant']}/{c['ep']}/t{c['threads']}"
            m[k + "/p50"], m[k + "/p95"] = fmt(t["p50_ms"], "ms"), fmt(t["p95_ms"], "ms")
            m[k + "/peak"] = fmt(t["peak_rss_kb"] / 1024, "ms")
            m[k + "/load"] = fmt(t["load_ms"], "ms")
            if c["variant"] not in best or t["p95_ms"] < best[c["variant"]]["timing"]["p95_ms"]:
                best[c["variant"]] = c
        for v, c in best.items():
            t = c["timing"]
            k = f"bench/{dev}/{v}/best"
            m[k + "/p95"], m[k + "/p50"] = fmt(t["p95_ms"], "ms"), fmt(t["p50_ms"], "ms")
            m[k + "/peak"] = fmt(t["peak_rss_kb"] / 1024, "ms")
            m[k + "/cfg"] = f"{'XNNPACK' if c['ep'] == 'xnnpack' else 'CPU'} EP, {c['threads']} thread(s)"
            same = (c.get("parity") or {}).get("vs_host_same_model") or {}
            m[k + "/parityF1"] = fmt(same.get("detection_F1_min"), "f3")
    return m


TRANSFER_SETTINGS = (("SD-GS", "Sudan GS", "patients"), ("SD-SOR", "Sudan SOR", "patients"),
                     ("BD", "Bangladesh held out", "patients"), ("UCL", "UCL", "samples"))
# chart colours (dataviz reference palette): accent = categorical slot 1; the rest are its ink, grid and axis tokens
ACCENT, MUTED, INK, INK2, GRID = "#2a78d6", "#898781", "#0b0b0b", "#52514e", "#e1e0d9"


def transfer_rows(ucl: dict, bd: dict) -> list[tuple[str, list[tuple[str, dict]]]]:
    """Paired AUROC differences (diff, lo, hi) for the transfer figure, from the same files as the tables.

    Sudan values come from the UCL analysis's Sudan counterparts (same scores and bootstrap as its Sudan columns). At
    Bangladesh the models were trained without Bangladesh, so "with / without Ghana" there means UG+GH / UG."""
    upairs = {(p["a"], p["b"]): p for p in ucl.get("pairs") or [] if p.get("ucl")}
    bpairs = {(p["a"], p["b"]): p for p in bd.get("pairs") or []}

    def est(rec: dict | None) -> tuple | None:
        return (rec["diff"], rec["ci95"][0], rec["ci95"][1]) if rec and rec.get("ci95") else None

    def values(ucl_key: tuple[str, str], bd_key: tuple[str, str] | None) -> dict:
        p, b = upairs.get(ucl_key), bpairs.get(bd_key) if bd_key else None
        vals = {"UCL": est(p["ucl"]) if p else None, "BD": est(b)}
        vals.update({h: est(((p or {}).get("sudan") or {}).get(h)) for h in SUDAN})
        return {k: v for k, v in vals.items() if v}

    with_bd = {"E1_heatnet_s", "B1_yolo26n"}  # the models also trained on Uganda only for the Bangladesh analysis
    ghana = [(UCL_LABEL[e], values((f"{e}/loso_GH", f"{e}/pooled"), (f"{e}_noGH", e) if e in with_bd else None))
             for e in UCL_LABEL]
    stage = [("trained with Ghana", values(("C1_cascade_s/pooled", "E1_heatnet_s/pooled"), None)),
             ("trained without Ghana", values(("C1_cascade_s/loso_GH", "E1_heatnet_s/loso_GH"),
                                              ("C1_cascade_s_noGH", "E1_heatnet_s_noGH")))]
    versus = [(f"HeatNet-S vs {UCL_LABEL[b]}", values(("E1_heatnet_s/pooled", f"{b}/pooled"), ("E1_heatnet_s", b)))
              for b in ("B1_yolo26n", "B2_rfdetr_nano")]
    # each title names the effect and what A and B are, so a dot can be read without the caption
    panels = [("(a) Effect of leaving Ghana out of training (A: trained without Ghana; B: trained with Ghana)", ghana),
              ("(b) Effect of the second stage (A: HeatNet-S + second stage; B: HeatNet-S alone)", stage),
              ("(c) HeatNet-S compared with each pretrained detector, all trained with Ghana (A: HeatNet-S; "
               "B: the detector)", versus)]
    return [(title, rows) for title, rows in panels if any(r[1] for r in rows)]


SIZE_MARK = {"E1_heatnet_s": ("o", ACCENT, ACCENT), "B1_yolo26n": ("s", INK2, "white"),
             "B2_rfdetr_nano": ("^", INK2, INK2)}  # marker, edge, fill: the shape repeats the colour cue in greyscale


def size_macros(size: dict) -> dict[str, str]:
    """size/<model>/<setting>/{auroc,lo,hi} (tools/external_analysis.py size-auroc) and size/ratio/<model>: parameters relative to
    HeatNet-S, one decimal."""
    m: dict[str, str] = {}
    models = size.get("models") or {}
    for site, s in (size.get("settings") or {}).items():
        for exp, r in (s.get("models") or {}).items():
            k = f"size/{short_id(exp)}/{site}"
            m[k + "/auroc"], m[k + "/lo"], m[k + "/hi"] = (fmt(v, "auc") for v in (r["auroc"], *r["ci95"]))
    base = (models.get("E1_heatnet_s") or {}).get("params")
    for exp, d in models.items():
        if base and d.get("params") and exp != "E1_heatnet_s":
            m[f"size/ratio/{short_id(exp)}"] = f"{d['params'] / base:.1f}"
    return m


def figure_size(size: dict, out: Path) -> bool:
    """Patient-level AUROC (95% CI) against parameter count, one small panel per external setting, for the models
    trained on all sources (Uganda and Ghana at Bangladesh). Shape and colour both identify the model."""
    found = size.get("settings") or {}
    settings = [(k, found[k]) for k, _n, _u in TRANSFER_SETTINGS if (found.get(k) or {}).get("models")]
    models = {e: d for e in SIZE_MARK if (d := (size.get("models") or {}).get(e))}  # HeatNet-S first
    if not settings or not all(d.get("params") for d in models.values()):
        return False
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import FixedLocator, NullLocator

    vals = [v for _, s in settings for r in s["models"].values() for v in r["ci95"]]
    ylo, yhi = math.floor(min(vals) * 10) / 10, min(1.0, math.ceil(max(vals) * 10) / 10)
    params = {exp: d["params"] / 1e6 for exp, d in models.items()}
    xs = sorted(params.values())
    style = {"font.size": 7, "font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"],
             "pdf.fonttype": 42, "axes.linewidth": 0.6, "axes.edgecolor": MUTED, "xtick.color": INK2,
             "ytick.color": INK2, "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2.5,
             "ytick.major.size": 2.5, "text.color": INK, "axes.labelcolor": INK2}
    ncol = 2
    nrow = math.ceil(len(settings) / ncol)
    with plt.rc_context(style):
        fig, axes = plt.subplots(nrow, ncol, figsize=(3.45, 1.4 * nrow + 0.6), sharex=True, sharey=True,
                                 squeeze=False)
        for ax, (site, s) in zip(axes.flat, settings, strict=False):
            for y in np.arange(ylo, yhi + 1e-9, 0.1):
                ax.axhline(y, color=GRID, lw=0.5, zorder=0)
            for exp, r in s["models"].items():
                mk, edge, fill = SIZE_MARK.get(exp, ("D", INK2, INK2))
                x = params[exp]
                ax.plot([x, x], r["ci95"], color=edge, lw=1.1, solid_capstyle="butt", zorder=2)
                ax.plot([x], [r["auroc"]], mk, ms=4.2, mew=1.0, mec=edge, mfc=fill, zorder=3)
            any_r = next(iter(s["models"].values()))
            unit = "samples" if site == "UCL" else "patients"
            ax.set_title(f"{s['name']}\n{any_r['n']} {unit}", fontsize=7, color=INK, pad=3, linespacing=1.15)
            ax.set_xscale("log")
            ax.set_xlim(xs[0] / 2.2, xs[-1] * 2.2)
            ax.xaxis.set_major_locator(FixedLocator(xs))
            ax.xaxis.set_minor_locator(NullLocator())
            ax.set_xticklabels([f"{x:.2f}" if x < 1 else f"{x:.1f}" for x in xs])
            ax.set_ylim(ylo, yhi)
            for side in ("top", "right"):
                ax.spines[side].set_visible(False)
        for ax in axes.flat[len(settings):]:
            ax.set_visible(False)
        fig.supxlabel("Parameters (millions, log scale)", fontsize=7, color=INK2, y=0.1)
        fig.supylabel("Patient-level AUROC", fontsize=7, color=INK2, x=0.01)
        handles = [Line2D([0], [0], linestyle="none", marker=SIZE_MARK[e][0], ms=4.2, mew=1.0, mec=SIZE_MARK[e][1],
                          mfc=SIZE_MARK[e][2], label=d["name"]) for e, d in models.items()]
        fig.legend(handles=handles, loc="lower center", ncol=len(handles), frameon=False, bbox_to_anchor=(0.56, -0.01),
                   handletextpad=0.3, columnspacing=1.4)
        fig.subplots_adjust(left=0.15, right=0.98, top=0.9, bottom=0.2, hspace=0.62, wspace=0.12)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, metadata={"Creator": None, "Producer": None, "CreationDate": None})
        plt.close(fig)
    return True


def figure_transfer(ucl: dict, bd: dict, out: Path) -> bool:
    """Forest plot: paired AUROC differences with 95% CIs, one column per test setting. Filled accent marks: CI
    excludes 0; open grey marks: CI includes 0 (the fill repeats the colour cue, so it survives greyscale)."""
    panels = transfer_rows(ucl, bd)
    if not panels:
        return False
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import MultipleLocator

    vals = [v for _, rows in panels for _, d in rows for v in d.values()]
    xlim = (math.floor((min(v[1] for v in vals) - 0.03) * 10) / 10, math.ceil((max(v[2] for v in vals) + 0.03) * 10) / 10)
    n_of = {"UCL": next((p["ucl"]["n_patients"] for p in ucl.get("pairs") or [] if p.get("ucl")), None),
            "BD": next((p["n_patients"] for p in bd.get("pairs") or []), None)}
    for h in SUDAN:
        n_of[h] = next((p["sudan"][h]["n_patients"] for p in ucl.get("pairs") or [] if h in (p.get("sudan") or {})), None)
    heights = [len(rows) for _, rows in panels]
    # inches: one data row; a panel title; the column titles; the x-axis and legend band; the row-label margin
    row_in, title_in, cols_in, bottom_in, left_in, width = 0.17, 0.26, 0.34, 0.74, 1.55, 7.0
    plot_in = row_in * sum(heights)
    height = cols_in + title_in * len(panels) + plot_in + bottom_in
    style = {"font.size": 7.5, "font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"],
             "pdf.fonttype": 42, "axes.linewidth": 0.6, "axes.edgecolor": MUTED, "xtick.color": INK2,
             "xtick.major.width": 0.6, "xtick.major.size": 2.5, "ytick.major.size": 0, "text.color": INK}
    with plt.rc_context(style):
        fig = plt.figure(figsize=(width, height))
        # hspace is a fraction of the mean axes height: one panel title fits in each gap between panel rows
        gs = fig.add_gridspec(len(panels), len(TRANSFER_SETTINGS), height_ratios=heights, left=left_in / width,
                              right=0.99, top=1 - (cols_in + title_in) / height, bottom=bottom_in / height,
                              wspace=0.10, hspace=title_in / (plot_in / len(panels)))
        for pi, (title, rows) in enumerate(panels):
            for si, (key, name, unit) in enumerate(TRANSFER_SETTINGS):
                ax = fig.add_subplot(gs[pi, si])
                ys = np.arange(len(rows))[::-1]
                ax.xaxis.set_major_locator(MultipleLocator(0.1 if xlim[1] - xlim[0] <= 0.5 else 0.2))
                for x in ax.xaxis.get_major_locator().tick_values(*xlim):
                    if abs(x) > 1e-9:
                        ax.axvline(x, color=GRID, lw=0.5, zorder=0)
                ax.axvline(0.0, color=MUTED, lw=0.8, zorder=1)
                for y, (_, d) in zip(ys, rows, strict=True):
                    v = d.get(key)
                    if not v:
                        ax.text(0.5, y, "not run", transform=ax.get_yaxis_transform(), ha="center", va="center",
                                color=MUTED, fontsize=6.5, zorder=4,
                                bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.6})
                        continue
                    colour = ACCENT if v[1] > 0 or v[2] < 0 else MUTED
                    ax.plot([v[1], v[2]], [y, y], color=colour, lw=1.3, solid_capstyle="butt", zorder=2)
                    ax.plot([v[0]], [y], "o", ms=4.2, mew=1.0, mec=colour, zorder=3,
                            mfc=colour if colour == ACCENT else "white")
                ax.set_xlim(xlim)
                ax.set_ylim(-0.6, len(rows) - 0.4)
                ax.set_yticks(ys)
                ax.set_yticklabels([label for label, _ in rows] if si == 0 else [])
                for side in ("top", "right", "left"):
                    ax.spines[side].set_visible(False)
                if pi == 0:  # column title at the top of the figure, centred over its column
                    n, pos = n_of.get(key), ax.get_position()
                    fig.text((pos.x0 + pos.x1) / 2, 1 - 0.04 / height, name + (f"\n{n} {unit}" if n else ""),
                             ha="center", va="top", fontsize=7.5, fontweight="bold", linespacing=1.3)
                if pi != len(panels) - 1:
                    ax.tick_params(labelbottom=False)
                else:  # which side of zero favours which configuration, under the tick labels of every column
                    for text, dx, ha in (("← B better", -3, "right"), ("A better →", 3, "left")):
                        ax.annotate(text, xy=(0.0, 0.0), xycoords=("data", "axes fraction"), xytext=(dx, -15),
                                    textcoords="offset points", ha=ha, va="top", fontsize=6.5, color=INK2)
                if si == 0:  # panel title in the band above its row of axes
                    pos = ax.get_position()
                    fig.text(0.006, pos.y1 + 0.3 * title_in / height, title, ha="left", va="bottom", fontsize=7.5,
                             fontstyle="italic", color=INK)
        plot_left = gs.get_subplot_params(fig).left  # one x-axis label for all columns, centred under the plot area
        fig.text((plot_left + 0.99) / 2, 0.34 * bottom_in / height, "Difference in AUROC (A − B)", ha="center",
                 va="bottom", color=INK2)
        handles = [Line2D([0], [0], color=ACCENT, lw=1.3, marker="o", ms=4.2, mfc=ACCENT, mec=ACCENT,
                          label="95% CI excludes 0: A and B differ"),
                   Line2D([0], [0], color=MUTED, lw=1.3, marker="o", ms=4.2, mfc="white", mec=MUTED,
                          label="95% CI includes 0: no clear difference")]
        fig.legend(handles=handles, loc="lower center", ncol=2, frameon=False,
                   bbox_to_anchor=((plot_left + 0.99) / 2, -0.01), handlelength=2.2, columnspacing=2.0)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, metadata={"Creator": None, "Producer": None, "CreationDate": None})
        plt.close(fig)
    return True


def manifest_macros(root: Path) -> dict[str, str]:
    """External-cohort sizes from data/MANIFEST.json."""
    man = read_json(root / "data" / "MANIFEST.json") or {}
    sd = next((d for d in man.get("datasets") or [] if "Sudan" in d.get("name", "")), None)
    if not sd:
        return {}
    return {"data/SD/images": fmt(sd.get("n_images_usable"), "int"), "data/SD/patients": fmt(sd.get("n_patients_usable"), "int"),
            "data/SD/positive": fmt(sd.get("n_patients_positive_usable"), "int"),
            "data/SD/negative": fmt(sd.get("n_patients_negative_usable"), "int")}


def data_macros(state: Path | None) -> dict[str, str]:
    if state is None:
        return {}
    d = state / "data" / "v2"
    audit, qc, si = read_json(d / "audit" / "audit.json") or {}, read_json(d / "frame_qc.json") or {}, \
        read_json(d / "splits" / "SPLITS_INDEX.json") or {}
    m = {}
    by_site: dict[str, dict] = defaultdict(lambda: defaultdict(float))
    for v in (audit.get("sources") or {}).values():
        s = by_site[v["site"]]
        for k in ("images", "annotated_images", "parasites", "wbc", "negative_fields", "groups"):
            s[k] += float(v.get(k) or 0)
    fov_fit: dict[str, list[float]] = defaultdict(lambda: [0.0, 0.0])  # site -> [fields with a fitted circle, fields]
    for v in (audit.get("sources") or {}).values():
        if v.get("fov_ok_share") is not None and v.get("images"):
            fov_fit[v["site"]][0] += float(v["fov_ok_share"]) * float(v["images"])
            fov_fit[v["site"]][1] += float(v["images"])
    for site, s in by_site.items():
        for k, v in s.items():
            m[f"data/{site}/{k}"] = fmt(v, "int")
        if fov_fit[site][1]:  # share of fields whose field-of-view circle was fitted (otherwise a fallback scale)
            m[f"data/{site}/fov_fit"] = f"{100 * fov_fit[site][0] / fov_fit[site][1]:.1f}"
    m["data/total/images"] = fmt(sum(s["images"] for s in by_site.values()), "int")
    m["data/total/parasites"] = fmt(sum(s["parasites"] for s in by_site.values()), "int")
    for src, v in (qc.get("sources") or {}).items():
        m[f"data/qc/{src}/inside"] = f"{v['inside'] * 100:.2f}"
        m[f"data/qc/{src}/labels"] = fmt(v["labels"], "int")
    m["data/qc/violations"] = str(len(qc.get("violations") or []))
    for split, v in si.items():
        for part in ("train", "val", "test", "commission_pool"):
            if part in v:
                m[f"split/{split}/{part}"] = fmt(v[part], "int")
    return m


def config_macros(root: Path) -> dict[str, str]:
    """Design settings quoted in the methods, read from configs/pipeline.yaml and the training defaults."""
    import yaml

    from plasmolite.train.loop import DEFAULT_TRAIN

    cfg = yaml.safe_load((root / "configs" / "pipeline.yaml").read_text(encoding="utf-8"))
    exps = {e["id"]: e for e in cfg.get("experiments") or [] if isinstance(e, dict) and "id" in e}
    t = {**DEFAULT_TRAIN, **((exps.get("E1_heatnet_s") or {}).get("train") or {})}
    an, ex, data = cfg["eval"]["analysis"], cfg["export"], cfg["data"]
    m = {"cfg/epochs": str(t["epochs"]), "cfg/batch_images": str(t["batch_images"]),
         "cfg/crops_per_image": str(t["crops_per_image"]), "cfg/crop": str(t["crop"]), "cfg/lr": f"{t['lr']:g}",
         "cfg/weight_decay": f"{t['weight_decay']:g}", "cfg/warmup_steps": str(t["warmup_steps"]),
         "cfg/ema": f"{t['ema']:g}", "cfg/input_scale": f"{t['input_scale']:g}", "cfg/jpeg_p": f"{t['jpeg_p']:g}",
         "cfg/scale_jitter": f"{t['scale_jitter'][0]:g}--{t['scale_jitter'][1]:g}",
         "cfg/fov_px": fmt(data["target_fov_px"], "int"), "cfg/input_hw": str(ex["input_hw"][0]),
         "cfg/spec_target": f"{an['spec_target'] * 100:g}", "cfg/tau_fields": str(an["tau_fields"]),
         "cfg/cal_floor": f"{an['cal_floor']:g}", "cfg/n_boot": fmt(an["n_boot"], "int"),
         "cfg/min_wbc": str(an["min_wbc"]), "cfg/frame_min_inside": f"{data['frame_qc']['min_inside'] * 100:g}",
         "cfg/frame_min_labels": str(data["frame_qc"]["min_labels"]), "cfg/opset": str(ex["opset"]),
         "cfg/ort": ex["onnxruntime"].split("==")[-1],
         "cfg/pooled_ratios": "/".join(f"{x * 100:g}" for x in data["splits"]["pooled_ratios"])}
    yolo = exps.get("B1_yolo26n") or {}
    if yolo:
        m["cfg/yolo_package"] = tex_escape(str(yolo.get("package", "")).replace("==", " "))
        m["cfg/yolo_imgsz"] = str((yolo.get("train") or {}).get("imgsz", NA))
    rfd = exps.get("B2_rfdetr_nano") or {}
    if rfd:
        m["cfg/rfdetr_res"] = str((rfd.get("train") or {}).get("resolution", NA))
        m["cfg/rfdetr_package"] = tex_escape(re.sub(r"\[.*?\]", "", str(rfd.get("package", ""))).replace("==", " "))
    m.update(method_macros(an))
    return m


def method_macros(analysis_cfg: dict) -> dict[str, str]:
    """Inference, loss, matching, quality-gate and baseline settings, read from the code that applies them."""
    import inspect

    from plasmolite.baselines.common import MIN_CONF, RFDETR_TILE, TILE_OVERLAP
    from plasmolite.eval.analyze import DEFAULT_ANALYSIS, PV_THRESHOLD
    from plasmolite.infer import decode
    from plasmolite.train.data import focal_heatmap_loss, gaussian_sigma
    from plasmolite.train.loop import DEFAULT_TRAIN

    def default(fn, name):
        return inspect.signature(fn).parameters[name].default

    a = {**DEFAULT_ANALYSIS, **analysis_cfg}
    w = DEFAULT_TRAIN["loss_weights"]
    k = default(decode, "nms_kernel")
    return {"cfg/nms_kernel": f"{k}$\\times${k}", "cfg/topk": fmt(default(decode, "topk"), "int"),
            "cfg/focal_alpha": f"{default(focal_heatmap_loss, 'alpha'):g}",
            "cfg/focal_beta": f"{default(focal_heatmap_loss, 'beta'):g}",
            "cfg/sigma_frac": f"{default(gaussian_sigma, 'factor'):g}",
            "cfg/w_off": f"{w['off']:g}", "cfg/w_size": f"{w['size']:g}", "cfg/w_species": f"{w['species']:g}",
            "cfg/r_par": f"{a['radius_min']['par']:g}", "cfg/r_wbc": f"{a['radius_min']['wbc']:g}",
            "cfg/r_frac": f"{a['radius_frac']:g}", "cfg/gate_q": f"{a['gate_q'] * 100:g}",
            "cfg/pv_threshold": f"{PV_THRESHOLD:g}", "cfg/tile_overlap": f"{TILE_OVERLAP * 100:g}",
            "cfg/min_conf": f"{MIN_CONF:g}", "cfg/rfdetr_tile": str(RFDETR_TILE)}


def env_macros(kaggle_dir: Path) -> dict[str, str]:
    """Software of the GPU sessions (env.txt of every pulled Kaggle state); a value differing between sessions is
    reported as 'varied' so that no single session is presented as representative."""
    vals: dict[str, set[str]] = defaultdict(set)
    for f in kaggle_dir.glob("**/plasmolite_state/env.txt"):
        if "plasmolite_src" in f.parts:
            continue
        kv = dict(line.split(": ", 1) for line in f.read_text(encoding="utf-8").splitlines() if ": " in line)
        if kv.get("cuda_available") != "True":
            continue
        for key, name in (("python", "python"), ("v_torch", "torch"), ("cuda", "cuda"), ("v_timm", "timm")):
            if kv.get(key):
                vals[name].add(kv[key].split("+")[0])
    return {f"env/{name}": (next(iter(v)) if len(v) == 1 else "varied") for name, v in vals.items()}


def write_macros(path: Path, macros: dict[str, str]) -> None:
    lines = ["% Generated by `make tables` from results/ -- do not edit.",
             r"\providecommand{\R}[1]{\ifcsname plr@#1\endcsname\csname plr@#1\endcsname\else\textbf{??\detokenize{#1}}\fi}",
             "% table style (generated tables use these; a document may \\renewcommand them after this file)",
             *TABLE_MACROS]
    for k in sorted(macros):
        if re.search(r"[\\{}%#]", k):
            raise ValueError(f"bad macro key {k!r}")
        lines.append(rf"\expandafter\def\csname plr@{k}\endcsname{{{macros[k]}}}")
    atomic_write_text(path, "\n".join(lines) + "\n")


# ---------------------------------------------------------------- tables
# Layout rules shared by every table. Every table must fit a single-column text width of 433 pt at 11 pt, the
# narrowest layout the tables are used in, without a smaller font.
#  * One row per item and no two-line body cells; a model's name only on the first row of its group; groups of rows
#    separated by space or introduced by an italic group row.
#  * Numbers right-aligned under centred column names.
#  * Mean +- sd as \plsd, 95% CIs as \plci, the best value of a column as \plbest, a difference whose 95% CI excludes 0
#    as \plsig, replication outcomes as \plyes / \plno, configurations with fewer seeds marked \plone. numbers.tex
#    defines them with \providecommand, so a document can restyle them.
#  * Notes give abbreviations, units and symbols; the methods belong in the text.

TABLE_MACROS = (  # written into numbers.tex; a document may \renewcommand any of them after \input-ing it
    r"\providecommand{\plsd}[1]{\,$\pm$\,#1}",                 # sd after a mean
    r"\providecommand{\plci}[2]{\,[#1,\,#2]}",                  # 95% CI after an estimate
    r"\providecommand{\plbest}[1]{{\bfseries\boldmath#1}}",     # best value of a column
    r"\providecommand{\plsig}[1]{{\bfseries\boldmath#1}}",      # difference whose 95% CI excludes 0
    r"\providecommand{\plone}{\ensuremath{^{\ddagger}}}",       # configuration trained with one seed only
    r"\providecommand{\plyes}{\ensuremath{\checkmark}}",        # needs amssymb
    r"\providecommand{\plno}{\ensuremath{\times}}",
)
SEEDS_FULL = 3  # seeds of every configuration that is not marked
ONE_SEED_NOTE = r"\plone One seed."
NUM_WORD = {1: "one", 2: "two", 3: "three", 4: "four", 5: "five"}


def _stack(*lines: str, align: str = "c") -> str:
    """A column name over several lines (a nested tabular, bottom-aligned). Body cells are never stacked."""
    lines = tuple(x for x in lines if x)
    if len(lines) < 2:
        return lines[0] if lines else ""
    body = lines[0]
    for x in lines[1:]:  # "\\ [" would read the bracket as \\'s optional skip ("[95% CI]"): guard it
        body += r" \\ " + ("{}" if x.startswith("[") else "") + x
    return rf"\begin{{tabular}}[b]{{@{{}}{align}@{{}}}}" + body + r"\end{tabular}"


def _tabular(cols: str, head: list[str], rows: list[list[str]], note: str = "", colsep: str = "",
             groups: list[tuple[int, str]] | None = None) -> str:
    """A booktabs tabular. Column names over right- or centre-aligned columns are centred. colsep sets \\tabcolsep for
    this table only: the generated file is \\input inside a table float, which keeps the setting local. groups: an
    optional spanning header row above `head`, as (number of columns, label) pairs covering every column; each
    labelled group gets a \\cmidrule under it."""
    aligns = [c for c in cols if c in "lcr"]
    if len(aligns) != len(head):
        raise ValueError("one column name per column")
    out = [r"% Generated by `make tables` -- do not edit."]
    if colsep:  # the % keeps the line end from becoming a space when the file is read inside a box (\sbox)
        out.append(rf"\setlength{{\tabcolsep}}{{{colsep}}}%")
    out += [rf"\begin{{tabular}}{{{cols}}}", r"\toprule"]
    if groups:
        if sum(n for n, _ in groups) != len(head):
            raise ValueError("header groups must cover every column")
        cells, rules, first = [], [], 1
        for n, label in groups:
            cells.append(rf"\multicolumn{{{n}}}{{c}}{{{label}}}" if n > 1 or label else "")
            if label:
                rules.append(rf"\cmidrule(lr){{{first}-{first + n - 1}}}")
            first += n
        out += [" & ".join(cells) + r" \\", " ".join(rules)]
    out += [" & ".join(_head_cells(head, aligns)) + r" \\", r"\midrule"]
    out += [" & ".join(r) + r" \\" for r in rows]
    if not rows:
        out.append(r"\multicolumn{" + str(len(head)) + r"}{c}{(pending)} \\")
    out += [r"\bottomrule", r"\end{tabular}%"]  # no trailing space inside a box either
    if note:  # split off by build_tables into <name>_note.tex
        out.append(NOTE_MARK + note)
    return "\n".join(out) + "\n"


def _head_cells(head: list[str], aligns: list[str]) -> list[str]:
    """Column names: centred over numeric (r/c) columns, as they stand over text (l) columns."""
    return [h if a == "l" or not h or h.startswith(r"\multicolumn") else rf"\multicolumn{{1}}{{c}}{{{h}}}"
            for h, a in zip(head, aligns, strict=True)]


def _group_row(ncols: int, text: str, first: bool) -> list[str]:
    """An italic row naming the group of rows below it, with a rule above every group but the first."""
    return [("" if first else r"\midrule ") + rf"\multicolumn{{{ncols}}}{{l}}{{\textit{{{text}}}}}"]


def pm(stat: tuple | None, kind: str, best: bool = False, pad: bool = True) -> str:
    """Table cell 'mean \\plsd{sd}' (sd only when n > 1; otherwise an invisible sd keeps the column aligned); the mean
    in \\plbest when it is the best value of its column."""
    if not stat:
        return NA
    m, s, n = stat
    v = fmt(m, kind)
    if v == NA:
        return NA
    if best:
        v = rf"\plbest{{{v}}}"
    if s is not None and n > 1 and _finite(s):
        return v + rf"\plsd{{{fmt(s, kind)}}}"
    return v + (rf"\phantom{{\plsd{{{fmt(0.0, kind)}}}}}" if pad else "")


def _best(values: list, kind: str, higher: bool = True) -> list[bool]:
    """Which entries hold the best value of their column at the displayed precision (ties all count; nothing is
    marked when fewer than two values are shown)."""
    shown = [float(fmt(v, kind)) if v is not None and fmt(v, kind) != NA else None for v in values]
    ok = [x for x in shown if x is not None]
    if len(ok) < 2:
        return [False] * len(values)
    b = max(ok) if higher else min(ok)
    return [x is not None and x == b for x in shown]


def _mean(stat: tuple | None) -> float | None:
    return stat[0] if stat else None


def _bound(v) -> str:
    """A confidence bound: signed only when negative."""
    return fmt(v, "signed_auc") if _finite(v) and v < 0 else fmt(v, "auc")


def diff_ci(d, lo, hi, sig: bool | None = None, ci: bool = True) -> str:
    """'+0.220 [0.146, 0.294]': a signed AUROC difference with its 95% CI, in \\plsig when the CI excludes 0 (or when
    `sig` says so, e.g. from a recorded verdict)."""
    est = fmt(d, "signed_auc")
    if est == NA:
        return NA
    if sig is None:
        sig = _finite(lo) and _finite(hi) and (lo > 0 or hi < 0)
    out = rf"\plsig{{{est}}}" if sig else est
    return out + (rf"\plci{{{_bound(lo)}}}{{{_bound(hi)}}}" if ci else "")


def _seed_mark(n: int, full: int = SEEDS_FULL) -> str:
    """\\plone for a single-seed configuration, '(n seeds)' for other incomplete ones, nothing for complete ones."""
    return "" if n >= full else r"\plone" if n == 1 else f" ({n} seeds)"


def _seeds_text(n: int) -> str:
    return f"{NUM_WORD.get(n, n)} seed{'s' if n != 1 else ''}"


MODEL_GROUPS = (("E1_heatnet_s", "C1_cascade_s", "E2_heatnet_xs"), ("A1_mnv4_scratch", "A2_mnv4_imagenet"),
                ("B1_yolo26n", "B2_rfdetr_nano"))  # ours, controls with another backbone, pretrained baselines


def table_models(agg: dict, pr: bool = False) -> str:
    """Models trained on all sources (pooled split): pretraining, size and in-distribution AP. Their Sudan AUROC is in
    table_external; GMACs and file sizes of the exported HeatNet-S are in table_deploy and the macros. pr=True adds the
    parasite precision and recall at the frozen object threshold (site means)."""
    cfgs = [(g, exp, a) for g, exps in enumerate(MODEL_GROUPS) for exp in exps if (a := agg.get((exp, "pooled")))]
    keys = ("APm_par", "APm_wbc") + (("Pm_par", "Rm_par") if pr else ())
    best = {k: _best([_mean(a.get(k)) for _g, _e, a in cfgs], "pct") for k in keys}
    rows = []
    for i, (_g, exp, a) in enumerate(cfgs):
        _name, init, _role = MODELS[exp]
        rows.append([_row_label(exp) + _seed_mark(a["n"]), PRETRAINING.get(init, init),
                     cell(a.get("params"), "mparams", False), pm(a.get("APm_par"), "pct", best["APm_par"][i])]
                    + ([pm(a.get(k), "pct", best[k][i]) for k in ("Pm_par", "Rm_par")] if pr else [])
                    + [pm(a.get("APm_wbc"), "pct", best["APm_wbc"][i])])
    n = max((a["n"] for _g, _e, a in cfgs), default=SEEDS_FULL)
    head = (["Model", "Pretraining", _stack("Params", "(M)"), _stack("Parasite", "AP (\\%)")]
            + ([_stack("Parasite", "prec. (\\%)"), _stack("Parasite", "recall (\\%)")] if pr else [])
            + [_stack("WBC", "AP (\\%)")])
    return _tabular("ll" + "r" * (len(head) - 2), head, _space_groups(rows, [g for g, _e, _a in cfgs]),
                    "Pooled test split (Bangladesh, Uganda and Ghana). AP: site-mean average precision; mean $\\pm$ sd "
                    f"over {_seeds_text(n)}."
                    + (" Precision and recall: parasites, at the object threshold fitted on validation data, averaged "
                       "over sites." if pr else "")
                    + " Bold: best in column."
                    + (f" {POST_HOC} Parameters of both stages." if any(e == "C1_cascade_s" for _g, e, _a in cfgs) else "")
                    + (f" {ONE_SEED_NOTE}" if any(a["n"] == 1 for _g, _e, a in cfgs) else ""))


# explains the dagger on the second-stage label, in every table that shows that label
POST_HOC = ("$^{\\dagger}$Post hoc: a second-stage classifier, added after the Sudan results had been seen, re-scores "
            "the candidates of HeatNet-S.")


def _post_hoc_note(cfgs: list[tuple[str, str, dict]]) -> str:
    return f" {POST_HOC}" if any(exp == "C1_cascade_s" for exp, _split, _a in cfgs) else ""


def _row_label(exp: str) -> str:
    """A model's name in the first column of a result table. The second stage is listed under HeatNet-S, as an
    indented "+ second stage" with its dagger; the MobileNetV4 variants carry their initialisation."""
    if exp == "C1_cascade_s":
        return r"\quad + second stage$^{\dagger}$"
    if exp == "A2_mnv4_imagenet_lr002":  # listed under MNv4-S (ImageNet): the same model at the scratch arm's rate
        return r"\quad at lr 0.002"
    return _model_label(exp)


MINUS = r"\,$-$\,"  # between the two names of a comparison label 'A - B'


def _pair_name(exp: str) -> str:
    """A model's name inside a comparison label 'A - B' (short enough for one line)."""
    return {"C1_cascade_s": r"HeatNet-S\,+\,2nd stage"}.get(exp) or _model_label(exp).replace("$^{\\dagger}$", "")


def _err(block: dict | None) -> float:
    n = sum((block or {}).get(k, 0) for k in ("TP", "FN", "TN", "FP"))
    return (block["FP"] + block["FN"]) / n if n else float("nan")


def trust(rows_: list[dict]) -> list[dict]:
    """Referral at the Sudan hospitals for the pooled models: referral, error among all vs accepted patients, relative error
    reduction and AURC per seed; aggregated as mean, sd, n by table_trust."""
    out = []
    for exp in ("E1_heatnet_s", "B1_yolo26n", "B2_rfdetr_nano"):
        for site in SUDAN:
            vals: dict[str, list[float]] = defaultdict(list)
            for r in rows_:
                if r["run"]["exp"] != exp or r["run"]["split"] != "pooled":
                    continue
                pt = ((((r.get("metrics_sudan") or {}).get("by_site") or {}).get(site) or {}).get("patients") or {})
                if not pt.get("all"):
                    continue
                e_all, e_acc = _err(pt.get("all")), _err(pt.get("accepted"))
                vals["referral"].append(pt.get("referral_rate", float("nan")))
                vals["err_all"].append(e_all)
                vals["err_acc"].append(e_acc)
                vals["reduction"].append((e_all - e_acc) / e_all if e_all and e_all == e_all and e_acc == e_acc
                                         else float("nan"))
                vals["aurc"].append(((pt.get("risk_coverage") or {}).get("aurc")) or float("nan"))
            if vals:
                rec = {"exp": exp, "site": site}
                for k, v in vals.items():
                    v = [x for x in v if _finite(x)]
                    rec[k] = (float(np.mean(v)), float(np.std(v, ddof=1)) if len(v) > 1 else None, len(v)) if v else None
                out.append(rec)
    return out


def trust_macros(tr: list[dict]) -> dict[str, str]:
    """trust/<model>/<hospital>/{referral,err_all,err_acc,reduction} (mean over seeds, %) and .../acc_all = 100 - err_all."""
    m = {}
    for t in tr:
        k = f"trust/{short_id(t['exp'])}/{t['site']}"
        for f in ("referral", "err_all", "err_acc", "reduction"):
            if t.get(f):
                m[f"{k}/{f}"] = fmt(t[f][0], "pct")
        if t.get("err_all"):
            m[f"{k}/acc_all"] = fmt(1.0 - t["err_all"][0], "pct")
    return m


def _hosp(site: str) -> str:
    """"SD-GS" -> "GS" (table cells; the macro keys keep the full site id)."""
    return site.removeprefix("SD-")


def table_trust(tr: list[dict]) -> str:
    rows, prev = [], None
    for t in tr:
        n = (t["referral"] or (0, 0, 0))[2]
        label = "" if t["exp"] == prev else MODELS[t["exp"]][0] + _seed_mark(n)
        prev = t["exp"]
        rows.append([label, _hosp(t["site"]), pm(t["referral"], "pct"), pm(t["err_all"], "pct"),
                     pm(t["err_acc"], "pct"), pm(t["reduction"], "pct"), pm(t["aurc"], "f3")])
    n = max(((t["referral"] or (0, 0, 0))[2] for t in tr), default=SEEDS_FULL)
    return _tabular("llrrrrr", ["Model", "Hospital", _stack("Referred", "(\\%)"), "All", "Accepted",
                                _stack("Reduction", "(\\%)"), "AURC"], _space_groups(rows, [t["exp"] for t in tr]),
                    "Models trained on BD+UG+GH, threshold fitted on validation data. Error: misclassified patients "
                    "among all patients and among those not referred; reduction: relative reduction of the error "
                    "(target $\\ge$ 25\\% at $\\le$ 20\\% referral). AURC: area under the risk--coverage curve (lower "
                    f"is better). Mean $\\pm$ sd over {_seeds_text(n)}.", colsep="5pt",
                    groups=[(3, ""), (2, "Error (\\%)"), (2, "")])


ABLATIONS = ("E1_heatnet_s", "ABL_no_stain_colour", "ABL_no_white_balance", "ABL_scale050", "ABL_scale100")
# the deployed configuration first; capacity and initialisation variants (HeatNet-XS, MobileNetV4) are rows of the
# models table


def ablation_design(root: Path) -> dict[str, dict]:
    """Per experiment: colour/stain augmentation on, white balance on, input scale, from configs/pipeline.yaml over the
    training defaults (so the ablation table states the settings that actually ran)."""
    import yaml

    from plasmolite.train.loop import DEFAULT_TRAIN

    cfg = yaml.safe_load((root / "configs" / "pipeline.yaml").read_text(encoding="utf-8"))
    out = {}
    for e in cfg.get("experiments") or []:
        if not isinstance(e, dict) or e.get("id") not in ABLATIONS:
            continue
        t = {**DEFAULT_TRAIN, **(e.get("train") or {})}
        aug = {**DEFAULT_TRAIN["aug"], **(t.get("aug") or {})}
        out[e["id"]] = {"colour": bool(aug.get("color") and aug.get("stain")), "wb": bool(t.get("wb", True)),
                        "scale": float(t["input_scale"])}
    return out


def table_ablations(agg: dict, design: dict[str, dict]) -> str:
    """Training ablations of HeatNet-S on the pooled split (1-3 seeds) as a grid of the components that change; the
    deployed configuration's seed-to-seed sd is the yardstick."""
    cfgs = [(exp, a, design.get(exp) or {}) for exp in ABLATIONS if (a := agg.get((exp, "pooled")))]
    keys = (("APm_par", "pct"), ("sd_GS_auroc", "auc"), ("sd_SOR_auroc", "auc"))
    best = {k: _best([_mean(a.get(k)) for _e, a, _d in cfgs], kind) for k, kind in keys}
    mark = {True: r"\plyes", False: r"\plno"}
    rows = []
    for i, (_exp, a, d) in enumerate(cfgs):
        lead = r"\midrule " if i == 1 else ""  # the deployed configuration above a rule, its variants below
        rows.append([lead + mark.get(d.get("colour"), NA), mark.get(d.get("wb"), NA),
                     f"{d['scale']:.2f}" if "scale" in d else NA]
                    + [pm(a.get(k), kind, best[k][i]) for k, kind in keys] + [str(a["n"])])
    return _tabular("cccrrrr", [_stack("Colour", "aug."), _stack("White", "balance"), _stack("Input", "scale"),
                                _stack("Parasite", "AP (\\%)"), _stack("AUROC", "GS"), _stack("AUROC", "SOR"), "Seeds"],
                    rows, "First row: the deployed configuration; \\plno: component removed (colour aug.: colour and "
                    "stain augmentation; white balance in training and testing). AP: site-mean parasite AP on the "
                    "pooled test split; AUROC: patient level at the Sudan hospitals; mean $\\pm$ sd over the seeds "
                    "shown. Bold: best in column. Exploratory: single-seed differences smaller than about twice the "
                    "deployed configuration's sd are not interpretable.", colsep="3pt")


TRAINED_ON = {"pooled": "BD+UG+GH", "loso_BD": "UG+GH", "loso_UG": "BD+GH", "loso_GH": "BD+UG"}


def _model_label(exp: str) -> str:
    """Display name; the MobileNetV4 variants also carry their initialisation."""
    name, init, _role = MODELS[exp]
    return f"{name} ({init})" if exp.startswith("A") else name


SPLIT_ORDER = ("pooled", "loso_GH", "loso_BD", "loso_UG")  # all sources, then without Ghana, Bangladesh, Uganda


def _sudan_configs(agg: dict, splits: tuple[str, ...] = SPLIT_ORDER) -> list[tuple[str, str, dict]]:
    """Every (model, training sources) configuration with results, in table order: models as in MODELS, each with all
    sources first and without Ghana second, so that each with/without comparison sits on adjacent rows. `splits`
    restricts the training compositions (the compact main-text variant keeps all sources and without Ghana)."""
    return [(exp, split, a) for exp in MODELS for split in splits if (a := agg.get((exp, split)))]


def _grouped_cells(cfgs: list[tuple[str, str, dict]]) -> list[tuple[str, str]]:
    """(model label, training label) per configuration: the model only on its first row, the training sources
    marked when the configuration has fewer seeds."""
    out, prev = [], None
    for exp, split, a in cfgs:
        out.append(("" if exp == prev else _row_label(exp), TRAINED_ON[split] + _seed_mark(a["n"])))
        prev = exp
    return out


def _sudan_n_text(sudan_n: dict | None) -> str:
    """'95 patients each (50 positive, 45 parasite-free)' from the recorded counts per hospital; empty if unknown."""
    if not sudan_n:
        return ""
    counts = {(pos + neg, pos, neg) for pos, neg in sudan_n.values()}
    if len(counts) == 1:
        n, pos, neg = counts.pop()
        return f"{n} patients each ({pos} positive, {neg} parasite-free)"
    return "; ".join(f"{_hosp(s)}: {pos + neg} patients ({pos} positive, {neg} parasite-free)"
                     for s, (pos, neg) in sorted(sudan_n.items()))


def _one_seed_note(cfgs: list[tuple[str, str, dict]]) -> str:
    return f" {ONE_SEED_NOTE}" if any(a["n"] == 1 for _e, _s, a in cfgs) else ""


def _space_groups(rows: list[list[str]], keys: list[str], space: str = "4pt") -> list[list[str]]:
    """Extra space above the first row of each new group (e.g. each model), so long tables read in blocks."""
    out, prev = [], None
    for r, k in zip(rows, keys, strict=True):
        out.append([rf"\addlinespace[{space}] " + r[0]] + r[1:] if prev is not None and k != prev else r)
        prev = k
    return out


TRAINING_NOTE = "BD, UG, GH: Bangladesh, Uganda and Ghana training sources."


def table_external(agg: dict, sudan_n: dict | None = None, splits: tuple[str, ...] = SPLIT_ORDER) -> str:
    """Sudan patient-level AUROC of every model and training composition (all sources and leave-one-site-out; with
    `splits`, only those compositions)."""
    cfgs = _sudan_configs(agg, splits)
    best = {s: _best([_mean(a.get(f"sd_{s}_auroc")) for _e, _s, a in cfgs], "auc") for s in ("GS", "SOR")}
    rows = [[lab, train, pm(a.get("sd_GS_auroc"), "auc", best["GS"][i]), pm(a.get("sd_SOR_auroc"), "auc", best["SOR"][i])]
            for i, ((_e, _s, a), (lab, train)) in enumerate(zip(cfgs, _grouped_cells(cfgs), strict=True))]
    who = _sudan_n_text(sudan_n)
    return _tabular("llrr", ["Model", "Trained on", "GS", "SOR"], _space_groups(rows, [c[0] for c in cfgs]),
                    f"Sudan hospitals{f', {who}' if who else ''}; reference: expert microscopy. Mean $\\pm$ sd of the "
                    f"per-seed AUROCs over {_seeds_text(SEEDS_FULL)}. Bold: best in column. {TRAINING_NOTE}"
                    + _post_hoc_note(cfgs) + _one_seed_note(cfgs),
                    groups=[(2, ""), (2, "Patient-level AUROC")])


def table_external_op(agg: dict, sudan_n: dict | None = None) -> str:
    """Sensitivity and specificity at the validation threshold, same configurations as table_external."""
    cfgs = _sudan_configs(agg)
    rows = [[lab, train] + [pm(a.get(f"sd_{s}_{m}"), "pct") for s in ("GS", "SOR") for m in ("sens", "spec")]
            for (_e, _s, a), (lab, train) in zip(cfgs, _grouped_cells(cfgs), strict=True)]
    who = _sudan_n_text(sudan_n)
    return _tabular("llrrrr", ["Model", "Trained on", "Sens.", "Spec.", "Sens.", "Spec."],
                    _space_groups(rows, [c[0] for c in cfgs]),
                    f"Sudan hospitals{f', {who}' if who else ''}. Sensitivity and specificity at the threshold fitted "
                    f"on validation data of the training sources; mean $\\pm$ sd over {_seeds_text(SEEDS_FULL)}. "
                    + TRAINING_NOTE + _post_hoc_note(cfgs) + _one_seed_note(cfgs), colsep="4.5pt",
                    groups=[(2, ""), (2, "GS (\\%)"), (2, "SOR (\\%)")])


def table_h7(raw: dict) -> str:
    rows = []
    for model, d in sorted(raw.items()):
        for set_name in ("confirmatory", "all"):
            s = (d.get("sets") or {}).get(set_name) or {}
            for site, r in (s.get("sites") or {}).items():
                name = {"E1": "HeatNet-S", "B1": "YOLO26n"}.get(model, tex_escape(model))
                rows.append([name, f"{set_name} ({','.join(map(str, s['seeds']))})", site,
                             fmt(r["auroc_pooled"], "auc"), fmt(r["auroc_nogh"], "auc"),
                             f"{fmt(r['diff'], 'signed_auc')} [{fmt(r['ci95'][0], 'signed_auc')}, "
                             f"{fmt(r['ci95'][1], 'signed_auc')}]", s.get("verdict", NA)])
    return _tabular("lllrrll", ["Model", "Seeds", "Hospital", "Pooled", "No Ghana", r"$\Delta$ [95\% CI]",
                                "Verdict"], rows,
                    "Pre-registered H7 (registered before seeds 1--2 ran): patient-level AUROC with seed-ensemble scores; "
                    "paired patient bootstrap (2,000 resamples). Confirmatory set = seeds 1--2.")


GHANA_MODELS = (("E1", "HeatNet-S", "scratch"), ("A1", "MNv4-S", "scratch"), ("A2", "MNv4-S", "ImageNet"),
                ("B1", "YOLO26n", "COCO"), ("B2", "RF-DETR-N", "COCO"))


def ghana_results(root: Path) -> dict[str, dict]:
    """'all seeds' result of the without-Ghana comparison per model (read from results/without_ghana/).

    The later seeds alone, when present, are kept under the key
    "confirmatory"."""
    out = {}
    base = root / "results" / "without_ghana"
    for d in sorted(p for p in base.iterdir() if p.is_dir()) if base.is_dir() else []:
        for f in sorted(d.glob("*.json")):
            rec = read_json(f) or {}
            sets = rec.get("sets") or {}
            s_all, conf = sets.get("all"), sets.get("confirmatory")
            if s_all and s_all.get("sites"):
                out[rec.get("model", f.stem)] = {**s_all, "confirmatory": conf} if conf and conf.get("sites") else s_all
    return out


def ghana_macros(res: dict[str, dict]) -> dict[str, str]:
    m = {}
    for model, s_all in res.items():
        for prefix, s in ((f"gh/{model}", s_all), (f"gh/{model}/conf", s_all.get("confirmatory"))):
            if not s:
                continue
            m[f"{prefix}/seeds"] = ",".join(map(str, s.get("seeds", [])))
            for site, r in s["sites"].items():
                k = f"{prefix}/{site}"
                m[k + "/diff"], m[k + "/lo"], m[k + "/hi"] = (fmt(r["diff"], "signed_auc"), fmt(r["ci95"][0], "signed_auc"),
                                                              fmt(r["ci95"][1], "signed_auc"))
                m[k + "/with"], m[k + "/without"] = fmt(r["auroc_pooled"], "auc"), fmt(r["auroc_nogh"], "auc")
    return m


def table_ghana(res: dict[str, dict]) -> str:
    rows, marked = [], False
    for model, name, init in GHANA_MODELS:
        s_all = res.get(model)
        if not s_all:
            continue
        seeds = list(s_all.get("seeds") or [])
        mark = "" if len(seeds) >= SEEDS_FULL else r"\plone" if len(seeds) == 1 else f" (seeds {','.join(map(str, seeds))})"
        marked |= len(seeds) == 1
        row = [name + mark, PRETRAINING.get(init, init)]
        for site in SUDAN:
            r = s_all["sites"].get(site)
            row.append(NA if not r else diff_ci(r["diff"], *r["ci95"]))
        rows.append(row)
    return _tabular("llrr", ["Model", "Pretraining", "GS", "SOR"], rows,
                    "Patient-level AUROC trained on BD+UG minus trained on BD+UG+GH, from patient scores averaged over "
                    "the seeds (these differences can differ by a few thousandths from differences of the per-seed "
                    "means); 95\\% CI from a paired patient bootstrap. Bold: CI excludes 0. The comparison was first "
                    "suggested by seed-0 results of HeatNet-S on these patients." + (f" {ONE_SEED_NOTE}" if marked else ""),
                    groups=[(2, ""), (2, "$\\Delta$AUROC without $-$ with Ghana [95\\% CI]")])


def bd_macros(bd: dict) -> dict[str, str]:
    """Bangladesh as an unseen site (tools/external_analysis.py bangladesh): bd/<short>/{AP,AP_sd,auroc,seeds} and
    bd/pair/<short a>-vs-<short b>/{diff,lo,hi,a,b,n,pos,neg}."""
    m = {}
    for exp, c in (bd.get("configs") or {}).items():
        k = f"bd/{short_id(exp)}"
        m[k + "/AP"], m[k + "/AP_sd"] = fmt(c.get("AP_mean"), "pct"), fmt(c.get("AP_sd"), "pct")
        m[k + "/auroc"], m[k + "/seeds"] = fmt(c.get("auroc"), "auc"), str(len(c.get("seeds") or []))
    for p in bd.get("pairs") or []:
        k = f"bd/pair/{short_id(p['a'])}-vs-{short_id(p['b'])}"
        m[k + "/diff"], m[k + "/lo"], m[k + "/hi"] = (fmt(p["diff"], "signed_auc"), fmt(p["ci95"][0], "signed_auc"),
                                                      fmt(p["ci95"][1], "signed_auc"))
        m[k + "/a"], m[k + "/b"] = fmt(p["auroc_a"], "auc"), fmt(p["auroc_b"], "auc")
        m[k + "/n"], m[k + "/pos"], m[k + "/neg"] = str(p["n_patients"]), str(p["n_pos"]), str(p["n_neg"])
    return m


def _pair_groups(pairs: list[tuple[tuple[str, str], tuple[str, str], object]]) -> list[tuple[str, list]]:
    """Group comparisons A - B by how A and B were trained, so that row labels need no training sources: the same
    model on two sets of sources, two models on the same sources, or two models on different sources. Items are
    ((model a, sources a), (model b, sources b), payload) with exp ids; returns [(group title, [(label, payload)])] in
    order of first appearance."""
    groups: dict[tuple, list] = {}
    titles: dict[tuple, str] = {}
    for (ma, ta), (mb, tb), payload in pairs:
        if ma == mb:
            key, title, label = ("same", ta, tb), f"The same model trained on {ta} $-$ on {tb}", _pair_name(ma)
        elif ta == tb:
            key, title, label = ("both", ta, tb), f"Both trained on {ta}", f"{_pair_name(ma)}{MINUS}{_pair_name(mb)}"
        else:
            key, title, label = (("cross", ta, tb), f"A trained on {ta}, B on {tb}",
                                 f"{_pair_name(ma)}{MINUS}{_pair_name(mb)}")
        titles[key] = title
        groups.setdefault(key, []).append((label, payload))
    return [(titles[k], v) for k, v in groups.items()]


BD_CFG = {  # Bangladesh-held-out configurations -> (model, training sources), in table order
    "E1_heatnet_s": ("E1_heatnet_s", "UG+GH"), "E1_heatnet_s_noGH": ("E1_heatnet_s", "UG"),
    "C1_cascade_s_noGH": ("C1_cascade_s", "UG"), "B1_yolo26n": ("B1_yolo26n", "UG+GH"),
    "B1_yolo26n_noGH": ("B1_yolo26n", "UG"), "B2_rfdetr_nano": ("B2_rfdetr_nano", "UG+GH")}


def table_bd_pairs(bd: dict) -> str:
    """The paired AUROC differences of the Bangladesh-held-out configurations on their own, grouped by training."""
    pairs = [(BD_CFG[p["a"]], BD_CFG[p["b"]], p) for p in bd.get("pairs") or [] if p["a"] in BD_CFG and p["b"] in BD_CFG]
    rows = []
    for title, items in _pair_groups(pairs):
        rows.append(_group_row(2, title, first=not rows))
        rows += [[label, diff_ci(p["diff"], *p["ci95"])] for label, p in items]
    n0 = (bd.get("pairs") or [{}])[0]
    return _tabular("lr", ["Comparison (A $-$ B)", "$\\Delta$AUROC [95\\% CI]"], rows,
                    f"Bangladesh held out of training: {n0.get('n_patients', NA)} patients ({n0.get('n_pos', NA)} "
                    f"positive, {n0.get('n_neg', NA)} parasite-free). Patient scores averaged over the seeds; 95\\% CI "
                    "from a bootstrap over patient groups (folders sharing a sample code stay together). Bold: CI "
                    "excludes 0. 2nd stage: the post-hoc second-stage classifier. UG, GH: Uganda and Ghana training "
                    "sources.")


def table_bd(bd: dict, part: str = "all") -> str:
    """Top: held-out AP and AUROC of each configuration; bottom: the paired AUROC differences, grouped by training.
    part="models" or "pairs" writes one block only (a compact main-text table and its appendix companion)."""
    if part == "pairs":
        return table_bd_pairs(bd)
    confs = bd.get("configs") or {}
    cfgs = [(exp, c) for exp in BD_CFG if (c := confs.get(exp))]
    head = ["Model", "Trained on", _stack("Parasite", "AP (\\%)"), "AUROC"]
    if not cfgs:
        return _tabular("llrr", head, [], "")
    best_ap = _best([c.get("AP_mean") for _e, c in cfgs], "pct")
    best_au = _best([c.get("auroc") for _e, c in cfgs], "auc")
    rows, prev = [], None
    for i, (exp, c) in enumerate(cfgs):
        model, train = BD_CFG[exp]
        n = len(c.get("seeds") or [])
        rows.append(["" if model == prev else _row_label(model), train + _seed_mark(n),
                     pm((c.get("AP_mean"), c.get("AP_sd"), n), "pct", best_ap[i]),
                     (rf"\plbest{{{fmt(c.get('auroc'), 'auc')}}}" if best_au[i] else fmt(c.get("auroc"), "auc"))])
        prev = model
    rows = _space_groups(rows, [BD_CFG[e][0] for e, _c in cfgs])
    pairs = [(BD_CFG[p["a"]], BD_CFG[p["b"]], p) for p in bd.get("pairs") or [] if p["a"] in BD_CFG and p["b"] in BD_CFG]
    if pairs and part == "all":
        rows.append([r"\midrule \multicolumn{2}{l}{Comparison (A $-$ B)}",
                     r"\multicolumn{2}{c}{$\Delta$AUROC [95\% CI]}"])
        for title, items in _pair_groups(pairs):
            rows.append(_group_row(4, title, first=False))
            rows += [[rf"\multicolumn{{2}}{{l}}{{{label}}}",
                      rf"\multicolumn{{2}}{{r}}{{{diff_ci(p['diff'], *p['ci95'])}}}"] for label, p in items]
    n0 = (bd.get("pairs") or [{}])[0]
    nseeds = max((len(c.get("seeds") or []) for _e, c in cfgs), default=SEEDS_FULL)
    return _tabular("llrr", head, rows,
                    f"Bangladesh held out of training: {n0.get('n_patients', NA)} patients ({n0.get('n_pos', NA)} "
                    f"positive, {n0.get('n_neg', NA)} parasite-free). AP: parasite AP on the held-out fields, mean "
                    f"$\\pm$ sd over {_seeds_text(nseeds)}. "
                    + ("AUROC and its paired differences: patient scores averaged over the seeds; 95\\% CI from a "
                       "bootstrap over patient groups (folders sharing a sample code stay together). Bold: best in "
                       "column (top), CI excludes 0 (bottom). 2nd stage: the second-stage classifier. "
                       if part == "all" else
                       "AUROC: patient scores averaged over the seeds. Bold: best in column. ")
                    + "UG, GH: Uganda and Ghana training sources."
                    + (f" {POST_HOC}" if any(BD_CFG[e][0] == "C1_cascade_s" for e, _c in cfgs) else "")
                    + (f" {ONE_SEED_NOTE}" if any(len(c.get("seeds") or []) == 1 for _e, c in cfgs) else ""))


UCL_LABEL = {"E1_heatnet_s": "HeatNet-S", "C1_cascade_s": "HeatNet-S + second stage",
             "A1_mnv4_scratch": "MNv4-S (scratch)", "A2_mnv4_imagenet": "MNv4-S (ImageNet)",
             "B1_yolo26n": "YOLO26n", "B2_rfdetr_nano": "RF-DETR-N"}
UCL_SPLIT = {"pooled": "BD+UG+GH", "loso_GH": "BD+UG"}


def _ucl_key(cfg: str) -> str:
    """"E1_heatnet_s/loso_GH" -> "E1/loso_GH" (macro key of a configuration)."""
    exp, split = cfg.split("/")
    return f"{short_id(exp)}/{split}"


def _ucl_outcome(repl: str) -> str:
    return repl if repl in ("replicated", "not replicated") else "no Sudan finding"


def _f1(v) -> str:
    return f"{v:.1f}" if _finite(v) else NA


def ucl_macros(ucl: dict) -> dict[str, str]:
    """UCL thick films as an external test of frozen runs (tools/ucl_analysis.py).

    ucl/{integrity,runs,n,pos,neg,n_replicated,n_not_replicated,n_no_sudan};
    ucl/<short>/<split>/{auroc,auroc_seed,auroc_seed_sd,sens,spec,refer,within25,gate,wbc,AP_par,AP_wbc} (mean over
    seeds; *_sd alongside); ucl/pair/<short>/<split>-vs-<short>/<split>/{diff,lo,hi,a,b,verdict,outcome} and
    .../{SD-GS,SD-SOR}/{diff,verdict} for the Sudan counterpart. The later check of input scale 0.5 adds
    ucl/ABLs050/pooled/... and ucl/pair/ABLs050/pooled-vs-E1/pooled/... without entering the counts or tables."""
    m: dict[str, str] = {}
    if not ucl:
        return m
    chk = ucl.get("integrity") or {}
    m["ucl/integrity"], m["ucl/runs"] = ("OK" if chk.get("ok") else "PROBLEMS"), str(chk.get("n_runs", NA))
    sc_cfg = (ucl.get("scale_check") or {}).get("config")
    for cfg, c in [*(ucl.get("configs") or {}).items(), *([("ABL_scale050/pooled", sc_cfg)] if sc_cfg else [])]:
        k = f"ucl/{_ucl_key(cfg)}"
        m[k + "/auroc"] = fmt(c.get("auroc_ensemble"), "auc")
        a = c.get("auroc") or {}
        m[k + "/auroc_seed"], m[k + "/auroc_seed_sd"] = fmt(a.get("mean"), "auc"), fmt(a.get("sd"), "auc")
        for name, key in (("sens", "sensitivity"), ("spec", "specificity"), ("refer", "referral"),
                          ("within25", "within_25pct"), ("gate", "gate_pass")):
            v = c.get(key) or {}
            m[f"{k}/{name}"], m[f"{k}/{name}_sd"] = fmt(v.get("mean"), "pct"), fmt(v.get("sd"), "pct")
        m[k + "/wbc"] = _f1((c.get("wbc_per_field") or {}).get("mean"))
        for name in ("AP_par", "AP_wbc"):  # already in points
            v = c.get(name) or {}
            m[f"{k}/{name}"], m[f"{k}/{name}_sd"] = _f1(v.get("mean")), _f1(v.get("sd"))
    outcomes = []
    for p in ucl.get("pairs") or []:
        u = p.get("ucl")
        if not u:
            continue
        outcomes.append(_ucl_pair_macros(m, p))
        m.setdefault("ucl/n", str(u["n_patients"]))
        m.setdefault("ucl/pos", str(u["n_pos"]))
        m.setdefault("ucl/neg", str(u["n_neg"]))
        if u.get("n_groups") is not None:  # base-id clusters (repeat samples together): the bootstrap unit
            m.setdefault("ucl/clusters", str(u["n_groups"]))
    m["ucl/n_replicated"] = str(outcomes.count("replicated"))
    m["ucl/n_not_replicated"] = str(outcomes.count("not replicated"))
    m["ucl/n_no_sudan"] = str(outcomes.count("no Sudan finding"))
    # input scale 0.5 vs 0.75 (a separate comparison): same macro families, kept out of the counts above
    sc = ucl.get("scale_check") or {}
    if (sc.get("pair") or {}).get("ucl"):
        _ucl_pair_macros(m, sc["pair"])
    return m


def _ucl_pair_macros(m: dict[str, str], p: dict) -> str:
    """ucl/pair/<a>-vs-<b>/{diff,lo,hi,a,b,verdict,outcome} and .../<hospital>/{diff,verdict}; returns the outcome."""
    u = p["ucl"]
    k = f"ucl/pair/{_ucl_key(p['a'])}-vs-{_ucl_key(p['b'])}"
    m[k + "/diff"], m[k + "/lo"], m[k + "/hi"] = (fmt(u["diff"], "signed_auc"), fmt(u["ci95"][0], "signed_auc"),
                                                  fmt(u["ci95"][1], "signed_auc"))
    m[k + "/a"], m[k + "/b"], m[k + "/verdict"] = fmt(u["auroc_a"], "auc"), fmt(u["auroc_b"], "auc"), u["verdict"]
    m[k + "/outcome"] = _ucl_outcome(p.get("replication", ""))
    for h, s in (p.get("sudan") or {}).items():
        m[f"{k}/{h}/diff"], m[f"{k}/{h}/verdict"] = fmt(s["diff"], "signed_auc"), s["verdict"]
    return m[k + "/outcome"]


UCL_GROUP = {"Q1": "Trained without Ghana (BD+UG) $-$ with Ghana (BD+UG+GH)",
             "Q2": r"HeatNet-S\,+\,2nd stage $-$ HeatNet-S (same sources)"}
OUTCOME_CELL = {"replicated": r"\plyes", "not replicated": r"\plno", "no Sudan finding": NA}


def _ucl_group(p: dict) -> str:
    """Title of a comparison's group. The comparisons against the pretrained detectors (Q3) are split by the sources
    HeatNet-S was trained on, so that their row labels fit one line."""
    if p.get("q") in UCL_GROUP:
        return UCL_GROUP[p["q"]]
    (_ea, sa), (_eb, sb) = p["a"].split("/"), p["b"].split("/")
    return (f"HeatNet-S models ({UCL_SPLIT.get(sa, tex_escape(sa))}) $-$ pretrained detectors "
            f"({UCL_SPLIT.get(sb, tex_escape(sb))})")


def _ucl_label(p: dict) -> str:
    """Row label inside its group: the model (Q1), the training sources (Q2) or 'A - B'."""
    (ea, sa), (eb, sb) = p["a"].split("/"), p["b"].split("/")
    if ea == eb and sa != sb:
        return _pair_name(ea)
    if sa == sb and p.get("q") == "Q2":
        return UCL_SPLIT.get(sa, tex_escape(sa))
    return f"{_pair_name(ea)}{MINUS}{_pair_name(eb)}"


def table_ucl(ucl: dict) -> str:
    """The 14 UCL comparisons with their Sudan counterparts, grouped by question."""
    rows, group = [], None
    for p in ucl.get("pairs") or []:
        u = p.get("ucl")
        if not u:
            continue
        if _ucl_group(p) != group:
            group = _ucl_group(p)
            rows.append(_group_row(5, group, first=not rows))
        sud = [diff_ci(p["sudan"][h]["diff"], None, None, sig=p["sudan"][h]["verdict"] != "no difference", ci=False)
               if h in (p.get("sudan") or {}) else NA for h in SUDAN]
        rows.append([_ucl_label(p), diff_ci(u["diff"], *u["ci95"]), *sud,
                     OUTCOME_CELL[_ucl_outcome(p.get("replication", ""))]])
    n = next((p["ucl"] for p in ucl.get("pairs") or [] if p.get("ucl")), {})
    return _tabular("lrrrc", ["Comparison (A $-$ B)", "$\\Delta$AUROC [95\\% CI]", "GS", "SOR", "Repl."], rows,
                    f"UCL thick films: {n.get('n_patients', NA)} samples ({n.get('n_pos', NA)} positive, "
                    f"{n.get('n_neg', NA)} negative), microscope camera; sample scores averaged over the seeds; 95\\% CI "
                    "from a bootstrap over sample clusters. Sudan: the same difference at each hospital. Bold: 95\\% CI "
                    "excludes 0. Repl.: \\plyes{} same sign at both hospitals and at UCL, each CI excluding 0; "
                    "\\plno{} not replicated; -- no Sudan finding (the hospitals disagree). The comparisons were fixed "
                    "before the dataset was analysed; no correction for multiple comparisons. 2nd stage: the post-hoc "
                    "second-stage classifier. BD, UG, GH: Bangladesh, Uganda and Ghana.",
                    groups=[(1, ""), (1, "UCL"), (2, "Sudan"), (1, "")], colsep="3pt")


def _ucl_pm(c: dict, key: str, kind: str = "pct", best: bool = False) -> str:
    """Mean \\plsd{sd} over seeds of one configuration's entry; kind "" = already in points (AP)."""
    v = c.get(key) or {}
    if not v.get("n"):
        return NA
    mean, sd = (fmt(v["mean"], kind), fmt(v["sd"], kind)) if kind else (_f1(v["mean"]), _f1(v["sd"]))
    if mean == NA:
        return NA
    mean = rf"\plbest{{{mean}}}" if best else mean
    return mean + (rf"\plsd{{{sd}}}" if sd != NA and v.get("n", 0) > 1 else "")


def _ucl_configs(ucl: dict) -> list[tuple[str, dict]]:
    """UCL configurations in the order of the other tables: model as in UCL_LABEL, all sources before no Ghana."""
    models, splits = list(UCL_LABEL), list(UCL_SPLIT)

    def key(item: tuple[str, dict]) -> tuple:
        exp, split = item[0].split("/")
        return (models.index(exp) if exp in models else len(models), splits.index(split) if split in splits else 9,
                item[0])
    return sorted((ucl.get("configs") or {}).items(), key=key)


def _ucl_rows(ucl: dict) -> tuple[list[tuple[str, str, dict]], list[tuple[str, str]]]:
    """UCL configurations in table order, with (model label, training label) cells: the model on its first row only."""
    cfgs = [(cfg.split("/")[0], cfg.split("/")[1], c) for cfg, c in _ucl_configs(ucl)]
    labels, prev = [], None
    for exp, split, c in cfgs:
        n = len(c.get("seeds") or []) or SEEDS_FULL
        labels.append(("" if exp == prev else (_row_label(exp) if exp in MODELS else tex_escape(exp)),
                       UCL_SPLIT.get(split, tex_escape(split)) + _seed_mark(n)))
        prev = exp
    return cfgs, labels


def table_ucl_models(ucl: dict) -> str:
    """Sample-level results per configuration at UCL; the remaining columns are in table_ucl_extra."""
    cfgs, labels = _ucl_rows(ucl)
    best = _best([c.get("auroc_ensemble") for _e, _s, c in cfgs], "auc")
    rows = [[lab, train, rf"\plbest{{{fmt(c.get('auroc_ensemble'), 'auc')}}}" if best[i]
             else fmt(c.get("auroc_ensemble"), "auc"),
             _ucl_pm(c, "sensitivity"), _ucl_pm(c, "specificity"), _ucl_pm(c, "referral")]
            for i, ((_e, _s, c), (lab, train)) in enumerate(zip(cfgs, labels, strict=True))]
    return _tabular("llrrrr", ["Model", "Trained on", "AUROC", _stack("Sens.", "(\\%)"), _stack("Spec.", "(\\%)"),
                               _stack("Referred", "(\\%)")], _space_groups(rows, [e for e, _s, _c in cfgs]),
                    "UCL thick films, sample level; the trained models applied without refitting. AUROC: sample scores "
                    "averaged over the seeds (bold: best). Sensitivity, specificity and referral at each model's "
                    f"threshold fitted on validation data, mean $\\pm$ sd over {_seeds_text(SEEDS_FULL)}. {TRAINING_NOTE}"
                    + (f" {POST_HOC}" if any(e == "C1_cascade_s" for e, _s, _c in cfgs) else ""), colsep="4pt")


def table_ucl_extra(ucl: dict) -> str:
    """Further UCL columns: per-seed AUROC, density agreement, WBCs per field and, once computed, object-level AP (the
    AP columns are left out while no configuration has a value)."""
    cfgs, labels = _ucl_rows(ucl)
    has_ap = any((c.get(k) or {}).get("n") and _finite((c.get(k) or {}).get("mean"))
                 for _e, _s, c in cfgs for k in ("AP_par", "AP_wbc"))
    rows = [[lab, train, _ucl_pm(c, "auroc", "auc"), _ucl_pm(c, "within_25pct"),
             _f1((c.get("wbc_per_field") or {}).get("mean"))]
            + ([_ucl_pm(c, "AP_par", ""), _ucl_pm(c, "AP_wbc", "")] if has_ap else [])
            for (_e, _s, c), (lab, train) in zip(cfgs, labels, strict=True)]
    head = ["Model", "Trained on", _stack("AUROC", "per seed"), _stack("Density", "$\\pm$25\\% (\\%)"),
            _stack("WBCs", "per field")] + ([_stack("Parasite", "AP (\\%)"), _stack("WBC", "AP (\\%)")] if has_ap else [])
    return _tabular("ll" + "r" * (len(head) - 2), head, _space_groups(rows, [e for e, _s, _c in cfgs]),
                    f"UCL thick films; the trained models applied without refitting; mean $\\pm$ sd over "
                    f"{_seeds_text(SEEDS_FULL)}. AUROC per seed: each seed's own AUROC. Density $\\pm$25\\%: share of "
                    "the positive samples whose estimated density is within 25\\% of the reference. WBCs per field: "
                    "median detected WBCs per field. "
                    + ("AP: on the 239 annotated fields with IGNORE and crowd regions removed. " if has_ap else
                       "Object-level AP on the annotated fields: not yet computed. ")
                    + TRAINING_NOTE + (f" {POST_HOC}" if any(e == "C1_cascade_s" for e, _s, _c in cfgs) else ""))


def table_deploy(agg: dict, benches: list[dict]) -> str:
    """Two panels with their own headers: the exported variants on the host, then the deployed model on the phone."""
    a = agg.get(("E1_heatnet_s", "pooled")) or {}
    rows = [[lab, cell(a.get(f"{v}_MB"), "f2", False), cell(a.get(f"{v}_F1_min"), "f3", False),
             cell(a.get(f"parityAP_{ap}"), "pct", False)]
            for lab, v, ap in (("fp32", "fp32", "torch"), ("fp16 (deployed)", "fp16", "fp16"),
                               ("int8, mixed precision", "int8", "int8"))]
    phone, pinned, phones = [], [], []
    for b in benches:
        f, pin = b["device"], (b.get("protocol") or {}).get("affinity")
        name = tex_escape(device_name(f, maker=False))
        if not pin:
            phones.append(f"{tex_escape(device_name(f))} ({tex_escape(device_soc(f))}, "  # fmt() output is TeX already
                          f"{fmt(f.get('ram_total_mb'), 'int')} MB RAM, Android {tex_escape(str(f.get('android') or NA))})")
        if pin:  # taskset proxy for a slower CPU (tools/phone_bench.py AFFINITY=), never a slower phone
            mhz = [x for x in pin.get("max_mhz") or [] if x]
            pinned.append(f"CPUs {pin['cpus'][0]}--{pin['cpus'][-1]}" + (f", $\\le$\\,{max(mhz) / 1000:.2f}\\,GHz" if mhz
                                                                        else ""))
            name += ", slow cores"
        for c in b["configs"]:
            t = c["timing"]
            if t.get("error") or c["variant"] != "fp16":
                continue
            ep = "" if c["ep"] == "cpu" else f", {c['ep'].upper()}"
            threads = f"{c['threads']} thread" + ("s" if c["threads"] != 1 else "")
            phone.append([f"{name}{ep}, {threads}", fmt(t["p50_ms"], "ms"), fmt(t["p95_ms"], "ms"),
                          fmt(t["peak_rss_kb"] / 1024, "ms")])
    if phone:  # second panel: its own column names between two rules
        phone_head = [r"\midrule \textit{Phone (fp16 model)}"] + _head_cells(
            [_stack("p50", "(ms)"), _stack("p95", "(ms)"), _stack("Peak memory", "(MB)")], ["r", "r", "r"])
        rows += [phone_head] + [[r"\midrule " + phone[0][0]] + phone[0][1:]] + phone[1:]
    slow = (f" Slow cores: pinned to {'; '.join(sorted(set(pinned)))}, a proxy for a slower phone, not a measurement "
            "on one." if pinned else "")
    if phones:
        slow = f" Phones: {'; '.join(phones)}." + slow
    return _tabular("lrrr", [r"\textit{Export variant}", _stack("Size", "(MB)"), _stack("F1 vs", "PyTorch"),
                             _stack("Parasite", "AP (\\%)")], rows,
                    "Top: F1 vs PyTorch, the agreement of the exported model's detections with the PyTorch model's on "
                    "validation fields of the training sources (minimum over fields), and parasite AP on the same "
                    "fields; int8 keeps the input stem and output heads in floating point. Bottom: ONNX Runtime "
                    "Android (CPU), model inference only; latency per field and peak resident memory." + slow)


PHONE_TIERS = {"spark20": "low-tier", "pixel9": "high-end"}  # row order of the plain table: lowest tier first
DEPLOY_TARGET = {"p95_ms": 1000, "peak_mb": 500}  # targets set before testing, not results


def table_deploy_plain(agg: dict, benches: list[dict]) -> str:
    """The deployment table in plain words, for readers who do not know the export formats: (a) the converted files
    against the model as trained, (b) the deployed file on each measured phone, with the target. Pinned-core proxy runs
    are left out; the text reports them."""
    a = agg.get(("E1_heatnet_s", "pooled")) or {}
    files = [["Original, as trained", NA, r"\multicolumn{2}{c}{(reference)}", cell(a.get("parityAP_torch"), "pct", False)],
             [r"\midrule \multicolumn{5}{l}{\textit{Converted to run on a phone:}}"]]
    for label, v, ap in (("32-bit (fp32)", "fp32", None), ("16-bit (fp16), deployed", "fp16", "fp16"),
                         ("Mostly 8-bit (int8)", "int8", "int8")):
        files.append([r"\quad " + label, cell(a.get(f"{v}_MB"), "f2", False), cell(a.get(f"{v}_F1_mean"), "f3", False),
                      cell(a.get(f"{v}_F1_min"), "f3", False),
                      cell(a.get(f"parityAP_{ap}"), "pct", False) if ap else NA])
    top = _tabular("lrrrr", ["Model", _stack("File size", "(MB)"), "Average", _stack("Worst", "field"),
                             _stack("Parasite", "AP (\\%)")], files,
                   groups=[(2, ""), (2, "Match with original"), (1, "")])

    measured = {b["device_label"]: b for b in benches if not (b.get("protocol") or {}).get("affinity")}
    phone, runs = [], set()
    for label, tier in PHONE_TIERS.items():
        b = measured.get(label)
        if not b:
            continue
        runs.add(fmt((b.get("protocol") or {}).get("runs"), "int"))
        dev = b["device"]
        title = f"{tex_escape(device_name(dev))} ({tier}, {installed_ram_gb(dev.get('ram_total_mb'))} GB RAM)"
        phone.append([("" if not phone else r"\midrule ") + rf"\multicolumn{{4}}{{l}}{{\textit{{{title}}}}}"])
        for c in b["configs"]:
            t = c["timing"]
            if t.get("error") or c["variant"] != "fp16" or c["ep"] != "cpu":
                continue
            threads = f"{c['threads']} CPU thread" + ("s" if c["threads"] != 1 else "")
            phone.append([r"\quad " + threads, fmt(t["p50_ms"], "ms"), fmt(t["p95_ms"], "ms"),
                          fmt(t["peak_rss_kb"] / 1024, "ms")])
    if phone:
        phone.append([r"\midrule Target (low-tier phone)", NA, rf"$\le$\,{DEPLOY_TARGET['p95_ms']}",
                      rf"$\le$\,{DEPLOY_TARGET['peak_mb']}"])
    bottom = _tabular("lrrr", ["", "Median", _stack("95th", "percentile"), _stack("Peak memory", "(MB)")], phone,
                      groups=[(1, ""), (2, "Time per field (ms)"), (1, "")])

    n = cell(a.get("parity_n"), "int", False)
    timed = f"over {', '.join(sorted(runs))} runs" if runs else "over repeated runs"
    note = ("(a) Original: the model as trained, run on a computer with PyTorch, the training software. Match with "
            "original: whether a file detects the same parasites and white blood cells as the original (F1 score; "
            f"1.000 = identical), on {n} validation fields. Parasite AP is measured on these fields only and is "
            "therefore not comparable with other tables."
            "\\par\\noindent (b) Model computation only, for a field of $\\R{cfg/input_hw}\\times\\R{cfg/input_hw}$ "
            f"pixels, {timed}. 95th percentile: 95\\% of the runs took this long or less. "
            "--: not applicable or not computed.")
    head = r"% Generated by `make tables` -- do not edit."
    return "\n".join([head, r"\textbf{(a) The model and its phone files}\par\smallskip", top.rstrip().rstrip("%"),
                      r"\par\medskip", r"\textbf{(b) The deployed 16-bit file on two phones}\par\smallskip",
                      bottom.rstrip()]) + "\n" + NOTE_MARK + note + "\n"


COMMISSION_ROWS = (  # (exp id, split): the models discussed in the text; every other run keeps its JSON
    ("E1_heatnet_s", "pooled"), ("E1_heatnet_s", "loso_GH"), ("B1_yolo26n", "pooled"), ("B2_rfdetr_nano", "pooled"),
)


CELLS = ("frozen", "m1", "m2", "m4")


def commission_cells(rows_: list[dict], exp: str, split: str) -> tuple[dict, int]:
    """{site: {cell: {"sensitivity", "specificity"}}} averaged over the seeds that have commissioning_sudan.json."""
    acc: dict = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    n = 0
    for r in rows_:
        cs = r.get("commissioning_sudan") if (r["run"]["exp"], r["run"]["split"]) == (exp, split) else None
        if not cs:
            continue
        n += 1
        for site, v in cs["sites"].items():
            cells = {"frozen": v["frozen"], **{f"m{mm}": (v["m"].get(mm) or {}).get("mean") or {} for mm in ("1", "2", "4")}}
            for name, c in cells.items():
                for f in ("sensitivity", "specificity"):
                    if _finite(c.get(f)):
                        acc[site][name][f].append(float(c[f]))
    return {site: {name: {f: float(np.mean(v)) for f, v in fs.items()} for name, fs in cells.items()}
            for site, cells in acc.items()}, n


def table_commission(rows_: list[dict]) -> str:
    """Operating points with the development threshold and with the threshold re-estimated from m local parasite-free
    patients: one italic row per model, one row per hospital, sensitivity and specificity in their own columns."""
    rows, marked = [], False
    for exp, split in COMMISSION_ROWS:
        cells, n = commission_cells(rows_, exp, split)
        sites = sorted(cells.items())
        if not sites:
            continue
        marked |= n == 1
        rows.append(_group_row(9, f"{MODELS[exp][0]} ({TRAINED_ON[split]}){_seed_mark(n)}", first=not rows))
        for site, c in sites:
            rows.append([_hosp(site)] + [fmt(c.get(k, {}).get(f), "pct") for k in CELLS
                                         for f in ("sensitivity", "specificity")])
    return _tabular("lrrrrrrrr", ["Hospital"] + ["Sens.", "Spec."] * len(CELLS), rows,
                    "Sensitivity and specificity (\\%) at the threshold fitted on validation data of the training "
                    "sources (development) and with the threshold re-estimated from $m$ local parasite-free patients "
                    "(mean over random draws, scored on the remaining patients of the hospital), mean over the seeds. "
                    + TRAINING_NOTE + (f" {ONE_SEED_NOTE}" if marked else ""), colsep="4.5pt",
                    groups=[(1, ""), (2, "Development"), (2, "$m = 1$"), (2, "$m = 2$"), (2, "$m = 4$")])


def commission_macros(rows_: list[dict], target: float = 0.95) -> dict[str, str]:
    """Local re-estimation of the threshold (commissioning): specificity/sensitivity at the frozen threshold and after
    commissioning with 60 local parasite-free fields (held-out BD: patients; held-out UG: fields) or 4 local negative
    patients (Sudan, about 60 fields), the share of the gap to the specificity target that this closes, and the number
    of sites meeting the 50% criterion. Also the cells of the commissioning table as macros. HeatNet-S; held-out BD and
    UG exist for seed 0 only, the Sudan values are means over the available seeds."""
    m: dict[str, str] = {}
    by_key = {(r["run"]["exp"], r["run"]["split"]): r for r in rows_ if r["run"]["seed"] == 0}
    sites = met = 0

    def put(site: str, spec0: float, sens0: float, spec1: float, sens1: float) -> None:
        nonlocal sites, met
        k = f"comm/rq4/{site}"
        m[k + "/spec0"], m[k + "/sens0"] = fmt(spec0, "pct"), fmt(sens0, "pct")
        m[k + "/spec60"], m[k + "/sens60"] = fmt(spec1, "pct"), fmt(sens1, "pct")
        closed = (spec1 - spec0) / (target - spec0) if spec0 < target else None  # no gap when already at the target
        m[k + "/closed"] = NA if closed is None else fmt(min(max(closed, 0.0), 1.0), "pct")
        sites += 1
        met += bool(closed is not None and closed >= 0.5)

    for split, site, lvl in (("loso_BD", "BD", "patient"), ("loso_UG", "UG", "field")):
        r = by_key.get(("E1_heatnet_s", split))
        c = read_json(Path(r["dir"]) / "commissioning.json") if r and r.get("dir") else None
        pts = {k: [p for p in (c or {}).get("curve", []) if p["k"] == k and p.get(f"{lvl}_spec") is not None] for k in (0, 60)}
        if pts[0] and pts[60]:
            put(site, *(float(np.mean([p[f"{lvl}_{f}"] for p in pts[k]])) for k in (0, 60) for f in ("spec", "sens")))
    cells, n_sd = commission_cells(rows_, "E1_heatnet_s", "pooled")
    for site, c in sorted(cells.items()):
        f, mu = c.get("frozen") or {}, c.get("m4") or {}
        if f and mu:
            put(site, f["specificity"], f["sensitivity"], mu["specificity"], mu["sensitivity"])
    if sites:
        m["comm/rq4/sites"], m["comm/rq4/met"], m["comm/rq4/sudan_seeds"] = str(sites), str(met), str(n_sd)
    for exp, split in COMMISSION_ROWS:
        cells, n = commission_cells(rows_, exp, split)
        for site, c in cells.items():
            k = f"comm/{short_id(exp)}/{split}/{site}"
            m[f"comm/{short_id(exp)}/{split}/seeds"] = str(n)
            for name in CELLS:
                cc = c.get(name) or {}
                m[f"{k}/{name}/sens"] = fmt(cc.get("sensitivity"), "pct")
                m[f"{k}/{name}/spec"] = fmt(cc.get("specificity"), "pct")
    return m


def _units(r: dict) -> list[dict]:
    return read_json(Path(r["dir"]) / "units_sudan.json") or []


def auroc_ci(units: list[dict], site: str, n_boot: int = 2000, seed: int = 0) -> tuple[float, float, float]:
    """Patient-level AUROC of the estimated density at one hospital, 95% CI from a patient bootstrap."""
    from plasmolite.eval.metrics import auroc

    us = [u for u in units if u.get("site") == site and u.get("slide_label") is not None]
    s = np.array([u["est_density"] for u in us], float)
    y = np.array([u["slide_label"] == 1 for u in us])
    if not len(us):
        return float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng([seed, 4242])
    bs = [v for v in (auroc(s[i], y[i]) for i in (rng.integers(0, len(us), len(us)) for _ in range(n_boot))) if v == v]
    lo, hi = (float(q) for q in np.quantile(bs, [0.025, 0.975])) if bs else (float("nan"), float("nan"))
    return float(auroc(s, y)), lo, hi


def primary(rows_: list[dict], exp: str = "E1_heatnet_s", split: str = "pooled") -> list[dict]:
    """Primary endpoint: per seed and hospital, AUROC and sens/spec at the frozen threshold, 95% CIs
    from a patient bootstrap (sens/spec: the pipeline's cluster bootstrap over patients, 2,000 resamples)."""
    out = []
    for r in sorted((r for r in rows_ if r["run"]["exp"] == exp and r["run"]["split"] == split),
                    key=lambda r: int(r["run"]["seed"])):
        units = _units(r)
        for site in SUDAN:
            pt = ((((r.get("metrics_sudan") or {}).get("by_site") or {}).get(site) or {}).get("patients") or {})
            al = pt.get("all") or {}
            a, lo, hi = auroc_ci(units, site)
            out.append({"seed": int(r["run"]["seed"]), "site": site, "auroc": a, "auroc_ci": [lo, hi],
                        "sens": al.get("sensitivity"), "sens_ci": [(al.get("sens_boot") or {}).get(k) for k in ("lo", "hi")],
                        "spec": al.get("specificity"), "spec_ci": [(al.get("spec_boot") or {}).get(k) for k in ("lo", "hi")],
                        "referral": pt.get("referral_rate"), "tau": pt.get("tau_density"),
                        "n_pos": pt.get("n_pos"), "n_neg": pt.get("n_neg")})
    return out


def primary_macros(prim: list[dict]) -> dict[str, str]:
    m = {}
    for p in prim:
        k = f"primary/s{p['seed']}/{p['site']}"
        m[k + "/auroc"], m[k + "/auroc_lo"], m[k + "/auroc_hi"] = (fmt(v, "auc") for v in (p["auroc"], *p["auroc_ci"]))
        for q in ("sens", "spec"):
            m[f"{k}/{q}"] = fmt(p[q], "pct")
            m[f"{k}/{q}_lo"], m[f"{k}/{q}_hi"] = (fmt(v, "pct") for v in p[f"{q}_ci"])
        m[k + "/referral"] = fmt(p["referral"], "pct")
    return m


def _ci(v, lo, hi, kind: str) -> str:
    """'64.0 [50.0, 76.5]' through \\plci."""
    return f"{fmt(v, kind)}\\plci{{{fmt(lo, kind)}}}{{{fmt(hi, kind)}}}" if fmt(v, kind) != NA else NA


HOSPITAL = {"SD-GS": "Gezira Slanj (GS)", "SD-SOR": "Alsororab (SOR)"}  # site ids of the NLM Sudan set


def table_primary(prim: list[dict]) -> str:
    rows, site = [], None
    for p in sorted(prim, key=lambda p: (SUDAN.index(p["site"]) if p["site"] in SUDAN else 9, p["seed"])):
        if p["site"] != site:
            site = p["site"]
            rows.append(_group_row(5, HOSPITAL.get(site, tex_escape(site)), first=not rows))
        rows.append([str(p["seed"]), _ci(p["auroc"], *p["auroc_ci"], "auc"), _ci(p["sens"], *p["sens_ci"], "pct"),
                     _ci(p["spec"], *p["spec_ci"], "pct"), fmt(p["referral"], "pct")])
    counts = sorted({f"{p['n_pos']} positive and {p['n_neg']} parasite-free" for p in prim})
    return _tabular("lrrrr", ["Seed", _stack("AUROC", "[95\\% CI]"), _stack("Sens. (\\%)", "[95\\% CI]"),
                              _stack("Spec. (\\%)", "[95\\% CI]"), _stack("Referred", "(\\%)")], rows,
                    f"HeatNet-S trained on all sources; {'; '.join(counts) or NA} patients per hospital. 95\\% CIs "
                    "from a patient bootstrap. Target: sensitivity and specificity $\\ge$ 85\\% at $\\le$ 20\\% "
                    "referral.")


def mechanism(rows_: list[dict]) -> list[dict]:
    """False-positive load at parasite-free Sudan patients and over-counting at positive
    patients, by model and training-site composition, mean over the available seeds."""
    groups: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for r in rows_:
        if r["run"]["exp"] in ("E1_heatnet_s", "B1_yolo26n") and r["run"]["split"] in ("pooled", "loso_GH"):
            groups[(r["run"]["exp"], r["run"]["split"])].append(r)
    out = []
    for (exp, split), rs in sorted(groups.items()):
        rec = {"exp": exp, "split": split, "seeds": sorted(int(r["run"]["seed"]) for r in rs)}
        for site in SUDAN:
            neg_med, ratio = [], []
            for r in rs:
                us = [u for u in _units(r) if u.get("site") == site]
                neg = [u["est_density"] for u in us if u.get("slide_label") == 0]
                pos = [u["est_density"] / u["ref_density"] for u in us
                       if u.get("slide_label") == 1 and (u.get("ref_density") or 0) > 0]
                if neg:
                    neg_med.append(float(np.median(neg)))
                if pos:
                    ratio.append(float(np.median(pos)))
            rec[f"{site}/neg_median"] = float(np.mean(neg_med)) if neg_med else float("nan")
            rec[f"{site}/pos_ratio"] = float(np.mean(ratio)) if ratio else float("nan")
        out.append(rec)
    return out


def table_mechanism(mech: list[dict]) -> str:
    order = list(MODELS)
    ms = sorted(mech, key=lambda m: (order.index(m["exp"]) if m["exp"] in order else 99,
                                     SPLIT_ORDER.index(m["split"]) if m["split"] in SPLIT_ORDER else 9))
    rows, prev = [], None
    for m in ms:
        rows.append(["" if m["exp"] == prev else MODELS[m["exp"]][0], TRAINED_ON[m["split"]] + _seed_mark(len(m["seeds"]))]
                    + [x for s in SUDAN for x in (fmt(m[f"{s}/neg_median"], "int"), fmt(m[f"{s}/pos_ratio"], "f2"))])
        prev = m["exp"]
    n = max((len(m["seeds"]) for m in ms), default=SEEDS_FULL)
    head = ["Model", "Trained on"] + [_stack("Negatives", "(/\\textmu L)"), _stack("Positives", "(ratio)")] * 2
    return _tabular("llrrrr", head, _space_groups(rows, [m["exp"] for m in ms]),
                    "Exploratory, after the main results. Negatives: median estimated parasite density at the "
                    "expert-negative patients (false-positive load). Positives: median ratio of estimated to reference "
                    f"density at the expert-positive patients. Mean over {_seeds_text(n)}. {TRAINING_NOTE}",
                    groups=[(2, ""), (2, "GS"), (2, "SOR")])


# ---------------------------------------------------------------- entry point

BANDS = (("<200", "lt200"), ("200-2000", "200to2000"), ("2000-20000", "2000to20000"), (">20000", "gt20000"))


def band_macros(rows_: list[dict]) -> dict[str, str]:
    """Sudan sensitivity at the frozen threshold by reference-density band (per uL): both hospitals pooled, mean over seeds."""
    acc: dict[tuple, list] = defaultdict(list)
    for r in rows_:
        tot = {tag: [0, 0] for _, tag in BANDS}
        for sm in ((r.get("metrics_sudan") or {}).get("by_site") or {}).values():
            by_band = (sm.get("patients") or {}).get("sensitivity_by_density_band") or {}
            for band, tag in BANDS:
                if band in by_band:
                    tot[tag][0] += by_band[band]["detected"]
                    tot[tag][1] += by_band[band]["n"]
        short = short_id(r["run"]["exp"])
        for tag, (det, n) in tot.items():
            if n:
                acc[(short, r["run"]["split"], tag)].append((det / n, n))
    m = {}
    for (short, split, tag), v in acc.items():
        m[f"bands/{short}/{split}/{tag}/sens"] = fmt(float(np.mean([x[0] for x in v])), "pct")
        m[f"bands/{short}/{split}/{tag}/n"] = str(v[0][1])
    return m


def cascade_macros(rows_: list[dict], agg: dict, exp: str = "C1_cascade_s", parent: str = "E1_heatnet_s") -> dict[str, str]:
    """Second stage: its size, its selection on held-out training groups (dev) and the number of candidates
    it scores per field (test predictions of the first seed). Means over seeds."""
    runs = sorted((r for r in rows_ if r["run"]["exp"] == exp and r["run"]["split"] == "pooled" and r.get("dir")),
                  key=lambda r: r["run"]["seed"])
    infos = [(r, i) for r, i in ((r, read_json(Path(r["dir"]) / "verifier_train.json")) for r in runs) if i]
    if not infos:
        return {}
    i0 = infos[0][1]
    mean = lambda f: float(np.mean([f(i) for _, i in infos]))  # noqa: E731
    m = {"casc/verifier_params_k": fmt(i0["verifier_params"] / 1e3, "ms"), "casc/floor": f"{i0['floor']:.2f}",
         "casc/crop": str(i0["crop"]), "casc/seeds": str(len(infos)),
         "casc/degenerate": str(sum(bool(i.get("degenerate")) for _, i in infos)),
         "casc/fit_kept": fmt(mean(lambda i: i["fit"]["kept"]), "int"),
         "casc/fit_tp_share": fmt(mean(lambda i: i["fit"]["true_positives"] / max(i["fit"]["kept"], 1)), "pct"),
         "casc/dev_groups": fmt(mean(lambda i: i["dev"]["groups"]), "int"),
         "casc/dev_candidates": fmt(mean(lambda i: i["dev"]["candidates"]), "int")}
    for key in ("stage1", "verifier", "fused"):
        vals = [i["dev_AP"][key] for _, i in infos if i.get("dev_AP")]
        if vals:
            m[f"casc/dev_AP/{key}"] = fmt(float(np.mean(vals)), "pct")
    macs = i0.get("verifier_macs_per_crop")
    if macs:
        m["casc/verifier_mmacs"] = fmt(macs / 1e6, "f2")
    pk = Path(infos[0][0]["dir"]) / "pred_test.npz"
    if pk.exists():
        with np.load(pk, allow_pickle=False) as z:
            det, ptr = z["det"], z["ptr"]
        n = np.array([int((det[ptr[i]:ptr[i + 1], 0] == 0).sum()) for i in range(len(ptr) - 1)])
        if len(n):
            med, p95 = float(np.median(n)), float(np.percentile(n, 95))
            m["casc/cands_median"], m["casc/cands_p95"] = fmt(med, "int"), fmt(p95, "int")
            base = (agg.get((parent, "pooled")) or {}).get("macs_G")
            if macs and base:
                m["casc/extra_pct_median"] = fmt(macs * med / 1e9 / base[0], "pct")
                m["casc/extra_pct_p95"] = fmt(macs * p95 / 1e9 / base[0], "pct")
    return m


def robust_macros(rows_: list[dict], exp: str = "E1_heatnet_s", split: str = "pooled") -> dict[str, str]:
    """Seeded corruption suite (robustness.json) of every seed of one configuration: parasite AP and quality-gate pass
    rate per condition, mean (and mean +- sd) over seeds."""
    robs = [rob for r in rows_ if (r["run"]["exp"], r["run"]["split"]) == (exp, split) and r.get("dir")
            if (rob := read_json(Path(r["dir"]) / "robustness.json"))]
    vals: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    for rob in robs:
        for name, v in rob.items():
            if isinstance(v, dict) and "objects" in v:
                vals[name]["AP"].append(float(v["objects"]["par"]["AP"]))
                if _finite(v.get("gate_pass_rate")):
                    vals[name]["gate"].append(float(v["gate_pass_rate"]))
    m = {"rob/nseeds": str(len(robs))} if robs else {}
    for name, d in vals.items():
        k = "rob/" + name.replace(":", "/")
        for f, xs in d.items():
            stat = (float(np.mean(xs)), float(np.std(xs, ddof=1)) if len(xs) > 1 else None, len(xs))
            m[f"{k}/{f}"], m[f"{k}/{f}/pm"] = fmt(stat[0], "pct"), cell(stat, "pct")
    return m


# ---------------------------------------------------------------- Sudan subgroups and paired AUROC
SUB_ROWS = (("E1_heatnet_s/pooled", "HeatNet-S"), ("E1_heatnet_s/loso_GH", "HeatNet-S"),
            ("B1_yolo26n/pooled", "YOLO26n"), ("B1_yolo26n/loso_GH", "YOLO26n"), ("B2_rfdetr_nano/pooled", "RF-DETR-N"),
            ("A1_mnv4_scratch/pooled", "MNv4-S (scratch)"), ("A1_mnv4_scratch/loso_GH", "MNv4-S (scratch)"),
            ("A2_mnv4_imagenet/pooled", "MNv4-S (ImageNet)"), ("A2_mnv4_imagenet/loso_GH", "MNv4-S (ImageNet)"),
            ("C1_cascade_s/pooled", "HeatNet-S + second stage"))
SUB_COLS = (("species:Pf", "Pf"), ("species:Pv", "Pv"), ("band:<200", "$<$200"), ("band:200-2000", "200--2k"),
            ("band:2000-20000", "2k--20k"), ("band:>20000", "$>$20k"), ("negative", "Spec."))
TAG = {"species:Pf": "Pf", "species:Pv": "Pv", "species:mixed": "mixed", "band:<200": "lt200", "band:200-2000": "200to2000",
       "band:2000-20000": "2000to20000", "band:>20000": "gt20000", "negative": "spec", "positive": "sens"}


def _short(cfg: str) -> str:
    exp, split = cfg.split("/")
    return f"{short_id(exp)}/{split}"


def subgroup_macros(sub: dict) -> dict[str, str]:
    m = {}
    for cfg, rec in (sub.get("configs") or {}).items():
        for site, res in rec.items():
            if site == "seeds":
                continue
            for key, v in res.items():
                if key in TAG:
                    k = f"sub/{_short(cfg)}/{site}/{TAG[key]}"
                    m[k], m[k + "/n"] = fmt(v["rate"], "pct"), str(v["n"])
    return m


def table_subgroups(sub: dict) -> str:
    cfgs = sub.get("configs") or {}
    order = list(MODELS)
    items = sorted(((cfg, rec) for cfg, rec in cfgs.items() if cfg in dict(SUB_ROWS)),
                   key=lambda t: (order.index(t[0].split("/")[0]) if t[0].split("/")[0] in order else 99,
                                  SPLIT_ORDER.index(t[0].split("/")[1]) if t[0].split("/")[1] in SPLIT_ORDER else 9))
    rows, prev = [], None
    for cfg, rec in items:
        exp, split = cfg.split("/")
        both = rec.get("both") or {}
        rows.append(["" if exp == prev else _row_label(exp), TRAINED_ON[split] + _seed_mark(len(rec.get("seeds") or []))]
                    + [fmt((both.get(k) or {}).get("rate"), "pct") for k, _ in SUB_COLS])
        prev = exp
    any_rec = next(iter(cfgs.values()), {}).get("both") or {}
    head = ["Model", "Trained on"] + [_stack(lab, f"({(any_rec.get(k) or {}).get('n', '?')})") for k, lab in SUB_COLS]
    n = max((len(rec.get("seeds") or []) for _c, rec in items), default=SEEDS_FULL)
    return _tabular("ll" + "r" * len(SUB_COLS), head, _space_groups(rows, [c.split("/")[0] for c, _r in items]),
                    colsep="4pt", note=
                    "Both Sudan hospitals together, at each run's threshold fitted on validation data; mean over "
                    f"{_seeds_text(n)}. Sensitivity (\\%) by reference species (Pf: \\textit{{P.~falciparum}}, Pv: "
                    "\\textit{P.~vivax}) and parasite density (/\\textmu L); specificity (\\%) at the parasite-free "
                    f"patients. Patients in brackets. {TRAINING_NOTE}"
                    + (f" {POST_HOC}" if any(c.startswith("C1_cascade_s") for c, _r in items) else ""),
                    groups=[(2, ""), (2, "Species"), (4, "Density (/\\textmu L)"), (1, "")])



def pair_macros(pairs: dict) -> dict[str, str]:
    m = {}
    for p in pairs.get("pairs") or []:
        base = f"pair/{_short(p['a'])}-vs-{_short(p['b'])}"
        for site, r in p["sites"].items():
            k = f"{base}/{site}"
            m[k + "/diff"], m[k + "/lo"], m[k + "/hi"] = (fmt(r["diff"], "signed_auc"), fmt(r["ci95"][0], "signed_auc"),
                                                          fmt(r["ci95"][1], "signed_auc"))
            m[k + "/a"], m[k + "/b"] = fmt(r["auroc_a"], "auc"), fmt(r["auroc_b"], "auc")
    return m


def table_pairs(pairs: dict) -> str:
    """Paired AUROC differences between models at the Sudan hospitals, grouped by the sources A and B were trained on."""
    items = []
    for p in pairs.get("pairs") or []:
        (ea, sa), (eb, sb) = p["a"].split("/"), p["b"].split("/")
        items.append(((ea, TRAINED_ON.get(sa, tex_escape(sa))), (eb, TRAINED_ON.get(sb, tex_escape(sb))), p))
    rows = []
    for title, group in _pair_groups(items):
        rows.append(_group_row(3, title, first=not rows))
        for label, p in group:
            rows.append([label] + [NA if not (r := p["sites"].get(site)) else diff_ci(r["diff"], *r["ci95"])
                                   for site in SUDAN])
    seeds = {tuple(p.get(k) or ()) for p in pairs.get("pairs") or [] for k in ("seeds_a", "seeds_b")}
    only = next(iter(seeds)) if len(seeds) == 1 else ()
    seed_txt = f"seeds {min(only)}--{max(only)} for every model" if only else "seeds as recorded per model"
    return _tabular("lrr", ["Comparison (A $-$ B)", "GS", "SOR"], rows,
                    f"Paired difference in patient-level AUROC on the same patients; patient scores averaged over the "
                    f"seeds ({seed_txt}); 95\\% CI from a patient bootstrap. Bold: CI excludes 0. 2nd stage: the "
                    f"post-hoc second-stage classifier. {TRAINING_NOTE}",
                    colsep="3.5pt", groups=[(1, ""), (2, "$\\Delta$AUROC [95\\% CI]")])


# score-gap analysis (tools/score_gap.py -> results/diagnostics/score_gap_<split>.json)
GAP_MODELS = {"ours": "HeatNet-S s0", "yolo": "YOLO26n s0", "rfdetr": "RF-DETR-N", "mnv4": "MNv4-S ImageNet + head",
              "casc": "HeatNet-S + verifier s0"}
GAP_ALT = (("ours_points_yolo_scores", "swap", "HeatNet-S points, YOLO26n scores"),
           ("yolo_points_ours_scores", "swap_rev", "YOLO26n points, HeatNet-S scores"),
           ("ours_3seed_ensemble", "ens3", "HeatNet-S, three-seed ensemble"),
           ("ours_duplicates_removed", "dedup", "HeatNet-S, duplicates removed (oracle)"))


def score_gap(diag_dir: Path) -> dict[str, dict]:
    return {s: d for s in ("val", "test") if (d := read_json(diag_dir / f"score_gap_{s}.json"))}


def scoregap_macros(sg: dict[str, dict]) -> dict[str, str]:
    m = {}
    for split, rep in sg.items():
        k = f"gap/{split}"
        for short, name in GAP_MODELS.items():
            mod = rep["models"].get(name)
            if not mod:
                continue
            ceil = [v["recall_ceiling"] for v in mod["sites"].values()]
            m[f"{k}/{short}/AP"] = fmt(mod["AP"]["site_mean"], "pct")
            for s in mod["sites"]:
                m[f"{k}/{short}/AP_{s}"] = fmt(mod["AP"][s], "pct")
            m[f"{k}/{short}/ceil_min"], m[f"{k}/{short}/ceil_max"] = fmt(min(ceil), "pct"), fmt(max(ceil), "pct")
            m[f"{k}/{short}/AP_r2"] = fmt(mod["AP_radius_x2"]["site_mean"], "pct")
            for s, v in (rep["parasite_free_fields"].get(name) or {}).items():
                m[f"{k}/{short}/neg_{s}"] = fmt(v["mean"], "f2")
                if "n" in v:
                    m[f"{k}/negn_{s}"] = fmt(v["n"], "int")  # parasite-free annotated fields of that site in the split
        for key, short, _ in GAP_ALT:
            m[f"{k}/{short}"] = fmt(rep["counterfactual_AP"][key]["site_mean"], "pct")
        for short in ("ours", "yolo"):
            t = rep["false_positives"][GAP_MODELS[short]]["ALL"]
            m[f"{k}/{short}/fp_shared"] = fmt(t["also_other_small"] / max(t["n"], 1), "pct")
            m[f"{k}/{short}/fp_dup"] = fmt(t["duplicate"] / max(t["n"], 1), "pct")
        m[f"{k}/onlyyolo_cand"] = fmt(rep["ground_truth"]["only_yolo_but_ours_has_a_subthreshold_candidate"], "pct")
    return m


GAP_ROWS = (  # (candidate locations from, scores from, variant, getter key): the models as trained, the score swaps,
    # then variants of HeatNet-S
    ("HeatNet-S", "HeatNet-S", "as trained", ("model", "ours")), ("YOLO26n", "YOLO26n", "as trained", ("model", "yolo")),
    ("HeatNet-S", "YOLO26n", "", ("alt", "ours_points_yolo_scores")),
    ("YOLO26n", "HeatNet-S", "", ("alt", "yolo_points_ours_scores")),
    ("HeatNet-S", "HeatNet-S", "three-seed ensemble", ("alt", "ours_3seed_ensemble")),
    ("HeatNet-S", "HeatNet-S", "duplicates removed (oracle)", ("alt", "ours_duplicates_removed")),
    ("HeatNet-S", "HeatNet-S", "matching radius $\\times$2", ("radius", "ours")))


def table_scoregap(sg: dict[str, dict]) -> str:
    def value(rep: dict, key: tuple[str, str]) -> float:
        kind, k = key
        if kind == "alt":
            return rep["counterfactual_AP"][k]["site_mean"]
        mod = rep["models"][GAP_MODELS[k]]
        return mod["AP"]["site_mean"] if kind == "model" else mod["AP_radius_x2"]["site_mean"]

    rows = [[cand, score, var] + [fmt(value(sg[s], key), "pct") if s in sg else NA for s in ("val", "test")]
            for cand, score, var, key in GAP_ROWS]
    return _tabular("lllrr", ["Candidates", "Scores", "Variant", "Validation", "Test"],
                    _space_groups(rows, [0, 0, 1, 1, 2, 2, 2]),
                    "Exploratory and post hoc; pooled split, seed 0. Candidates: the model whose candidate locations "
                    "are scored; scores: the model whose scores they carry where the two coincide within 8\\,px. "
                    "Oracle: false positives on an already detected parasite removed using the labels.",
                    groups=[(3, ""), (2, "Site-mean parasite AP (\\%)")])


def git_sha(root: Path) -> str:
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=root, capture_output=True, text=True,
                              check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def drop_macros(agg: dict, bd: dict, ucl: dict) -> dict[str, str]:
    """Object-level AP inside versus outside the training data (relative drop, as is usual for multi-dataset detection).

    drop/<short>/BD/{internal,heldout,rel}: parasite AP on the Bangladesh fields of the pooled test split (model trained
    with Bangladesh) and on the held-out Bangladesh fields (model trained on Uganda and Ghana), mean over seeds, and the
    relative drop in percent. drop/<short>/UCL/{internal,ucl,rel}: site-mean parasite AP on the pooled test split and
    parasite AP on the annotated UCL fields (IGNORE and crowd regions removed), both for the model trained on all
    sources."""
    m: dict[str, str] = {}
    for exp, c in (bd.get("configs") or {}).items():
        a = agg.get((exp, "pooled")) or {}
        if "AP_par_BD" in a and _finite(c.get("AP_mean")):
            internal, held = a["AP_par_BD"][0], float(c["AP_mean"])
            k = f"drop/{short_id(exp)}/BD"
            m[k + "/internal"], m[k + "/heldout"] = fmt(internal, "pct"), fmt(held, "pct")
            m[k + "/rel"] = f"{(1 - held / internal) * 100:.0f}"
    for cfg, c in (ucl.get("configs") or {}).items():
        exp, _, split = cfg.partition("/")
        a, v = agg.get((exp, "pooled")) or {}, (c.get("AP_par") or {}).get("mean")
        if split == "pooled" and "APm_par" in a and _finite(v):
            internal, ext = a["APm_par"][0], float(v) / 100  # ucl AP is stored in points
            k = f"drop/{short_id(exp)}/UCL"
            m[k + "/internal"], m[k + "/ucl"] = fmt(internal, "pct"), fmt(ext, "pct")
            m[k + "/rel"] = f"{(1 - ext / internal) * 100:.0f}"
    return m


def build_tables(root: Path, out: Path | None = None) -> dict:
    out = out or root / GENERATED
    out.mkdir(parents=True, exist_ok=True)
    states = discover_states(root)
    rows, excluded = collect_runs(states)
    agg = aggregate(rows)
    h7, h7_raw = h7_macros(root / "results" / "without_ghana" / "heatnet_s_yolo26n")
    benches = bench_results(root / "results" / "bench")
    try:
        data_state = find_data(root).parents[1]
    except FileNotFoundError:
        data_state = None
    prim, mech, tr = primary(rows), mechanism(rows), trust(rows)
    sg = score_gap(root / "results" / "diagnostics")
    subg = read_json(root / "results" / "diagnostics" / "sudan_subgroups.json") or {}
    pairs = read_json(root / "results" / "diagnostics" / "sudan_auroc_pairs.json") or {}
    ghana = ghana_results(root)
    bd = read_json(root / "results" / "diagnostics" / "bd_transfer.json") or {}
    ucl = read_json(root / "results" / "diagnostics" / "ucl_external.json") or {}
    size = read_json(root / "results" / "diagnostics" / "size_auroc.json") or {}
    macros = {**size_macros(size), **config_macros(root), **env_macros(root / "results" / "kaggle"),
              **run_macros(agg), **paired_macros(rows), **h7, **bench_macros(benches),
              **data_macros(data_state),
              **primary_macros(prim), **band_macros(rows), **scoregap_macros(sg), **robust_macros(rows),
              **manifest_macros(root), **trust_macros(tr), **commission_macros(rows), **range_macros(rows),
              **subgroup_macros(subg), **pair_macros(pairs), **ghana_macros(ghana), **bd_macros(bd),
              **ucl_macros(ucl), **cascade_macros(rows, agg), **drop_macros(agg, bd, ucl),
              **{f"mech/{short_id(m['exp'])}/{m['split']}/{k}": fmt(v, "int" if "neg" in k else "f2")
                 for m in mech for k, v in m.items() if "/" in k}}
    from plasmolite.report import extra_tables  # imports this module; loaded here to avoid a cycle

    supp = extra_tables.collect(rows)
    macros.update(extra_tables.macros(supp))
    write_macros(out / "numbers.tex", macros)
    sudan_n = {p["site"]: (p["n_pos"], p["n_neg"]) for p in prim if p.get("n_pos") is not None and p.get("n_neg") is not None}
    tables = {"tab_models.tex": table_models(agg), "tab_models_pr.tex": table_models(agg, pr=True),
              "tab_external.tex": table_external(agg, sudan_n),
              "tab_external_op.tex": table_external_op(agg, sudan_n), "tab_ucl_extra.tex": table_ucl_extra(ucl),
              "tab_h7.tex": table_h7(h7_raw), "tab_deploy.tex": table_deploy(agg, benches),
              "tab_deploy_plain.tex": table_deploy_plain(agg, benches),
              "tab_commission.tex": table_commission(rows), "tab_primary.tex": table_primary(prim),
              "tab_mechanism.tex": table_mechanism(mech), "tab_scoregap.tex": table_scoregap(sg),
              "tab_subgroups.tex": table_subgroups(subg), "tab_pairs.tex": table_pairs(pairs),
              "tab_ghana.tex": table_ghana(ghana), "tab_bd.tex": table_bd(bd), "tab_ucl.tex": table_ucl(ucl),
              "tab_ucl_models.tex": table_ucl_models(ucl),
              "tab_ablations.tex": table_ablations(agg, ablation_design(root)), "tab_trust.tex": table_trust(tr),
              # compact variants for a 10-page main text: Sudan AUROC with all sources and without Ghana only, and the
              # Bangladesh table split into its two blocks
              "tab_external_main.tex": table_external(agg, sudan_n, ("pooled", "loso_GH")),
              "tab_bd_models.tex": table_bd(bd, "models"), "tab_bd_pairs.tex": table_bd(bd, "pairs"),
              # further analyses from saved outputs (report/extra_tables.py)
              "tab_species.tex": extra_tables.table_species(supp),
              "tab_analysis_abl.tex": extra_tables.table_analysis_ablations(supp)}
    figures = []
    if figure_transfer(ucl, bd, out / "fig_transfer.pdf"):
        figures.append("fig_transfer.pdf")
    if figure_size(size, out / "fig_size.pdf"):
        figures.append("fig_size.pdf")
    if extra_tables.figure(supp, out / "fig_supplement.pdf"):
        figures.append("fig_supplement.pdf")
    for name, text in tables.items():
        body, _, note = text.partition(NOTE_MARK)
        atomic_write_text(out / name, body)
        atomic_write_text(out / name.replace(".tex", "_note.tex"), "% Generated -- do not edit.\n" + note.strip() + "\n")
    manifest = {"generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), "git": git_sha(root),
                "states": [s.relative_to(root).as_posix() for s in states],
                "runs_used": [{"run_id": r["run"]["run_id"], "state": Path(r["state"]).relative_to(root).as_posix()}
                              for r in rows],
                "runs_excluded": [{**e, "state": Path(e["state"]).relative_to(root).as_posix()} for e in excluded],
                "h7": sorted(h7_raw), "bench_devices": [b["device_label"] for b in benches],
                "n_macros": len(macros), "files": sorted(tables) + figures + ["numbers.tex"]}
    atomic_write_json(out / "MANIFEST.json", manifest)
    return manifest
