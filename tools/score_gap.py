"""Error analysis: where does HeatNet lose parasite AP to the pretrained box detectors?

    python tools/score_gap.py [SPLIT=val|test]        # default val; writes results/diagnostics/score_gap_<split>.{json,md}

Uses only saved prediction packs (pred_<split>.npz of the pooled seed-0 runs) and the label index: no model, no GPU.
Nothing is tuned, selected or re-fitted here. Every model is read at its own validation-frozen operating threshold
(analysis.json).

Questions and the measurements that answer them (parasite class, same matching rule as eval/metrics.py):
- candidates   : recall ceiling at any score (can the model find the parasites at all?)
- localisation : matched distance / match radius; AP with a 1.5x and 2x radius
- duplicates   : false positives that sit on an already-detected parasite; AP with those removed (oracle)
- scoring      : AP when HeatNet's own candidate points carry the nearest YOLO score (and the reverse)
- variance     : AP of a three-seed HeatNet ensemble on seed-0 points
- false alarms : what the false positives are (also flagged by the other models = possibly unlabelled parasites),
                 and detections per parasite-free field
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np

from plasmolite.data.cache import CLS_PARASITE, CLS_WBC
from plasmolite.eval.metrics import average_precision
from plasmolite.infer import load_pack, pack_dets
from plasmolite.utils import atomic_write_json, atomic_write_text, find_data, find_run, read_json  # noqa: E402

RUNS = {  # label -> run id (pooled split)
    "HeatNet-S s0": "E1_heatnet_s__pooled__s0",
    "HeatNet-S s1": "E1_heatnet_s__pooled__s1",
    "HeatNet-S s2": "E1_heatnet_s__pooled__s2",
    "MNv4-S ImageNet + head": "A2_mnv4_imagenet__pooled__s0",
    "YOLO26n s0": "B1_yolo26n__pooled__s0",
    "RF-DETR-N": "B2_rfdetr_nano__pooled__s0",
    # included when its predictions have been pulled; only its own statistics are added
    "HeatNet-S + verifier s0": "C1_cascade_s__pooled__s0",
}
OPTIONAL = ("HeatNet-S + verifier s0",)
OURS, YOLO, RFDETR, SEEDS = "HeatNet-S s0", "YOLO26n s0", "RF-DETR-N", ("HeatNet-S s1", "HeatNet-S s2")
SITES = ("BD", "UG", "GH")
RADIUS_MIN, RADIUS_FRAC, WBC_RADIUS_MIN = 8.0, 0.5, 16.0  # eval/analyze.py DEFAULT_ANALYSIS
PAIR_PX, CONSENSUS_PX, SEED_PX, NMS_PX = 8.0, 10.0, 6.0, 12.0
CROWD_BINS = ((1, 5), (6, 20), (21, 50), (51, 150), (151, 100_000))
SIZE_BINS = ((0.1, 14), (14, 18), (18, 22), (22, 28), (28, 40), (40, 10_000))


# ---------------------------------------------------------------- pure helpers (unit-tested)

def greedy(pxy: np.ndarray, score: np.ndarray, gxy: np.ndarray, radius: np.ndarray):
    """eval.metrics.match_image, also returning the matched GT index, its distance and 'within reach of any GT'."""
    n, m = len(pxy), len(gxy)
    match, dist, near = np.full(n, -1), np.full(n, np.nan), np.zeros(n, bool)
    if n == 0 or m == 0:
        return match, dist, near
    d = np.hypot(pxy[:, None, 0] - gxy[None, :, 0], pxy[:, None, 1] - gxy[None, :, 1])
    within = d <= radius[None, :]
    near = within.any(1)
    rows = np.flatnonzero(near)
    used = np.zeros(m, bool)
    for i in rows[np.argsort(-score[rows], kind="stable")]:
        ok = within[i] & ~used
        if ok.any():
            j = int(np.argmin(np.where(ok, d[i], np.inf)))
            used[j] = True
            match[i], dist[i] = j, d[i, j]
    return match, dist, near


def assign(axy: np.ndarray, bxy: np.ndarray, bscore: np.ndarray, r: float) -> np.ndarray:
    """Each b (descending score) hands its score to its nearest still-free a within r. Per-a score, nan if none."""
    res = np.full(len(axy), np.nan)
    if len(axy) == 0 or len(bxy) == 0:
        return res
    d = np.hypot(axy[:, None, 0] - bxy[None, :, 0], axy[:, None, 1] - bxy[None, :, 1])
    used = np.zeros(len(axy), bool)
    for j in np.argsort(-bscore, kind="stable"):
        col = np.where(used, np.inf, d[:, j])
        i = int(np.argmin(col))
        if col[i] <= r:
            used[i] = True
            res[i] = bscore[j]
    return res


def near_any(axy: np.ndarray, bxy: np.ndarray, r) -> np.ndarray:
    if len(axy) == 0 or len(bxy) == 0:
        return np.zeros(len(axy), bool)
    d = np.hypot(axy[:, None, 0] - bxy[None, :, 0], axy[:, None, 1] - bxy[None, :, 1])
    return (d <= (r if np.isscalar(r) else np.asarray(r)[None, :])).any(1)


def point_nms(xy: np.ndarray, score: np.ndarray, min_dist: float) -> np.ndarray:
    """Greedy point suppression: keep the best, drop everything within min_dist of it. Returns kept indices."""
    keep: list[int] = []
    if len(xy) == 0:
        return np.zeros(0, int)
    d = np.hypot(xy[:, None, 0] - xy[None, :, 0], xy[:, None, 1] - xy[None, :, 1])
    alive = np.ones(len(xy), bool)
    for i in np.argsort(-score, kind="stable"):
        if alive[i]:
            keep.append(int(i))
            alive &= d[i] > min_dist
    return np.asarray(keep, int)


def pr_points(scores: np.ndarray, tps: np.ndarray, n_gt: int) -> dict:
    """Recall at fixed precision, precision at fixed recall and the recall ceiling of a ranked detection list."""
    order = np.argsort(-scores, kind="stable")
    ctp = np.cumsum(tps[order].astype(float))
    prec, rec = ctp / np.arange(1, len(ctp) + 1), ctp / max(n_gt, 1)
    res: dict = {}
    for p in (0.95, 0.9, 0.8):
        ok = np.flatnonzero(prec >= p)
        res[f"R@P{int(p * 100)}"] = float(rec[ok[-1]]) if len(ok) else 0.0
    for r in (0.5, 0.7, 0.8):
        ok = np.flatnonzero(rec >= r)
        res[f"P@R{int(r * 100)}"] = float(prec[ok[0]]) if len(ok) else None
    res["recall_ceiling"] = float(rec[-1]) if len(rec) else 0.0
    return res


def thr_logit(run_dir: Path) -> float:
    """The run's validation-frozen parasite threshold (calibrated probability) as a raw logit."""
    a = read_json(run_dir / "analysis.json")
    pa, t = a["calibration"]["par"]["params"], a["thr"]["par"]
    return (math.log(t / (1 - t)) - pa["b"]) / pa["a"]


def _ap(score, tp, n_gt) -> float:
    return float(average_precision(np.asarray(score, np.float64), np.asarray(tp, bool), int(n_gt))[0])


# ---------------------------------------------------------------- analysis

def analyse(split: str) -> dict:
    runs = {}
    for label, run_id in RUNS.items():
        try:
            runs[label] = find_run(ROOT, run_id, f"pred_{split}.npz", "analysis.json")
        except FileNotFoundError:
            if label not in OPTIONAL:
                raise
    return _analyse(split, runs)


def _analyse(split: str, RUNS: dict) -> dict:  # noqa: N803 - the body reads the run registry under its module name
    packs = {n: load_pack(d / f"pred_{split}.npz") for n, d in RUNS.items()}
    ids = [str(x) for x in packs[OURS]["ids"]]
    for n, p in packs.items():
        if [str(x) for x in p["ids"]] != ids:
            raise SystemExit(f"{n}: field order differs from {OURS}")
    thr = {n: thr_logit(d) for n, d in RUNS.items()}
    want, recs = set(ids), {}
    with (find_data(ROOT) / "cache" / "index.jsonl").open(encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if r["id"] in want:
                recs[r["id"]] = r
    if len(recs) != len(ids):
        raise SystemExit(f"label index holds {len(recs)} of {len(ids)} fields")

    per = {n: {k: [] for k in ("score", "tp", "site", "ngt_img", "dr", "tp15", "tp20")} for n in RUNS}
    alt = {k: {"score": [], "tp": [], "site": []} for k in
           ("ours_points_yolo_scores", "yolo_points_ours_scores", "ours_3seed_ensemble", "ours_duplicates_removed",
            "yolo_duplicates_removed", "ours_point_nms")}
    gt = {"site": [], "d": [], "ngt_img": [], **{n: [] for n in RUNS}}
    neg = {n: {s: [] for s in SITES} for n in RUNS}
    fp_keys = ("n", "duplicate", "on_wbc", "outside_fov", "also_other_small", "also_rfdetr", "also_both", "none")
    fps = {m: {s: dict.fromkeys(fp_keys, 0) for s in (*SITES, "ALL")} for m in (OURS, YOLO)}
    n_img = dict.fromkeys(SITES, 0)

    for ii, rid in enumerate(ids):
        rec = recs[rid]
        if not rec.get("annotated") or "parasite" not in rec["ann_classes"]:
            continue
        site, si = rec["site"], SITES.index(rec["site"])
        n_img[site] += 1
        objs = np.asarray(rec.get("objs_c") or [], np.float64).reshape(-1, 6)
        g = objs[objs[:, 0] == CLS_PARASITE]
        gxy, gd = g[:, 1:3], g[:, 3]
        radius = np.maximum(RADIUS_MIN, RADIUS_FRAC * np.where(gd > 0, gd, 0))
        w = objs[objs[:, 0] == CLS_WBC] if "wbc" in rec["ann_classes"] else np.zeros((0, 6))
        wr = np.maximum(WBC_RADIUS_MIN, RADIUS_FRAC * np.where(w[:, 3] > 0, w[:, 3], 0))
        fov = rec.get("fov_c")
        dets, res = {}, {}
        for n in RUNS:
            d = pack_dets(packs[n], ii)
            d = d[d[:, 0] == CLS_PARASITE]
            match, dist, near = greedy(d[:, 1:3], d[:, 3], gxy, radius)
            dets[n], res[n] = d, (match, near)
            tp = match >= 0
            p = per[n]
            p["score"].append(d[:, 3])
            p["tp"].append(tp)
            p["site"].append(np.full(len(d), si))
            p["ngt_img"].append(np.full(len(d), len(gxy)))
            p["dr"].append(np.where(tp, dist / radius[np.clip(match, 0, None)], np.nan) if len(gxy) else np.full(len(d), np.nan))
            p["tp15"].append(greedy(d[:, 1:3], d[:, 3], gxy, radius * 1.5)[0] >= 0)
            p["tp20"].append(greedy(d[:, 1:3], d[:, 3], gxy, radius * 2.0)[0] >= 0)
            sj = np.full(len(gxy), -np.inf)
            sj[match[tp]] = d[tp, 3]
            gt[n].append(sj)
            if len(gxy) == 0:
                neg[n][site].append(int((d[:, 3] >= thr[n]).sum()))
        gt["site"].append(np.full(len(gxy), si))
        gt["d"].append(gd)
        gt["ngt_img"].append(np.full(len(gxy), len(gxy)))

        e, y = dets[OURS], dets[YOLO]

        def add(key, xy, score, tp=None):
            alt[key]["score"].append(score)
            alt[key]["tp"].append(greedy(xy, score, gxy, radius)[0] >= 0 if tp is None else tp)  # noqa: B023
            alt[key]["site"].append(np.full(len(score), si))  # noqa: B023

        ys = assign(e[:, 1:3], y[:, 1:3], y[:, 3], PAIR_PX)
        add("ours_points_yolo_scores", e[:, 1:3], np.where(np.isnan(ys), -20.0 + 0.01 * e[:, 3], ys))
        es = assign(y[:, 1:3], e[:, 1:3], e[:, 3], PAIR_PX)
        add("yolo_points_ours_scores", y[:, 1:3], np.where(np.isnan(es), -20.0 + 0.01 * y[:, 3], es))
        others = [assign(e[:, 1:3], dets[s][:, 1:3], dets[s][:, 3], SEED_PX) for s in SEEDS]
        add("ours_3seed_ensemble", e[:, 1:3], (e[:, 3] + sum(np.where(np.isnan(o), -4.0, o) for o in others)) / 3.0)
        for nm, key in ((OURS, "ours_duplicates_removed"), (YOLO, "yolo_duplicates_removed")):
            mt, nr = res[nm]
            keep = ~(nr & (mt < 0))
            add(key, dets[nm][keep, 1:3], dets[nm][keep, 3], tp=(mt >= 0)[keep])
        kk = point_nms(e[:, 1:3], e[:, 3], NMS_PX)
        add("ours_point_nms", e[kk, 1:3], e[kk, 3])

        for nm, other in ((OURS, YOLO), (YOLO, OURS)):
            d = dets[nm]
            mt, nr = res[nm]
            fp = (mt < 0) & (d[:, 3] >= thr[nm])
            if not fp.any():
                continue
            fxy, dup = d[fp, 1:3], nr[fp]
            wb = near_any(fxy, w[:, 1:3], wr) if len(w) else np.zeros(len(fxy), bool)
            of = np.hypot(fxy[:, 0] - fov[0], fxy[:, 1] - fov[1]) > fov[2] if fov else np.zeros(len(fxy), bool)
            o1 = near_any(fxy, dets[other][dets[other][:, 3] >= thr[other], 1:3], CONSENSUS_PX)
            o2 = near_any(fxy, dets[RFDETR][dets[RFDETR][:, 3] >= thr[RFDETR], 1:3], CONSENSUS_PX)
            for scope in (site, "ALL"):
                t = fps[nm][scope]
                t["n"] += int(fp.sum())
                t["duplicate"] += int(dup.sum())
                t["on_wbc"] += int((wb & ~dup).sum())
                t["outside_fov"] += int((of & ~dup).sum())
                t["also_other_small"] += int((o1 & ~dup).sum())
                t["also_rfdetr"] += int((o2 & ~dup).sum())
                t["also_both"] += int((o1 & o2 & ~dup).sum())
                t["none"] += int((~dup & ~wb & ~of & ~o1 & ~o2).sum())

    per = {n: {k: np.concatenate(v) for k, v in p.items()} for n, p in per.items()}
    alt = {k: {kk: np.concatenate(v) for kk, v in a.items()} for k, a in alt.items()}
    gt = {k: np.concatenate(v) for k, v in gt.items()}
    n_gt = {s: int((gt["site"] == i).sum()) for i, s in enumerate(SITES)}

    def macro(score, tp, site):
        v = [_ap(score[site == i], tp[site == i], n_gt[s]) for i, s in enumerate(SITES)]
        return {"site_mean": float(np.mean(v)), **dict(zip(SITES, v))}

    rep: dict = {"split": split, "note": "descriptive; nothing tuned on this split", "n_fields": n_img,
                 "n_gt": n_gt, "threshold_logit": thr, "runs": {n: str(d.relative_to(ROOT).as_posix()) for n, d in RUNS.items()},
                 "models": {}, "counterfactual_AP": {}, "false_positives": fps, "parasite_free_fields": {}}
    for n, p in per.items():
        m = {"AP": macro(p["score"], p["tp"], p["site"]), "AP_radius_x1.5": macro(p["score"], p["tp15"], p["site"]),
             "AP_radius_x2": macro(p["score"], p["tp20"], p["site"]), "sites": {}}
        for i, s in enumerate(SITES):
            sel = p["site"] == i
            m["sites"][s] = {**pr_points(p["score"][sel], p["tp"][sel], n_gt[s]),
                             "candidates_per_field": float(sel.sum() / max(n_img[s], 1))}
        dr = p["dr"][p["tp"] & (p["score"] >= thr[n])]
        m["localisation"] = {"median_dist_over_radius": float(np.nanmedian(dr)), "p90": float(np.nanpercentile(dr, 90)),
                             "share_beyond_half_radius": float(np.mean(dr > 0.5))}
        rep["models"][n] = m
        rep["parasite_free_fields"][n] = {
            s: {"n": len(v), "mean": float(np.mean(v)), "median": float(np.median(v)), "p95": float(np.percentile(v, 95))}
            for s, v in neg[n].items() if len(v) >= 20}
    for k, a in alt.items():
        rep["counterfactual_AP"][k] = macro(a["score"], a["tp"], a["site"])

    so, sy, sr = (gt[n] for n in (OURS, YOLO, RFDETR))
    eo, ey = so >= thr[OURS], sy >= thr[YOLO]
    only_y = ey & ~eo
    rep["ground_truth"] = {
        "both": float(np.mean(eo & ey)), "only_ours": float(np.mean(eo & ~ey)), "only_yolo": float(np.mean(only_y)),
        "neither": float(np.mean(~eo & ~ey)),
        "only_yolo_but_ours_has_a_subthreshold_candidate": float(np.mean(np.isfinite(so[only_y]))) if only_y.any() else None}
    rep["recall_by_crowding"] = [
        {"parasites_in_field": [lo, hi], "n_gt": int(sel.sum()), "ours": float(np.mean(eo[sel])), "yolo": float(np.mean(ey[sel])),
         "rfdetr": float(np.mean(sr[sel] >= thr[RFDETR])),
         "precision_ours": _prec(per[OURS], thr[OURS], lo, hi), "precision_yolo": _prec(per[YOLO], thr[YOLO], lo, hi)}
        for lo, hi in CROWD_BINS if (sel := (gt["ngt_img"] >= lo) & (gt["ngt_img"] <= hi)).any()]
    rep["recall_by_diameter_px"] = [
        {"d": [lo, hi], "n_gt": int(sel.sum()), "ours": float(np.mean(eo[sel])), "yolo": float(np.mean(ey[sel]))}
        for lo, hi in SIZE_BINS if (sel := (gt["d"] > lo) & (gt["d"] <= hi)).any()]
    return rep


def _prec(p: dict, thr: float, lo: int, hi: int) -> float | None:
    sel = (p["ngt_img"] >= lo) & (p["ngt_img"] <= hi) & (p["score"] >= thr)
    return float(np.mean(p["tp"][sel])) if sel.any() else None


# ---------------------------------------------------------------- report

def _pct(v) -> str:
    return "" if v is None else f"{v * 100:.1f}"


def render_md(rep: dict) -> str:
    L = [f"# Score-gap analysis, pooled {rep['split']} split", "",
         f"Parasite class; fields {rep['n_fields']}; ground-truth parasites {rep['n_gt']}. Each model at its own "
         "validation-frozen threshold. Generated by tools/score_gap.py — do not edit.", "",
         "## 1. AP, recall ceiling and operating points", "",
         "| model | site-mean AP | BD | UG | GH | recall ceiling BD/UG/GH | recall at 90% precision BD/UG/GH | "
         "candidates per field |", "|---|---|---|---|---|---|---|---|"]
    for n, m in rep["models"].items():
        s, a = m["sites"], m["AP"]
        L.append(f"| {n} | {_pct(a['site_mean'])} | {_pct(a['BD'])} | {_pct(a['UG'])} | {_pct(a['GH'])} | "
                 + " / ".join(_pct(s[x]["recall_ceiling"]) for x in SITES) + " | "
                 + " / ".join(_pct(s[x]["R@P90"]) for x in SITES) + " | "
                 + " / ".join(f"{s[x]['candidates_per_field']:.0f}" for x in SITES) + " |")
    names = {"ours_points_yolo_scores": "HeatNet-S points, YOLO26n scores", "yolo_points_ours_scores":
             "YOLO26n points, HeatNet-S scores", "ours_3seed_ensemble": "HeatNet-S three-seed ensemble",
             "ours_duplicates_removed": "HeatNet-S, duplicates removed (oracle)", "yolo_duplicates_removed":
             "YOLO26n, duplicates removed (oracle)", "ours_point_nms": "HeatNet-S, 12 px point suppression"}
    L += ["", "## 2. Counterfactuals on seed 0 (site-mean AP; BD / UG / GH)", "", "| variant | site-mean AP | BD | UG | GH |",
          "|---|---|---|---|---|"]
    for n in (OURS, YOLO):
        a = rep["models"][n]["AP"]
        L.append(f"| {n} (as is) | {_pct(a['site_mean'])} | {_pct(a['BD'])} | {_pct(a['UG'])} | {_pct(a['GH'])} |")
    for k, a in rep["counterfactual_AP"].items():
        L.append(f"| {names[k]} | {_pct(a['site_mean'])} | {_pct(a['BD'])} | {_pct(a['UG'])} | {_pct(a['GH'])} |")
    L += ["", "## 3. Localisation and match radius", "",
          "| model | median distance / radius | 90th pct | AP at 1.5x radius | AP at 2x radius |", "|---|---|---|---|---|"]
    for n, m in rep["models"].items():
        lo = m["localisation"]
        L.append(f"| {n} | {lo['median_dist_over_radius']:.2f} | {lo['p90']:.2f} | {_pct(m['AP_radius_x1.5']['site_mean'])} | "
                 f"{_pct(m['AP_radius_x2']['site_mean'])} |")
    L += ["", "## 4. False positives at the frozen threshold (all sites)", "",
          "| model | false positives | duplicate of a detected parasite | on a WBC | also flagged by the other small model | "
          "also by RF-DETR-N | by both | none of these |", "|---|---|---|---|---|---|---|---|"]
    for n, t in rep["false_positives"].items():
        a, d = t["ALL"], max(t["ALL"]["n"], 1)
        L.append(f"| {n} | {a['n']} | {_pct(a['duplicate'] / d)} | {_pct(a['on_wbc'] / d)} | {_pct(a['also_other_small'] / d)} | "
                 f"{_pct(a['also_rfdetr'] / d)} | {_pct(a['also_both'] / d)} | {_pct(a['none'] / d)} |")
    L += ["", "## 5. Detections per parasite-free field at the frozen threshold (sites with at least 20 such fields)", "",
          "| model | site | fields | mean | median | 95th pct |", "|---|---|---|---|---|---|"]
    for n, t in rep["parasite_free_fields"].items():
        for s, v in t.items():
            L.append(f"| {n} | {s} | {v['n']} | {v['mean']:.2f} | {v['median']:.1f} | {v['p95']:.1f} |")
    g = rep["ground_truth"]
    L += ["", "## 6. Ground-truth parasites: who finds what", "",
          f"Both {_pct(g['both'])}% · only HeatNet-S {_pct(g['only_ours'])}% · only YOLO26n {_pct(g['only_yolo'])}% · neither "
          f"{_pct(g['neither'])}%. Of those only YOLO26n finds, HeatNet-S has a candidate below its threshold for "
          f"{_pct(g['only_yolo_but_ours_has_a_subthreshold_candidate'])}%.", "",
          "| parasites in field | n | recall HeatNet-S | recall YOLO26n | recall RF-DETR-N | precision HeatNet-S | "
          "precision YOLO26n |", "|---|---|---|---|---|---|---|"]
    for r in rep["recall_by_crowding"]:
        lo, hi = r["parasites_in_field"]
        L.append(f"| {lo}–{hi if hi < 100_000 else '…'} | {r['n_gt']} | {_pct(r['ours'])} | {_pct(r['yolo'])} | "
                 f"{_pct(r['rfdetr'])} | {_pct(r['precision_ours'])} | {_pct(r['precision_yolo'])} |")
    L += ["", "| annotated diameter (cache px) | n | recall HeatNet-S | recall YOLO26n |", "|---|---|---|---|"]
    for r in rep["recall_by_diameter_px"]:
        lo, hi = r["d"]
        L.append(f"| {lo:.0f}–{hi if hi < 10_000 else '…'} | {r['n_gt']} | {_pct(r['ours'])} | {_pct(r['yolo'])} |")
    return "\n".join(L) + "\n"


def main(argv: list[str]) -> int:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            pass
    kv = dict(x.split("=", 1) for x in argv if "=" in x)
    split = kv.get("SPLIT", "val")
    if split not in ("val", "test"):
        print(__doc__)
        return 1
    rep = analyse(split)
    out = ROOT / "results" / "diagnostics"
    atomic_write_json(out / f"score_gap_{split}.json", rep)
    atomic_write_text(out / f"score_gap_{split}.md", render_md(rep))
    print(render_md(rep))
    print(f"-> {out / f'score_gap_{split}.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
