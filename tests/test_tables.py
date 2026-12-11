"""Generation of the numbers, tables and figures."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from plasmolite.report import extra_tables as S
from plasmolite.report import tables as T

ROOT = Path(__file__).resolve().parents[1]


# ------------------------------ tables

def _run(state: Path, run_id: str, exp: str, split: str, seed: int, plan: str | None, ap: float, auroc: float,
         mtime: float) -> None:
    d = state / "runs" / run_id
    d.mkdir(parents=True)
    (d / "run.json").write_text(json.dumps({"run_id": run_id, "exp": exp, "kind": "heatnet", "split": split,
                                            "seed": seed}), encoding="utf-8")
    mt = {"objects": {"par": {"AP_macro": ap}}, **({"plan": plan} if plan else {})}
    ms = {"by_site": {"SD-GS": {"patients": {"auroc": auroc}}}, **({"plan": plan} if plan else {})}
    for name, obj in (("metrics_test", mt), ("metrics_sudan", ms)):
        f = d / f"{name}.json"
        f.write_text(json.dumps(obj), encoding="utf-8")
        os.utime(f, (mtime, mtime))


def test_selection_aggregation_and_macros(tmp_path):
    root = tmp_path
    a = root / "results" / "kaggle" / "plasmolite-pipeline" / "v7" / "plasmolite_state"
    b = root / "results" / "kaggle" / "plasmolite-pipeline" / "v8" / "plasmolite_state"
    _run(a, "E1_heatnet_s__pooled__s0", "E1_heatnet_s", "pooled", 0, "v2", 0.70, 0.75, 1000)
    _run(b, "E1_heatnet_s__pooled__s0", "E1_heatnet_s", "pooled", 0, "v2", 0.71, 0.76, 2000)  # newer copy wins
    _run(b, "E1_heatnet_s__pooled__s1", "E1_heatnet_s", "pooled", 1, "v2", 0.75, 0.80, 2000)
    _run(a, "B1_yolo26n__pooled__s0", "B1_yolo26n", "pooled", 0, None, 0.80, 0.90, 1000)  # older analysis version: excluded
    _run(a, "E1_heatnet_s_MINI__pooled__s0", "E1_heatnet_s_MINI", "pooled", 0, "v2", 0.1, 0.5, 1000)
    rows, excluded = T.collect_runs(T.discover_states(root))
    assert [r["run"]["run_id"] for r in rows] == ["E1_heatnet_s__pooled__s0", "E1_heatnet_s__pooled__s1"]
    reasons = {(e["run_id"], e["reason"]) for e in excluded}
    assert ("B1_yolo26n__pooled__s0", "analysis version untagged") in reasons
    assert ("E1_heatnet_s_MINI__pooled__s0", "pipeline check run") in reasons
    assert ("E1_heatnet_s__pooled__s0", "duplicate (less complete or older)") in reasons
    agg = T.aggregate(rows)
    mean, sd, n = agg[("E1_heatnet_s", "pooled")]["APm_par"]
    assert n == 2 and mean == pytest.approx(0.73) and sd == pytest.approx(0.0282843, rel=1e-4)
    m = T.run_macros(agg)
    assert m["E1/pooled/APm_par"] == "73.0" and m["E1/pooled/APm_par/pm"] == r"73.0\,$\pm$\,2.8"
    assert m["E1/pooled/sd_GS_auroc"] == "0.780" and m["E1/pooled/nseeds"] == "2"
    assert "71.0" not in T.table_models(agg) and r"73.0\plsd{2.8}" in T.table_models(agg)
    assert r"HeatNet-S & BD+UG+GH (2 seeds) & 0.780\plsd{0.028}" in T.table_external(agg)  # fewer seeds: marked
    assert r"HeatNet-S & BD+UG+GH (2 seeds) & " in T.table_external_op(agg)  # model and sources in their own columns


def test_macro_file_and_formats(tmp_path):
    T.write_macros(tmp_path / "n.tex", {"E1/pooled/APm_par": "73.0", "data/GH/parasites": T.fmt(360900, "int")})
    text = (tmp_path / "n.tex").read_text(encoding="utf-8")
    assert r"\csname plr@E1/pooled/APm_par\endcsname{73.0}" in text and "360{,}900" in text
    assert r"\providecommand{\R}" in text
    with pytest.raises(ValueError):
        T.write_macros(tmp_path / "bad.tex", {"a{b": "1"})
    assert T.fmt(float("nan"), "pct") == T.NA and T.fmt(-0.0798, "signed_pts") == "$-$8.0"
    assert T.cell((0.5, None, 1), "pct") == "50.0" and T.cell(None, "pct") == T.NA


def test_trust_aggregates_error_reduction_over_seeds():
    def run(seed, tp_acc):
        pt = {"referral_rate": 0.2, "risk_coverage": {"aurc": 0.1},
              "all": {"TP": 40, "FN": 10, "TN": 40, "FP": 10},          # error 20%
              "accepted": {"TP": tp_acc, "FN": 5, "TN": 35, "FP": 5}}   # error 10/(tp_acc+45)
        return {"run": {"exp": "E1_heatnet_s", "split": "pooled", "seed": seed},
                "metrics_sudan": {"by_site": {"SD-GS": {"patients": pt}}}}
    tr = T.trust([run(0, 55), run(1, 55)])  # accepted: 10 errors in 100 patients
    assert len(tr) == 1 and tr[0]["site"] == "SD-GS"
    mean, sd, n = tr[0]["reduction"]
    assert n == 2 and mean == pytest.approx(0.5) and sd == pytest.approx(0.0)  # 20% -> 10%
    assert "50.0" in T.table_trust(tr)


def test_deploy_table_marks_pinned_phone_runs():
    t = {"p50_ms": 80.0, "p95_ms": 90.0, "peak_rss_kb": 190 * 1024, "load_ms": 50.0}
    cfgs = [{"variant": "fp16", "ep": "cpu", "threads": 1, "timing": t},
            {"variant": "fp16", "ep": "xnnpack", "threads": 1, "timing": {"error": "x"}}]
    plain = {"device": {"model": "Pixel 9"}, "protocol": {}, "configs": cfgs}
    pinned = {"device": {"model": "Pixel 9"}, "configs": cfgs,
              "protocol": {"affinity": {"cpus": [0, 1, 2, 3], "max_mhz": [1950, 1950, 1950, 1950]}}}
    tex = T.table_deploy({}, [plain, pinned])
    assert "Pixel 9, 1 thread & 80 & 90 & 190" in tex           # phone panel: latency and memory columns only
    assert "Pixel 9, slow cores, 1 thread & 80 & 90 & 190" in tex  # short label; the cores are named in the note
    assert r"pinned to CPUs 0--3, $\le$\,1.95\,GHz, a proxy for a slower phone" in tex
    assert r"\textit{Phone (fp16 model)}" in tex and "fp16 (deployed) & --" in tex  # its own header; export panel above
    assert "XNNPACK" not in tex  # failed configurations are not rows


def test_bench_macros_record_conditions_and_pinning():
    st = {"thermal_status": 0}
    c = {"variant": "fp16", "ep": "cpu", "threads": 4, "state_before": st, "state_after": {"thermal_status": 1},
         "timing": {"p50_ms": 80.0, "p95_ms": 90.4, "peak_rss_kb": 190 * 1024, "load_ms": 50.0},
         "parity": {"vs_host_same_model": {"detection_F1_min": 1.0}}}
    b = {"device_label": "pixel9-effcores", "configs": [c],
         "device": {"manufacturer": "Google", "model": "Pixel 9", "soc_model": "Tensor G4", "android": "17",
                    "ram_total_mb": 11571, "airplane_mode": True},
         "protocol": {"runs": 100, "warmup": 10, "affinity": {"cpus": [0, 1, 2, 3], "max_mhz": [1950] * 4}}}
    m = T.bench_macros([b])
    k = "bench/pixel9-effcores/"
    assert m[k + "airplane"] == "on" and m[k + "android"] == "17" and m[k + "thermal_max"] == "1"
    assert m[k + "runs"] == "100" and m[k + "pinned_ghz"] == "1.95" and m[k + "pinned_n"] == "4"
    assert m[k + "fp16/cpu/t4/p95"] == "90" and m[k + "fp16/best/parityF1"] == "1.000"
    unpinned = T.bench_macros([{**b, "device_label": "pixel9", "protocol": {}}])
    assert "bench/pixel9/pinned_ghz" not in unpinned and "bench/pixel9/fp16/cpu/t4/p95" in unpinned


def test_phones_that_report_a_model_code_get_their_retail_name_and_chip():
    tecno = {"manufacturer": "TECNO", "model": "TECNO KJ5", "soc_model": "MT6769", "android": "13",
             "ram_total_mb": 3733, "cpu_max_mhz": [2000, 1800], "airplane_mode": True}
    pixel = {"manufacturer": "Google", "model": "Pixel 9", "soc_model": "Tensor G4", "android": "17",
             "ram_total_mb": 11571, "cpu_max_mhz": [3105, 2600, 1950]}
    assert (T.device_name(tecno), T.device_name(tecno, maker=False)) == ("Tecno Spark 20", "Spark 20")
    assert (T.device_name(pixel), T.device_name(pixel, maker=False)) == ("Google Pixel 9", "Pixel 9")
    assert (T.device_soc(tecno), T.device_soc(pixel)) == ("MediaTek Helio G85", "Tensor G4")
    t = {"p50_ms": 706.5, "p95_ms": 724.3, "peak_rss_kb": 180 * 1024, "load_ms": 56.0}
    b = {"device_label": "spark20", "device": tecno, "protocol": {"runs": 100, "warmup": 10},
         "configs": [{"variant": "fp16", "ep": "cpu", "threads": 1, "timing": t}]}
    m = T.bench_macros([b])
    assert m["bench/spark20/name"] == "Tecno Spark 20" and m["bench/spark20/soc"] == "MediaTek Helio G85"
    assert m["bench/spark20/cpu_ghz"] == "2.00"
    assert m["bench/spark20/ram_gb"] == "4" and T.bench_macros([{**b, "device": pixel}])["bench/spark20/ram_gb"] == "12"
    assert (T.installed_ram_gb(7050), T.installed_ram_gb(None)) == ("8", T.NA)
    tex = T.table_deploy({}, [{**b, "device": pixel}, b])
    assert "Spark 20, 1 thread & 706 & 724 & 180" in tex
    assert "Phones: Google Pixel 9 (Tensor G4, 11{,}571 MB RAM, Android 17)" in tex
    assert "Tecno Spark 20 (MediaTek Helio G85, 3{,}733 MB RAM, Android 13)" in tex
    assert "KJ5" not in tex and r"\{" not in tex


def test_plain_deploy_table_names_the_original_model_and_leaves_out_proxy_runs():
    t = {"p50_ms": 706.5, "p95_ms": 724.3, "peak_rss_kb": 180 * 1024, "load_ms": 56.0}
    cfgs = [{"variant": "fp16", "ep": "cpu", "threads": 1, "timing": t},
            {"variant": "fp16", "ep": "xnnpack", "threads": 1, "timing": t},
            {"variant": "int8", "ep": "cpu", "threads": 1, "timing": t}]
    spark = {"device_label": "spark20", "protocol": {"runs": 100, "affinity": None}, "configs": cfgs,
             "device": {"model": "TECNO KJ5", "ram_total_mb": 3733}}
    proxy = {**spark, "device_label": "pixel9-effcores",
             "protocol": {"runs": 100, "affinity": {"cpus": [0], "max_mhz": [1950]}}}
    agg = {("E1_heatnet_s", "pooled"): {"fp16_MB": (0.76, None, 1), "fp16_F1_mean": (0.999, None, 1),
                                        "fp16_F1_min": (0.977, None, 1), "parity_n": (33.0, None, 1),
                                        "parityAP_torch": (0.668, None, 1), "parityAP_fp16": (0.668, None, 1)}}
    body, _, note = T.table_deploy_plain(agg, [proxy, spark]).partition(T.NOTE_MARK)
    assert r"Original, as trained & -- & \multicolumn{2}{c}{(reference)} & 66.8" in body
    assert r"\quad 16-bit (fp16), deployed & 0.76 & 0.999 & 0.977 & 66.8" in body
    assert "Tecno Spark 20 (low-tier, 4 GB RAM)" in body and body.count("CPU thread") == 1  # fp16 on the CPU only
    assert r"\quad 1 CPU thread & 706 & 724 & 180" in body
    assert r"Target (low-tier phone) & -- & $\le$\,1000 & $\le$\,500" in body
    assert "slow" not in body.lower() and "on 33 validation fields" in note and "over 100 runs" in note


def test_ablation_macros_do_not_collide():
    agg = {("ABL_no_white_balance", "pooled"): {"n": 1, "APm_par": (0.78, None, 1)},
           ("ABL_no_stain_colour", "pooled"): {"n": 1, "APm_par": (0.77, None, 1)},
           ("E1_heatnet_s", "pooled"): {"n": 1, "APm_par": (0.76, None, 1)}}
    m = T.run_macros(agg)
    assert m["ABLwb/pooled/APm_par"] == "78.0" and m["ABLcol/pooled/APm_par"] == "77.0" and m["E1/pooled/APm_par"] == "76.0"


def test_band_macros_pool_hospitals_and_average_seeds():
    def run(seed, det_gs, det_sor):
        site = lambda det, n: {"patients": {"sensitivity_by_density_band": {  # noqa: E731
            "200-2000": {"detected": det, "n": n, "sensitivity": det / n}}}}
        return {"run": {"exp": "E1_heatnet_s", "split": "pooled", "seed": seed},
                "metrics_sudan": {"by_site": {"SD-GS": site(det_gs, 16), "SD-SOR": site(det_sor, 13)}}}

    m = T.band_macros([run(0, 3, 5), run(1, 3, 3)])  # (8/29 + 6/29) / 2
    assert m["bands/E1/pooled/200to2000/n"] == "29" and m["bands/E1/pooled/200to2000/sens"] == "24.1"
    assert "bands/E1/pooled/lt200/sens" not in m


def _gap_report(ours, yolo, swap):
    site = {"recall_ceiling": 0.97}
    mod = lambda ap: {"AP": {"site_mean": ap, "BD": ap, "UG": ap, "GH": ap}, "AP_radius_x2": {"site_mean": ap + 0.01},  # noqa: E731
                      "sites": {"BD": site, "UG": {"recall_ceiling": 0.99}, "GH": site}}
    alt = {k: {"site_mean": v} for k, v in (("ours_points_yolo_scores", swap), ("yolo_points_ours_scores", ours + 0.01),
                                            ("ours_3seed_ensemble", ours + 0.015), ("ours_duplicates_removed", ours))}
    fp = {"ALL": {"n": 200, "also_other_small": 80, "duplicate": 4}}
    return {"models": {"HeatNet-S s0": mod(ours), "YOLO26n s0": mod(yolo)}, "counterfactual_AP": alt,
            "false_positives": {"HeatNet-S s0": fp, "YOLO26n s0": fp},
            "parasite_free_fields": {"HeatNet-S s0": {"BD": {"mean": 4.06}}},
            "ground_truth": {"only_yolo_but_ours_has_a_subthreshold_candidate": 0.963}}


def test_scoregap_macros_and_table():
    sg = {"val": _gap_report(0.603, 0.775, 0.768), "test": _gap_report(0.760, 0.839, 0.832)}
    m = T.scoregap_macros(sg)
    assert m["gap/val/ours/AP"] == "60.3" and m["gap/test/swap"] == "83.2" and m["gap/val/ours/neg_BD"] == "4.06"
    assert m["gap/test/ours/ceil_min"] == "97.0" and m["gap/test/ours/ceil_max"] == "99.0"
    assert m["gap/val/yolo/fp_shared"] == "40.0" and m["gap/val/onlyyolo_cand"] == "96.3"
    tex = T.table_scoregap(sg)
    assert "HeatNet-S & YOLO26n &  & 76.8 & 83.2" in tex          # candidates, scores, (no variant), validation, test
    assert "HeatNet-S & HeatNet-S & as trained & 60.3 & 76.0" in tex
    assert T.table_scoregap({"val": sg["val"]}).count("& " + T.NA) == 7  # no test report: one placeholder per row


def test_commissioning_table_lists_only_the_discussed_models():
    cs = {"sites": {"SD-GS": {"frozen": {"sensitivity": 0.64, "specificity": 0.689},
                              "m": {"1": {"mean": {"sensitivity": 0.615, "specificity": 0.63}}}}}}
    rows = [{"run": {"exp": e, "split": sp, "seed": 0}, "commissioning_sudan": cs}
            for e, sp in (("E1_heatnet_s", "pooled"), ("E1_heatnet_s", "loso_GH"), ("A1_mnv4_scratch", "pooled"),
                          ("ABL_no_stain_colour", "pooled"))]
    tex = T.table_commission(rows)
    assert r"\textit{HeatNet-S (BD+UG+GH)" in tex and r"\textit{HeatNet-S (BD+UG)" in tex  # one italic row per model
    assert "MNv4" not in tex and "ABL" not in tex


def test_robust_macros_average_over_seeds(tmp_path):
    for seed, (ap, gate) in enumerate(((0.831, 0.9475), (0.811, 0.9275))):
        d = tmp_path / f"s{seed}"
        d.mkdir()
        (d / "robustness.json").write_text(json.dumps({
            "clean": {"gate_pass_rate": gate, "objects": {"par": {"AP": ap}}},
            "defocus:2.0": {"gate_pass_rate": 0.5275, "objects": {"par": {"AP": 0.754}}}}), encoding="utf-8")
    rows = [{"run": {"exp": "E1_heatnet_s", "split": "pooled", "seed": s}, "dir": str(tmp_path / f"s{s}")} for s in (0, 1)]
    rows.append({"run": {"exp": "E1_heatnet_s", "split": "pooled", "seed": 2}, "dir": str(tmp_path / "missing")})
    m = T.robust_macros(rows)
    assert m["rob/nseeds"] == "2" and m["rob/clean/AP"] == "82.1" and m["rob/clean/gate"] == "93.8"
    assert m["rob/clean/AP/pm"].startswith("82.1") and "pm" in m["rob/clean/AP/pm"] and m["rob/defocus/2.0/AP"] == "75.4"
    assert T.robust_macros(rows, exp="B1_yolo26n") == {} and T.robust_macros([]) == {}


def test_commission_cells_average_over_seeds():
    def cs(sens, spec):
        return {"sites": {"SD-GS": {"frozen": {"sensitivity": sens, "specificity": spec},
                                    "m": {"4": {"mean": {"sensitivity": sens - 0.1, "specificity": spec + 0.1}}}}}}
    rows = [{"run": {"exp": "E1_heatnet_s", "split": "pooled", "seed": i}, "commissioning_sudan": cs(0.6 + 0.1 * i, 0.7)}
            for i in range(2)] + [{"run": {"exp": "E1_heatnet_s", "split": "pooled", "seed": 2}}]
    cells, n = T.commission_cells(rows, "E1_heatnet_s", "pooled")
    assert n == 2 and abs(cells["SD-GS"]["frozen"]["sensitivity"] - 0.65) < 1e-9
    assert abs(cells["SD-GS"]["m4"]["specificity"] - 0.8) < 1e-9 and "m1" not in cells["SD-GS"]
    tex = T.table_commission(rows)
    assert r"\textit{HeatNet-S (BD+UG+GH) (2 seeds)}" in tex                  # fewer seeds than the others: said so
    assert "GS & 65.0 & 70.0 & -- & -- & -- & -- & 55.0 & 80.0" in tex       # sensitivity and specificity apart


def test_subgroup_and_pair_assets():
    sub = {"configs": {"E1_heatnet_s/pooled": {"seeds": [0, 1, 2], "both": {
        "species:Pf": {"rate": 0.67, "n": 61}, "band:<200": {"rate": 0.2, "n": 5}, "negative": {"rate": 0.85, "n": 90}},
        "SD-GS": {"positive": {"rate": 0.64, "n": 50}}}}}
    m = T.subgroup_macros(sub)
    assert m["sub/E1/pooled/both/Pf"] == "67.0" and m["sub/E1/pooled/both/Pf/n"] == "61"
    assert m["sub/E1/pooled/SD-GS/sens"] == "64.0"
    tex = T.table_subgroups(sub)
    assert "HeatNet-S & BD+UG+GH & 67.0" in tex and r"Pf \\ (61)" in tex and r"Spec. \\ (90)" in tex  # headers stacked
    pairs = {"pairs": [{"a": "E1_heatnet_s/loso_GH", "b": "B2_rfdetr_nano/pooled", "sites": {
        "SD-GS": {"diff": 0.015, "ci95": [-0.016, 0.047], "auroc_a": 0.911, "auroc_b": 0.896}}}]}
    pm = T.pair_macros(pairs)
    assert pm["pair/E1/loso_GH-vs-B2/pooled/SD-GS/diff"] == "$+$0.015" and pm["pair/E1/loso_GH-vs-B2/pooled/SD-GS/b"] == "0.896"
    tt = T.table_pairs(pairs)
    assert r"\textit{A trained on BD+UG, B on BD+UG+GH}" in tt          # the training sources go into the group row
    assert r"HeatNet-S\,$-$\,RF-DETR-N & $+$0.015\plci{$-$0.016}{0.047} & --" in tt  # one line; CI includes 0: not bold
    assert r"\multicolumn{2}{c}{$\Delta$AUROC [95\% CI]}" in tt and r"\cmidrule(lr){2-3}" in tt
    assert "seeds as recorded per model" in tt  # the fixture records no seeds: the note does not invent them


def test_post_hoc_marker_is_explained_in_every_table_that_shows_it():
    with_c1 = {("E1_heatnet_s", "pooled"): {"n": 3}, ("C1_cascade_s", "pooled"): {"n": 3}}
    for table in (T.table_models, T.table_external, T.table_external_op):
        body, _, note = table(with_c1).partition(T.NOTE_MARK)
        assert r"$^{\dagger}$" in body and r"$^{\dagger}$Post hoc" in note
    without = {("E1_heatnet_s", "pooled"): {"n": 3}}
    assert all("dagger" not in t(without) for t in (T.table_models, T.table_external, T.table_external_op))


def test_table_cells_format_spread_ci_best_and_significance():
    assert T.pm((0.753, 0.012, 3), "auc") == r"0.753\plsd{0.012}"
    assert T.pm((0.656, None, 1), "auc") == r"0.656\phantom{\plsd{0.000}}"   # one seed: aligned by an invisible sd
    assert T.pm((0.953, 0.004, 3), "auc", best=True) == r"\plbest{0.953}\plsd{0.004}"
    assert T._best([0.874, 0.8742, 0.75, None], "auc") == [True, True, False, False]  # ties at the shown precision
    assert T._best([0.9], "auc") == [False]                                          # nothing to compare with
    assert T.diff_ci(0.220, 0.146, 0.294) == r"\plsig{$+$0.220}\plci{0.146}{0.294}"   # CI excludes 0: bold
    assert T.diff_ci(-0.014, -0.074, 0.046) == r"$-$0.014\plci{$-$0.074}{0.046}"     # bounds signed only when negative
    assert T.diff_ci(0.05, None, None, sig=True, ci=False) == r"\plsig{$+$0.050}"
    assert T._seed_mark(3) == "" and T._seed_mark(1) == r"\plone" and T._seed_mark(2) == " (2 seeds)"


def test_table_style_macros_are_provided_by_the_numbers_file(tmp_path):
    T.write_macros(tmp_path / "n.tex", {"a": "1"})
    text = (tmp_path / "n.tex").read_text(encoding="utf-8")
    for name in ("plsd", "plci", "plbest", "plsig", "plone", "plyes", "plno"):
        assert rf"\providecommand{{\{name}}}" in text  # \providecommand: a document may restyle them afterwards


def test_comparisons_are_grouped_by_how_both_models_were_trained():
    items = [(("E1_heatnet_s", "UG+GH"), ("B1_yolo26n", "UG+GH"), 1), (("E1_heatnet_s", "UG"), ("E1_heatnet_s", "UG+GH"), 2),
             (("E1_heatnet_s", "UG"), ("B2_rfdetr_nano", "UG+GH"), 3), (("B1_yolo26n", "UG"), ("B1_yolo26n", "UG+GH"), 4)]
    groups = T._pair_groups(items)
    assert [t for t, _ in groups] == ["Both trained on UG+GH", "The same model trained on UG $-$ on UG+GH",
                                      "A trained on UG, B on UG+GH"]
    assert groups[0][1] == [(r"HeatNet-S\,$-$\,YOLO26n", 1)]
    assert groups[1][1] == [("HeatNet-S", 2), ("YOLO26n", 4)]  # same model: its name alone


def test_ablation_table_is_a_grid_of_the_components_that_change():
    agg = {(e, "pooled"): {"n": n, "APm_par": (ap, sd, n)} for e, n, ap, sd in (
        ("E1_heatnet_s", 3, 0.763, 0.002), ("ABL_no_white_balance", 3, 0.778, 0.001), ("ABL_scale050", 1, 0.729, None))}
    design = {"E1_heatnet_s": {"colour": True, "wb": True, "scale": 0.75},
              "ABL_no_white_balance": {"colour": True, "wb": False, "scale": 0.75},
              "ABL_scale050": {"colour": True, "wb": True, "scale": 0.5}}
    tex = T.table_ablations(agg, design)
    lines = [ln for ln in tex.splitlines() if r"\plyes" in ln and "&" in ln]
    assert lines[0].startswith(r"\plyes & \plyes & 0.75 & 76.3")            # the deployed configuration first
    assert lines[1].startswith(r"\midrule \plyes & \plno & 0.75 & \plbest{77.8}")  # then the variants, below a rule
    assert lines[2].startswith(r"\plyes & \plyes & 0.50 & 72.9") and lines[2].endswith("& 1 \\\\")


def test_ablation_design_reads_the_settings_that_ran():
    d = T.ablation_design(Path(__file__).resolve().parents[1])
    assert d["E1_heatnet_s"] == {"colour": True, "wb": True, "scale": 0.75}
    assert d["ABL_no_white_balance"]["wb"] is False and d["ABL_no_stain_colour"]["colour"] is False
    assert d["ABL_scale050"]["scale"] == 0.5 and d["ABL_scale100"]["scale"] == 1.0


def test_result_tables_name_each_model_once_and_never_stack_body_cells():
    agg = {(e, s): {"n": n, "sd_GS_auroc": (v, 0.01 if n > 1 else None, n), "sd_SOR_auroc": (v, None, n)}
           for e, s, n, v in (("E1_heatnet_s", "pooled", 3, 0.75), ("E1_heatnet_s", "loso_GH", 3, 0.91),
                              ("E1_heatnet_s", "loso_UG", 1, 0.66), ("B1_yolo26n", "pooled", 3, 0.87))}
    tex = T.table_external(agg, {"SD-GS": (50, 45), "SD-SOR": (50, 45)})
    assert tex.count("HeatNet-S") == 1 and "& BD+UG & " in tex       # the name on its group's first row only
    assert r"BD+GH\plone" in tex and r"\plone One seed." in tex       # single-seed configuration marked and explained
    assert "95 patients each (50 positive, 45 parasite-free)" in tex  # counts from the data, not typed
    assert tex.index("BD+UG+GH") < tex.index("& BD+UG &") < tex.index("BD+GH")  # all sources, then without Ghana
    assert r"\plbest{0.910}" in tex                                    # best AUROC of the column in bold
    for table in (tex, T.table_external_op(agg), T.table_models(agg)):
        assert r"\begin{tabular}[t]" not in table                     # no two-line body cells anywhere


def test_commission_macros_score_the_gap(tmp_path):
    d = tmp_path / "bd"
    d.mkdir()
    curve = [{"k": 0, "patient_spec": 0.70, "patient_sens": 0.80, "field_spec": None, "field_sens": None}] + \
            [{"k": 60, "patient_spec": s, "patient_sens": 0.70, "field_spec": None, "field_sens": None} for s in (0.90, 0.94)]
    (d / "commissioning.json").write_text(json.dumps({"curve": curve}), encoding="utf-8")
    sudan = {"sites": {"SD-GS": {"frozen": {"sensitivity": 0.64, "specificity": 0.70},
                                 "m": {"4": {"mean": {"sensitivity": 0.58, "specificity": 0.72}}}},
                       "SD-SOR": {"frozen": {"sensitivity": 0.58, "specificity": 0.956},
                                  "m": {"4": {"mean": {"sensitivity": 0.73, "specificity": 0.78}}}}}}
    rows = [{"run": {"exp": "E1_heatnet_s", "split": "loso_BD", "seed": 0}, "dir": str(d)},
            {"run": {"exp": "E1_heatnet_s", "split": "pooled", "seed": 0}, "dir": str(tmp_path), "commissioning_sudan": sudan}]
    m = T.commission_macros(rows)
    assert m["comm/rq4/BD/spec0"] == "70.0" and m["comm/rq4/BD/spec60"] == "92.0" and m["comm/rq4/BD/closed"] == "88.0"
    assert m["comm/rq4/SD-GS/closed"] == "8.0" and m["comm/rq4/SD-SOR/closed"] == T.NA  # no gap: already above the target
    assert m["comm/rq4/sites"] == "3" and m["comm/rq4/met"] == "1"
    assert m["comm/E1/pooled/SD-SOR/m4/spec"] == "78.0" and m["comm/E1/pooled/SD-GS/frozen/sens"] == "64.0"


def test_ghana_table_reads_both_result_folders(tmp_path):
    def rec(model, gs, sor):
        site = lambda d: {"auroc_pooled": 0.75, "auroc_nogh": 0.75 + d, "diff": d, "ci95": [d - 0.05, d + 0.05]}  # noqa: E731
        return {"model": model, "sets": {"confirmatory": {"seeds": [1, 2], "sites": {"SD-GS": site(0.0)}},
                                         "all": {"seeds": [0, 1, 2], "sites": {"SD-GS": site(gs), "SD-SOR": site(sor)}}}}
    for folder, model, gs, sor in (("heatnet_s_yolo26n", "E1", 0.158, 0.065), ("mnv4_rfdetr", "A2", 0.209, 0.081),
                                   ("mnv4_rfdetr", "B2", -0.045, -0.165)):
        (tmp_path / "results" / "without_ghana" / folder).mkdir(parents=True, exist_ok=True)
        out = tmp_path / "results" / "without_ghana" / folder / f"{model}.json"
        out.write_text(json.dumps(rec(model, gs, sor)), encoding="utf-8")
    res = T.ghana_results(tmp_path)
    assert sorted(res) == ["A2", "B2", "E1"] and res["E1"]["seeds"] == [0, 1, 2]    # the "all seeds" set, never the subset
    m = T.ghana_macros(res)
    assert m["gh/A2/SD-GS/diff"] == "$+$0.209" and m["gh/E1/SD-SOR/without"] == "0.815" and m["gh/E1/seeds"] == "0,1,2"
    assert m["gh/B2/conf/seeds"] == "1,2" and m["gh/B2/conf/SD-GS/diff"] == "$+$0.000"   # seeds-1-2 subset kept apart
    assert "gh/B2/conf/SD-SOR/diff" not in m
    tex = T.table_ghana(res)
    assert tex.index("HeatNet-S") < tex.index("ImageNet") and "YOLO26n" not in tex
    assert r"\plsig{$+$0.209}\plci{0.159}{0.259}" in tex  # one line: change and its CI, bold because the CI excludes 0
    assert "RF-DETR-N &" in tex and r"\plone" not in tex   # all three seeds: no mark


def test_ghana_table_marks_a_model_with_fewer_seeds():
    site = {"auroc_pooled": 0.9, "auroc_nogh": 0.85, "diff": -0.05, "ci95": [-0.1, 0.0]}
    tex = T.table_ghana({"B2": {"seeds": [0], "sites": {"SD-GS": site, "SD-SOR": site}}})
    assert r"RF-DETR-N\plone & COCO" in tex and r"\plone One seed." in tex


def test_short_ids_of_the_uganda_only_runs_do_not_collide_with_their_counterparts():
    from plasmolite.report.tables import short_id

    assert short_id("E1_heatnet_s") == "E1" and short_id("E1_heatnet_s__loso_BD__s1") == "E1"
    assert short_id("E1_heatnet_s_noGH") == "E1noGH" and short_id("E1_heatnet_s_noGH__loso_BD__s0") == "E1noGH"
    assert short_id("B1_yolo26n_noGH__loso_BD__s2") == "B1noGH" and short_id("ABL_no_white_balance") == "ABLwb"
    assert short_id("ABL_scale050__pooled__s0") == "ABLs050" and short_id("ABL_scale100") == "ABLs100"


def test_ucl_macros_and_tables_report_outcomes_and_pending_ap():
    ucl = {"integrity": {"ok": True, "n_runs": 36},
           "configs": {"E1_heatnet_s/pooled": {"seeds": [0, 1, 2], "auroc_ensemble": 0.72,
                                               "auroc": {"mean": 0.714, "sd": 0.025, "n": 3},
                                               "sensitivity": {"mean": 0.516, "sd": 0.08, "n": 3},
                                               "wbc_per_field": {"mean": 8.0, "sd": 0.5, "n": 3},
                                               "AP_par": {"mean": float("nan"), "sd": 0.0, "n": 0}}},
           "pairs": [{"q": "Q1", "a": "C1_cascade_s/loso_GH", "b": "C1_cascade_s/pooled",
                      "ucl": {"diff": 0.055, "ci95": [0.001, 0.108], "auroc_a": 0.793, "auroc_b": 0.738,
                              "n_patients": 209, "n_pos": 71, "n_neg": 138, "verdict": "higher"},
                      "sudan": {"SD-GS": {"diff": 0.151, "ci95": [0.1, 0.2], "verdict": "higher"},
                                "SD-SOR": {"diff": 0.064, "ci95": [0.02, 0.1], "verdict": "higher"}},
                      "replication": "replicated"},
                     {"q": "Q3", "a": "E1_heatnet_s/pooled", "b": "B2_rfdetr_nano/pooled",
                      "ucl": {"diff": -0.097, "ci95": [-0.175, -0.026], "auroc_a": 0.72, "auroc_b": 0.817,
                              "n_patients": 209, "n_pos": 71, "n_neg": 138, "verdict": "lower"},
                      "sudan": {"SD-GS": {"diff": -0.137, "ci95": [-0.2, -0.05], "verdict": "lower"},
                                "SD-SOR": {"diff": 0.016, "ci95": [-0.03, 0.06], "verdict": "no difference"}},
                      "replication": "Sudan: lower / no difference"}]}
    m = T.ucl_macros(ucl)
    assert m["ucl/integrity"] == "OK" and (m["ucl/n"], m["ucl/pos"], m["ucl/neg"]) == ("209", "71", "138")
    assert m["ucl/E1/pooled/auroc"] == "0.720" and m["ucl/E1/pooled/sens"] == "51.6" and m["ucl/E1/pooled/wbc"] == "8.0"
    assert m["ucl/E1/pooled/AP_par"] == T.NA  # AP not computed yet: no number, not a zero
    k = "ucl/pair/C1/loso_GH-vs-C1/pooled"
    assert (m[k + "/diff"], m[k + "/lo"], m[k + "/outcome"]) == ("$+$0.055", "$+$0.001", "replicated")
    assert m["ucl/pair/E1/pooled-vs-B2/pooled/outcome"] == "no Sudan finding"
    assert (m["ucl/n_replicated"], m["ucl/n_not_replicated"], m["ucl/n_no_sudan"]) == ("1", "0", "1")
    tab = T.table_ucl(ucl)
    assert r"\textit{Trained without Ghana (BD+UG) $-$ with Ghana (BD+UG+GH)}" in tab  # group row of the Q1 comparisons
    # one line per comparison: the UCL change with its CI, then the Sudan changes (bold: CI excludes 0) and the outcome
    assert r"HeatNet-S\,+\,2nd stage & \plsig{$+$0.055}\plci{0.001}{0.108} & \plsig{$+$0.151} & \plsig{$+$0.064} & \plyes" in tab
    assert r"\textit{HeatNet-S models (BD+UG+GH) $-$ pretrained detectors (BD+UG+GH)}" in tab  # sources in the group row
    assert r"HeatNet-S\,$-$\,RF-DETR-N & \plsig{$-$0.097}" in tab and r"& $+$0.016 & --" in tab  # no Sudan finding: --
    assert "209 samples (71 positive, 138 negative" in tab
    assert r"51.6\plsd{8.0}" in T.table_ucl_models(ucl)
    extra = T.table_ucl_extra(ucl)
    assert r"& 8.0 \\" in extra and "not yet computed" in extra and "AP (" not in extra  # no empty AP columns
    assert T.ucl_macros({}) == {}


def test_spanning_header_groups_must_cover_every_column():
    tex = T._tabular("lrr", ["Model", "GS", "SOR"], [["A", "1", "2"]], groups=[(1, ""), (2, "AUROC")])
    assert r"\multicolumn{2}{c}{AUROC}" in tex and r"\cmidrule(lr){2-3}" in tex
    assert tex.index(r"\cmidrule") < tex.index("Model &")  # the group row sits above the column names
    with pytest.raises(ValueError):
        T._tabular("lrr", ["Model", "GS", "SOR"], [], groups=[(1, ""), (1, "AUROC")])


def test_transfer_figure_uses_the_same_comparisons_as_the_tables(tmp_path):
    sud = {"SD-GS": {"diff": 0.158, "ci95": [0.093, 0.231], "n_patients": 95, "verdict": "higher"},
           "SD-SOR": {"diff": 0.065, "ci95": [-0.01, 0.111], "n_patients": 95, "verdict": "no difference"}}
    ucl = {"pairs": [{"q": "Q1", "a": "E1_heatnet_s/loso_GH", "b": "E1_heatnet_s/pooled", "sudan": sud,
                      "ucl": {"diff": 0.059, "ci95": [-0.010, 0.131], "n_patients": 209}}]}
    bd = {"pairs": [{"a": "E1_heatnet_s_noGH", "b": "E1_heatnet_s", "diff": 0.082, "ci95": [0.024, 0.143],
                     "n_patients": 246}]}
    panels = T.transfer_rows(ucl, bd)
    assert [t for t, _ in panels] == ["(a) Effect of leaving Ghana out of training (A: trained without Ghana; B: "
                                      "trained with Ghana)"]  # empty panels are dropped
    rows = dict(panels[0][1])
    assert rows["HeatNet-S"] == {"UCL": (0.059, -0.010, 0.131), "BD": (0.082, 0.024, 0.143),
                                 "SD-GS": (0.158, 0.093, 0.231), "SD-SOR": (0.065, -0.01, 0.111)}
    assert rows["RF-DETR-N"] == {}  # not run: drawn as "not run", never as a zero
    out = tmp_path / "fig.pdf"
    assert T.figure_transfer(ucl, bd, out) and out.stat().st_size > 1000
    assert not T.figure_transfer({}, {}, tmp_path / "none.pdf")


def test_size_macros_and_figure(tmp_path):
    r = lambda a, lo, hi: {"auroc": a, "ci95": [lo, hi], "n": 95}  # noqa: E731
    size = {"models": {"E1_heatnet_s": {"name": "HeatNet-S", "params": 363671},
                       "B1_yolo26n": {"name": "YOLO26n", "params": 2393000},
                       "B2_rfdetr_nano": {"name": "RF-DETR-N", "params": 30400000}},
            "settings": {"UCL": {"name": "UCL", "models": {"E1_heatnet_s": r(0.72, 0.64, 0.79)}},
                         "SD-GS": {"name": "Sudan GS", "models": {"E1_heatnet_s": r(0.753, 0.658, 0.842),
                                                                   "B1_yolo26n": r(0.878, 0.808, 0.937)}}}}
    m = T.size_macros(size)
    assert (m["size/E1/SD-GS/auroc"], m["size/E1/SD-GS/lo"], m["size/B1/SD-GS/hi"]) == ("0.753", "0.658", "0.937")
    assert m["size/ratio/B1"] == "6.6" and m["size/ratio/B2"] == "83.6" and "size/ratio/E1" not in m
    out = tmp_path / "fig_size.pdf"
    assert T.figure_size(size, out) and out.read_bytes()[:4] == b"%PDF"
    assert not T.figure_size({}, tmp_path / "none.pdf")


def test_generated_tables_add_no_spaces_when_read_inside_a_box():
    tex = T._tabular("lr", ["A", "B"], [["x", "1"]], colsep="3pt")
    assert r"\setlength{\tabcolsep}{3pt}%" in tex and tex.rstrip().endswith(r"\end{tabular}%")


def test_compact_variants_keep_only_their_part():
    agg = {(e, s): {"n": 3, "sd_GS_auroc": (0.8, 0.01, 3), "sd_SOR_auroc": (0.9, 0.01, 3)}
           for e in ("E1_heatnet_s", "B1_yolo26n") for s in ("pooled", "loso_GH", "loso_BD")}
    main = T.table_external(agg, splits=("pooled", "loso_GH"))
    assert "BD+UG+GH" in main and "& BD+UG &" in main and "UG+GH &" not in main.replace("BD+UG+GH", "")
    bd = {"configs": {"E1_heatnet_s": {"seeds": [0, 1, 2], "AP_mean": 0.467, "AP_sd": 0.034, "auroc": 0.839},
                      "B1_yolo26n": {"seeds": [0, 1, 2], "AP_mean": 0.189, "AP_sd": 0.082, "auroc": 0.619}},
          "pairs": [{"a": "E1_heatnet_s", "b": "B1_yolo26n", "diff": 0.22, "ci95": [0.146, 0.294], "n_patients": 246,
                     "n_pos": 211, "n_neg": 35}]}
    models, pairs = T.table_bd(bd, "models"), T.table_bd(bd, "pairs")
    assert "0.839" in models and "Comparison" not in models and "(bottom)" not in models
    assert r"\plsig{$+$0.220}\plci{0.146}{0.294}" in pairs and "0.839" not in pairs
    assert "Comparison" in T.table_bd(bd) and "0.839" in T.table_bd(bd)  # the full table keeps both blocks


def test_method_macros_quote_the_settings_the_code_applies():
    m = T.method_macros({})
    assert m["cfg/nms_kernel"] == r"3$\times$3" and m["cfg/topk"] == "3{,}000"
    assert (m["cfg/focal_alpha"], m["cfg/focal_beta"], m["cfg/sigma_frac"]) == ("2", "4", "0.15")
    assert (m["cfg/w_off"], m["cfg/w_size"], m["cfg/w_species"]) == ("1", "0.2", "0.5")
    assert (m["cfg/r_par"], m["cfg/r_wbc"], m["cfg/r_frac"], m["cfg/gate_q"]) == ("8", "16", "0.5", "2")
    assert (m["cfg/pv_threshold"], m["cfg/tile_overlap"], m["cfg/min_conf"], m["cfg/rfdetr_tile"]) == \
        ("0.5", "20", "0.01", "640")
    assert T.method_macros({"radius_min": {"par": 6.0, "wbc": 12.0}})["cfg/r_par"] == "6"  # the config overrides


def test_env_macros_report_gpu_sessions_only_and_flag_disagreement(tmp_path):
    def env(name, cuda, torch):
        d = tmp_path / name / "plasmolite_state"
        d.mkdir(parents=True)
        (d / "env.txt").write_text(f"cuda_available: {cuda}\npython: 3.13.16\nv_torch: {torch}\ncuda: 13.0\n"
                                   "v_timm: 1.0.30\n", encoding="utf-8")
    env("a", "True", "2.11.0+cu130")
    env("b", "False", "2.11.0+cpu")  # CPU data-prep session: ignored
    m = T.env_macros(tmp_path)
    assert m == {"env/python": "3.13.16", "env/torch": "2.11.0", "env/cuda": "13.0", "env/timm": "1.0.30"}
    env("c", "True", "2.12.0+cu130")
    assert T.env_macros(tmp_path)["env/torch"] == "varied"


def test_drop_macros_compare_inside_and_outside_the_training_data():
    agg = {("E1_heatnet_s", "pooled"): {"AP_par_BD": (0.80, 0.01, 3), "APm_par": (0.76, 0.01, 3)}}
    bd = {"configs": {"E1_heatnet_s": {"AP_mean": 0.40}, "E1_heatnet_s_noGH": {"AP_mean": 0.60}}}
    ucl = {"configs": {"E1_heatnet_s/pooled": {"AP_par": {"mean": 57.0}}, "E1_heatnet_s/loso_GH": {"AP_par": {"mean": 66.0}}}}
    m = T.drop_macros(agg, bd, ucl)
    assert (m["drop/E1/BD/internal"], m["drop/E1/BD/heldout"], m["drop/E1/BD/rel"]) == ("80.0", "40.0", "50")
    assert (m["drop/E1/UCL/ucl"], m["drop/E1/UCL/rel"]) == ("57.0", "25")
    assert not any(k.startswith("drop/E1noGH") for k in m)  # no internal counterpart: no drop
    assert T.drop_macros({}, {}, {}) == {}


def test_models_table_can_add_precision_and_recall():
    a = {"n": 3, "params": (360000.0, 0.0, 3), "APm_par": (0.763, 0.002, 3), "APm_wbc": (0.968, 0.001, 3),
         "Pm_par": (0.70, 0.01, 3), "Rm_par": (0.75, 0.01, 3)}
    plain, pr = T.table_models({("E1_heatnet_s", "pooled"): a}), T.table_models({("E1_heatnet_s", "pooled"): a}, pr=True)
    assert "recall" not in plain and "recall" in pr and "70.0" in pr and "75.0" in pr
    assert plain.split(T.NOTE_MARK)[1].strip().endswith("Bold: best in column.")


def test_every_configured_experiment_has_its_own_macro_prefix():
    import yaml  # noqa: PLC0415

    cfg = yaml.safe_load((Path(__file__).resolve().parents[1] / "configs" / "pipeline.yaml").read_text(encoding="utf-8"))
    ids = [e["id"] for e in cfg["experiments"]]
    shorts = [T.short_id(i) for i in ids]
    assert len(set(shorts)) == len(shorts), sorted(s for s in shorts if shorts.count(s) > 1)  # no two share a prefix


def test_ucl_scale_check_macros_stay_out_of_the_spec22_counts_and_tables():
    pair = {"q": "Q4", "a": "ABL_scale050/pooled", "b": "E1_heatnet_s/pooled",
            "ucl": {"diff": 0.003, "ci95": [-0.036, 0.047], "auroc_a": 0.723, "auroc_b": 0.720,
                    "n_patients": 209, "n_pos": 71, "n_neg": 138, "verdict": "no difference"},
            "sudan": {"SD-GS": {"diff": 0.089, "ci95": [0.035, 0.151], "verdict": "higher"},
                      "SD-SOR": {"diff": 0.038, "ci95": [0.006, 0.072], "verdict": "higher"}},
            "replication": "not replicated"}
    cfg = {"seeds": [0, 1, 2], "auroc_ensemble": 0.723, "sensitivity": {"mean": 0.84, "sd": 0.053, "n": 3},
           "AP_par": {"mean": 50.9, "sd": 6.2, "n": 3}}
    ucl = {"integrity": {"ok": True, "n_runs": 39}, "configs": {}, "pairs": [],
           "scale_check": {"spec": "input scale 0.5", "config": cfg, "pair": pair}}
    m = T.ucl_macros(ucl)
    k = "ucl/pair/ABLs050/pooled-vs-E1/pooled"
    assert (m[k + "/diff"], m[k + "/lo"], m[k + "/hi"]) == ("$+$0.003", "$-$0.036", "$+$0.047")
    assert m[k + "/outcome"] == "not replicated" and m[k + "/SD-GS/verdict"] == "higher"
    assert m["ucl/ABLs050/pooled/sens"] == "84.0" and m["ucl/ABLs050/pooled/AP_par"] == "50.9"
    assert (m["ucl/n_replicated"], m["ucl/n_not_replicated"]) == ("0", "0")  # the 14 comparisons only
    assert "ABL" not in T.table_ucl(ucl) and "0.5" not in T.table_ucl_models(ucl)
    assert T.ucl_macros({**ucl, "scale_check": {"pair": {"missing": [["ABL_scale050", "pooled"]]}, "config": None}})


# ------------------------------ extra tables

def _supp_run(tmp_path, exp, seed, units, mt=None, ms=None):
    d = tmp_path / f"{exp}__pooled__s{seed}"
    d.mkdir()
    (d / "units_sudan.json").write_text(json.dumps(units), encoding="utf-8")
    return {"run": {"exp": exp, "split": "pooled", "seed": seed}, "dir": str(d), "metrics_test": mt or {},
            "metrics_sudan": ms or {}}


def _unit(site, label, pred, conf, est, ref, refer=False, unit=None):
    return {"site": site, "slide_label": label, "pred": pred, "confidence": conf, "est_density": est,
            "ref_density": ref, "refer": refer, "unit": unit or f"{site}:{label}:{conf}"}


def test_risk_coverage_orders_by_confidence_and_marks_the_referral_rule(tmp_path):
    us = [_unit("SD-GS", 1, 1, 0.9, 100, 100), _unit("SD-GS", 0, 1, 0.5, 50, 0, refer=True),
          _unit("SD-GS", 0, 0, 0.8, 0, 0), _unit("SD-GS", 1, 0, 0.1, 0, 300)]
    rc = S.risk_coverage([_supp_run(tmp_path, "E1_heatnet_s", 0, us)])["SD-GS"]["E1_heatnet_s"]
    assert rc["coverage"] == [0.25, 0.5, 0.75, 1.0]
    assert rc["risk"] == pytest.approx([0.0, 0.0, 1 / 3, 0.5])  # errors are the 0.5 and 0.1 patients
    assert rc["op"] == pytest.approx((0.75, 1 / 3))  # one referred; one error among the three accepted


def test_bland_altman_uses_positive_patients_with_a_reference_on_the_log_scale(tmp_path):
    us = [_unit("SD-GS", 1, 1, 0.9, 999, 99, unit="a"), _unit("SD-SOR", 1, 1, 0.9, 99, 99, unit="b"),
          _unit("SD-GS", 0, 0, 0.9, 50, 0, unit="c")]
    ba = S.bland_altman([_supp_run(tmp_path, "E1_heatnet_s", 0, us)])
    assert ba["n"] == 2 and sorted(p["diff"] for p in ba["points"]) == pytest.approx([0.0, 1.0])
    assert ba["bias"] == pytest.approx(0.5)


def test_reliability_pools_bins_by_count_and_species_averages_counts(tmp_path):
    rel = [{"lo": 0.0, "hi": 0.5, "n": 10, "conf": 0.2, "acc": 0.1}]
    rel2 = [{"lo": 0.0, "hi": 0.5, "n": 30, "conf": 0.4, "acc": 0.3}]
    sp = {"confusion": {"Pf->Pf": 4, "Pf->Pv": 2, "Pv->Pf": 0, "Pv->Pv": 6}}
    rows = [_supp_run(tmp_path, "E1_heatnet_s", s, [], mt={"objects": {"par": {"reliability": r}}, "patients": {"species": sp}})
            for s, r in ((0, rel), (1, rel2))]
    b = S.reliability(rows)["bins"][0]
    assert (b["n"], b["conf"], b["acc"]) == pytest.approx((40, 0.35, 0.25))
    assert S.species(rows)["test"]["mean"] == [4.0, 2.0, 0.0, 6.0]
    m = S.macros({"species": S.species(rows)})
    assert (m["supp/sp/test/acc"], m["supp/sp/test/pf_as_pv"]) == ("83.3", "33.3")


def test_tables_and_figure_degrade_to_nothing_without_data(tmp_path):
    assert not S.figure({}, tmp_path / "f.pdf")
    assert S.macros({}) == {}


def test_analysis_ablations_average_over_the_seeds_that_have_them(tmp_path):
    rows = []
    for seed, ece in ((0, 0.04), (1, 0.02)):
        r = _supp_run(tmp_path, "E1_heatnet_s", seed, [])
        v = {"name": "quality gate off", "ECE_par": ece, "gate_pass_rate": 1.0, "referral_rate": 0.2,
             "sudan": {"SD-GS": {"auroc": 0.7, "referral_rate": 0.1}}}
        (tmp_path / f"E1_heatnet_s__pooled__s{seed}" / "ablations_analysis.json").write_text(
            json.dumps({"variants": [v]}), encoding="utf-8")
        rows.append(r)
    (row,) = S.analysis_ablations(rows)
    assert row["seeds"] == 2 and row["ECE_par"] == pytest.approx(0.03) and row["sudan"]["SD-GS"]["auroc"] == 0.7
    assert "two seeds" in S.table_analysis_ablations({"ablations": [row]})
