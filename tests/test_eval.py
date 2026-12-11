"""Metrics, paired comparisons, the analysis plan and local threshold re-estimation."""

from __future__ import annotations

import numpy as np

from plasmolite.eval.analyze import evaluate, fit_analysis, fit_tau, fit_threshold, sens_at_spec
from plasmolite.eval.calibration import Calibrator, fit_temperature, sigmoid
from plasmolite.eval.commission import commission_by_site, subpack
from plasmolite.eval.metrics import (
    ap_from_hist,
    auroc,
    average_precision,
    bland_altman,
    cluster_bootstrap,
    cluster_histograms,
    collect,
    ece,
    match_image,
    paired_ap_difference,
    risk_coverage,
    wilson_ci,
    within_frac,
)
from plasmolite.eval.slide import decide, density, fit_density_threshold, fit_field_rule, fit_noise_floor, is_negative_field
from plasmolite.pipeline.runs import pool_class_support

# ------------------------------ metrics

def test_match_is_one_to_one_and_greedy_by_score():
    preds = np.array([[10.0, 10.0], [11.0, 10.0], [50.0, 50.0]])
    scores = np.array([0.6, 0.9, 0.8])
    gt = np.array([[10.0, 10.0]])
    tp = match_image(preds, scores, gt, np.array([5.0]))
    assert tp.tolist() == [False, True, False]


def test_ap_perfect_and_half():
    assert average_precision(np.array([0.9, 0.8]), np.array([True, True]), 2)[0] == 1.0
    ap, _, _ = average_precision(np.array([0.9, 0.8]), np.array([True, False]), 2)
    assert abs(ap - 0.5) < 1e-9


def test_wilson_and_bootstrap():
    p, lo, hi = wilson_ci(45, 50)
    assert lo < p < hi and 0.75 < lo < 0.82
    rng = np.random.default_rng(0)
    vals = rng.random(200)
    clusters = np.repeat(np.arange(40), 5)
    ci = cluster_bootstrap(clusters, lambda idx: float(vals[idx].mean()), n_boot=300)
    assert ci["lo"] <= ci["point"] <= ci["hi"] and ci["n_clusters"] == 40


def test_temperature_recovers_known_scale():
    rng = np.random.default_rng(1)
    z = rng.normal(0, 3, 20000)
    y = (rng.random(len(z)) < sigmoid(z / 2.5)).astype(float)
    assert abs(fit_temperature(z, y) - 2.5) < 0.15
    c = Calibrator("platt").fit(z, y)
    assert c(np.array([0.0]))[0] == np.clip(c(np.array([0.0]))[0], 0.4, 0.6)


def test_ece_auroc_agreement_riskcoverage():
    p = np.array([0.1, 0.4, 0.6, 0.9])
    y = np.array([0, 0, 1, 1])
    assert ece(p, y, n_bins=2)["ece"] < 0.5
    assert auroc(p, y) == 1.0
    ba = bland_altman(np.array([100, 1000, 10000.0]), np.array([110, 900, 12000.0]))
    assert ba["n"] == 3 and abs(ba["bias"]) < 0.1
    assert within_frac(np.array([100.0, 100.0]), np.array([120.0, 140.0]), 0.25) == 0.5
    rc = risk_coverage(np.array([3.0, 2.0, 1.0]), np.array([True, True, False]))
    assert rc["risk"][-1] == 1 / 3 and rc["risk"][0] == 0.0


def test_density_threshold_and_abstention():
    units = [{"est_density": density(p, 400), "slide_label": int(p > 5)} for p in (0, 0, 1, 2, 30, 60, 300)]
    th = fit_density_threshold(units)
    assert th["J"] == 1.0
    for u in units:
        u.update({"wbc": 400, "n_fields": 10, "n_fields_ok": 10, "ci_lo": u["est_density"] * 0.8,
                  "ci_hi": u["est_density"] * 1.2})
    decide(units, th["tau"])
    assert all(u["pred"] == u["slide_label"] for u in units)
    units[0]["wbc"] = 10
    decide(units, th["tau"])
    assert units[0]["refer"] and "few_wbc" in units[0]["refer_reasons"]


def test_summarize_with_ground_truth_but_no_detection_does_not_crash():
    """A site with labelled objects of a class and no detections must not crash the per-site validation."""
    import numpy as np

    from plasmolite.eval.metrics import collect, summarize

    recs = [{"id": "a", "annotated": True, "ann_classes": ["parasite", "wbc"],
             "objs_c": [[0, 10.0, 10.0, 20.0, 0, -1], [0, 50.0, 50.0, 20.0, 0, -1]]}]
    pack = {"ids": np.asarray(["a"]), "ptr": np.asarray([0, 0]), "det": np.zeros((0, 6), np.float32)}
    c = collect(pack, recs, 0, 8.0)
    assert c["n_gt"] == 2 and len(c["scores"]) == 0
    s = summarize(c, 0.5)
    assert s["AP"] == 0.0 and s["F1"] == 0.0 and s["recall"] == 0.0 and s["best_F1"] == 0.0 and s["FN"] == 2


# ------------------------------ paired

def _data(seed=0, n_groups=6, per_group=5, miss_b=0.4):
    """Two sites; model A finds every parasite with clean scores, model B misses a share and adds false alarms."""
    rng = np.random.default_rng(seed)
    recs, da, db, pa, pb, ids = [], [], [], [0], [0], []
    for site in ("BD", "UG"):
        for g in range(n_groups):
            for f in range(per_group):
                rid = f"{site}/{g}/{f}"
                objs = [[0, 30.0 + 40 * i, 50.0 + 3 * f, 20.0, 0, -1] for i in range(int(rng.integers(3, 9)))]
                recs.append({"id": rid, "site": site, "group": f"{site}:{g}", "annotated": True,
                             "ann_classes": ["parasite", "wbc"], "objs_c": objs})
                for o in objs:
                    da.append([0, o[1], o[2], float(rng.normal(3.0, 0.5)), 20.0, 0.1])
                    if rng.random() > miss_b:
                        db.append([0, o[1], o[2], float(rng.normal(1.0, 1.0)), 20.0, 0.1])
                da.append([0, 600.0, 600.0, float(rng.normal(-2.0, 0.5)), 20.0, 0.1])  # one weak false alarm
                for k in range(3):
                    db.append([0, 500.0 + 30 * k, 700.0, float(rng.normal(0.5, 1.0)), 20.0, 0.1])  # false alarms
                pa.append(len(da))
                pb.append(len(db))
                ids.append(rid)

    def pack(d, p):
        return {"ids": np.asarray(ids), "ptr": np.asarray(p, np.int64), "det": np.asarray(d, np.float32)}

    return recs, pack(da, pa), pack(db, pb)


def test_binned_ap_matches_exact_ap_per_site():
    recs, a, b = _data()
    for pack in (a, b):
        h = cluster_histograms(pack, recs, 0, 8.0)
        for site in ("BD", "UG"):
            rs = [r for r in recs if r["site"] == site]
            c = collect(pack, rs, 0, 8.0)
            exact = average_precision(c["scores"], c["tp"], c["n_gt"])[0]
            m = np.array([s == site for s, _ in h["clusters"]])
            approx = ap_from_hist(h["tp"][m].sum(0), h["fp"][m].sum(0), float(h["n_gt"][m].sum()))
            assert abs(exact - approx) < 0.005, (site, exact, approx)
        assert h["n_gt"].sum() == sum(len(r["objs_c"]) for r in recs) and len(h["clusters"]) == 12


def test_paired_difference_and_non_inferiority():
    recs, a, b = _data()
    res = paired_ap_difference(a, b, recs, "par", n_boot=300, seed=1)
    sm = res["site_mean"]
    assert sm["AP_a"] > 0.95 > sm["AP_b"] and sm["diff"] > 0.2
    assert sm["ci95"][0] <= sm["diff"] <= sm["ci95"][1] and sm["ci95"][0] > 0
    assert res["non_inferior"] is True and res["n_boot"] == 300
    assert all(v["n_clusters"] == 6 for v in res["sites"].values())
    # swapped roles: B is clearly inferior to A at the -0.03 margin
    rev = paired_ap_difference(b, a, recs, "par", n_boot=300, seed=1)
    assert rev["non_inferior"] is False and abs(rev["site_mean"]["diff"] + sm["diff"]) < 1e-9
    # a model compared with itself: zero difference, non-inferior, deterministic
    same = paired_ap_difference(a, a, recs, "par", n_boot=100, seed=1)
    assert same["site_mean"]["diff"] == 0.0 and same["site_mean"]["ci95"] == [0.0, 0.0] and same["non_inferior"]
    assert paired_ap_difference(a, b, recs, "par", n_boot=300, seed=1)["site_mean"]["ci95"] == sm["ci95"]


# ------------------------------ analysis

def _neg_field(unit, par, wbc=20, **kw):
    return {"unit": unit, "par_hard": par, "wbc_hard": wbc, "field_label": 0, "slide_label": None, **kw}


def test_field_rule_is_the_smallest_count_reaching_the_specificity_target():
    fields = [_neg_field("a", c) for c in [0] * 90 + [1] * 8 + [5] * 2]
    rule = fit_field_rule(fields, spec_target=0.95)
    assert rule["k"] == 2 and rule["val_specificity"] == 0.98 and rule["n_neg_fields"] == 100
    assert fit_field_rule(fields[:5], spec_target=0.95)["k"] == 1  # too few negatives: any detection


def test_noise_floor_uses_negative_fields_only_and_is_deterministic():
    rng = np.random.default_rng(0)
    neg = [_neg_field(f"p{c}", int(rng.poisson(0.3 + 0.2 * c))) for c in range(4) for _ in range(25)]
    pos = [{"unit": f"q{i}", "par_hard": 400, "wbc_hard": 20, "field_label": 1, "slide_label": 1} for i in range(40)]
    a = fit_noise_floor(neg, 0.95, n_fields=15, n_boot=500, seed=1)
    b = fit_noise_floor(neg + pos, 0.95, n_fields=15, n_boot=500, seed=1)
    assert a["tau"] == b["tau"], "positives must not move the false-positive floor"
    assert a["rule"] == "noise_floor" and a["n_clusters"] == 4 and not a["pooled"]
    assert a["null_median"] < a["tau"] < density(400 * 15, 20 * 15)  # above the typical negative, far below positives
    assert fit_noise_floor(neg[:10], 0.95) is None
    two = fit_noise_floor(neg[:50], 0.95, n_boot=200)  # only two clusters -> pooled resampling
    assert two["pooled"] and two["n_clusters"] == 1


def test_negative_field_definition_covers_image_labels_and_negative_slides():
    assert is_negative_field({"field_label": 0, "slide_label": None})
    assert is_negative_field({"field_label": None, "slide_label": 0})
    assert not is_negative_field({"field_label": 1, "slide_label": None})
    assert not is_negative_field({"field_label": None, "slide_label": 1})


def test_tau_is_never_fitted_on_single_fields_and_applied_to_patients():
    """Single fields never stand in for patients: without parasite-free fields and patients there is no threshold."""
    a = {"tau_rule": "noise_floor", "spec_target": 0.95, "tau_fields": 15, "tau_boot": 100, "min_neg_fields": 20,
         "seed": 0, "count": "hard"}
    only_positive_fields = [{"unit": f"g{i % 3}", "par_hard": 50, "wbc_hard": 10, "par_soft": 50.0, "wbc_soft": 10.0,
                             "field_label": 1, "slide_label": None, "gate_ok": True, "site": "GH", "source": "lacuna_gh",
                             "species": None, "p_pv": float("nan"), "max_p": 0.9, "ref_par": None, "ref_wbc": None}
                            for i in range(30)]
    t = fit_tau(only_positive_fields, a)
    assert t["tau"] is None and t["rule"] == "not_estimable"


def test_object_threshold_weighs_sites_equally():
    calib = Calibrator("none")  # probabilities = sigmoid(logit)

    def site(p_tp, n_tp, p_fp, n_fp, n_gt):
        lg = lambda p: np.log(p / (1 - p))  # noqa: E731
        return {"scores": np.array([lg(p_tp)] * n_tp + [lg(p_fp)] * n_fp), "tp": np.array([True] * n_tp + [False] * n_fp),
                "n_gt": n_gt}

    per_site = {"big": site(0.9, 100, 0.7, 900, 100), "small": site(0.4, 10, 0.3, 0, 10)}
    micro, _ = fit_threshold(per_site, calib, "micro_f1")
    macro, info = fit_threshold(per_site, calib, "macro_f1")
    assert micro > 0.7, "pooled F1 is decided by the large site and loses every object of the small one"
    assert macro <= 0.4 and info["val_F1_by_site"]["small"] == 1.0


def test_equal_width_ece_sees_miscalibration_that_equal_mass_bins_hide():
    p = np.array([0.2] * 50 + [0.9] * 50)
    y = np.array([1.0] * 50 + [0.0] * 50)
    assert abs(ece(p, y, 15, equal_mass=False)["ece"] - 0.85) < 1e-9
    assert ece(p, y, 15, equal_mass=True)["ece"] < 0.2  # equal-mass bins collapse


def test_sens_at_spec_is_read_off_the_scores():
    scores = np.array([0.0, 1.0, 2.0, 3.0, 2.5, 5.0, 6.0, 7.0])
    truth = np.array([0, 0, 0, 0, 1, 1, 1, 1], bool)
    out = sens_at_spec(scores, truth, (0.75, 1.0))
    assert out["0.75"] == {"sensitivity": 1.0, "specificity": 0.75}
    assert out["1.00"] == {"sensitivity": 0.75, "specificity": 1.0}


def _toy():
    """Two sites: Bangladesh-like patients (6 negative, 6 positive, 4 fields each) and Uganda-like fields
    (10 positive, 30 negative from one session). Detections sit on every object; negatives get a weak false alarm."""
    rng = np.random.default_rng(3)
    recs, dets, ptr, ids = [], [], [0], []

    def add(rid, site, source, group, patient, slide, field, n_par, n_wbc):
        objs = [[0, 50.0 + 40 * i, 60.0, 20.0, 0, 0] for i in range(n_par)]
        objs += [[1, 50.0 + 60 * i, 200.0, 48.0, 0, -1] for i in range(n_wbc)]
        recs.append({"id": rid, "site": site, "source": source, "group": group, "patient": patient,
                     "slide_label": slide, "field_label": field, "species": "Pf" if slide == 1 else None,
                     "annotated": True, "ann_classes": ["parasite", "wbc"], "objs_c": objs})
        d = [[o[0], o[1], o[2], 3.0, o[3], 0.1] for o in objs]
        if n_par == 0 and rng.random() < 0.3:
            d.append([0, 300.0, 300.0, -1.5, 20.0, 0.1])  # weak false alarm on a parasite-free field
        dets.extend(d)
        ptr.append(len(dets))
        ids.append(rid)

    for p in range(12):
        for f in range(4):
            add(f"bd/{p}/{f}", "BD", "nlm_pf" if p >= 6 else "nlm_u", f"nlm:{p}", f"P{p}", int(p >= 6), None,
                5 if p >= 6 else 0, 5)
    for f in range(40):
        add(f"ug/{f}", "UG", "lacuna_ug", "ug:neg" if f >= 10 else "ug:pos", None, None, int(f < 10),
            3 if f < 10 else 0, 4)
    pack = {"ids": np.asarray(ids), "ptr": np.asarray(ptr, np.int64), "det": np.asarray(dets, np.float32),
            "quality": np.zeros((0, 7), np.float32), "input_scale": np.float32(1.0)}
    return recs, pack


def test_fit_and_evaluate_roundtrip_reports_plan_v2_fields():
    recs, pack = _toy()
    params = fit_analysis(pack, recs, {"n_boot": 50, "tau_boot": 200})
    assert params["plan"] == "v2" and params["calibration"]["par"]["method"] == "platt"
    assert params["tau"]["rule"] == "noise_floor" and params["tau"]["unit"] == "simulated_negative_slide"
    assert params["field_rule"]["rule"] == "noise_floor" and params["field_rule"]["k"] == 1
    assert set(params["val_info"]["par"]["val_AP_by_site"]) == {"BD", "UG"}
    m = evaluate(pack, recs, params)
    assert m["plan"] == "v2" and m["analysis_hash"] == params["hash"]
    par = m["objects"]["par"]
    assert par["AP_macro"] > 0.99 and set(par["per_site"]) == {"BD", "UG"} and "ece_candidates" in par
    assert m["fields"]["n_neg"] == 30 and m["fields"]["n_groups_neg"] == 1 and m["fields"]["specificity"] == 1.0
    pat = m["patients"]
    assert pat["n_pos"] == 6 and pat["n_neg"] == 6 and pat["tau_rule"] == "noise_floor"
    assert pat["all"]["sensitivity"] == 1.0 and pat["all"]["specificity"] == 1.0
    assert pat["sens_at_spec"]["0.95"]["sensitivity"] == 1.0
    assert pat["all"]["sens_boot"]["n_clusters"] == 12


# ------------------------------ commission external

def _pack(rows):
    """rows: list of (record, n_parasite_detections, n_wbc_detections) -> (records, pack)."""
    recs, dets, ptr, ids = [], [], [0], []
    for rec, n_par, n_wbc in rows:
        recs.append(rec)
        dets += [[0, 20.0 + 30 * i, 40.0, 3.0, 20.0, 0.1] for i in range(n_par)]
        dets += [[1, 20.0 + 60 * i, 300.0, 3.0, 48.0, 0.1] for i in range(n_wbc)]
        ptr.append(len(dets))
        ids.append(rec["id"])
    return recs, {"ids": np.asarray(ids), "ptr": np.asarray(ptr, np.int64),
                  "det": np.asarray(dets, np.float32).reshape(-1, 6), "quality": np.zeros((0, 7), np.float32),
                  "input_scale": np.float32(1.0)}


def _dev():
    """Development validation set: clean negatives (no false alarm), so the frozen threshold is tau = 0."""
    rows = []
    for p in range(8):
        for f in range(5):
            pos = p >= 4
            objs = [[0, 20.0 + 30 * i, 40.0, 20.0, 0, 0] for i in range(6 if pos else 0)]
            objs += [[1, 20.0 + 60 * i, 300.0, 48.0, 0, -1] for i in range(5)]
            rows.append(({"id": f"dev/{p}/{f}", "site": "BD", "source": "nlm_pf" if pos else "nlm_u",
                          "group": f"nlm:{p}", "patient": f"D{p}", "slide_label": int(pos), "field_label": None,
                          "species": "Pf" if pos else None, "annotated": True, "ann_classes": ["parasite", "wbc"],
                          "objs_c": objs}, 6 if pos else 0, 5))
    return _pack(rows)


def _external(rng):
    """Two hospitals whose parasite-free slides carry false alarms (1-3 per field): the dev threshold is too low."""
    rows = []
    for site in ("SD-A", "SD-B"):
        for p in range(22):
            pos = p >= 12
            for f in range(6):
                n_par = 30 if pos else int(rng.integers(1, 4))
                rows.append(({"id": f"{site}/{p}/{f}", "site": site, "source": "sudan", "group": f"sd:{site}:{p}",
                              "patient": f"{site}:{p}", "slide_label": int(pos), "field_label": int(pos),
                              "species": "Pf" if pos else None, "annotated": False, "ann_classes": [],
                              "objs_c": [], "counts": {"parasite": 30 if pos else 0, "wbc": 5}}, n_par, 5))
    return _pack(rows)


def test_negative_controls_restore_specificity_without_touching_the_scored_patients():
    dev_recs, dev_pack = _dev()
    base = fit_analysis(dev_pack, dev_recs, {"n_boot": 50, "tau_boot": 300})
    assert base["tau"]["tau"] == 0.0  # clean development negatives: any detection would make a slide positive
    ext_recs, ext_pack = _external(np.random.default_rng(7))
    res = commission_by_site(ext_pack, ext_recs, base, ms=(2, 4), draws=6, seed=0, n_boot=50)
    assert set(res) == {"SD-A", "SD-B"}
    for site, r in res.items():
        assert r["n_patients"] == 22 and r["n_negative_patients"] == 12
        assert r["frozen"]["specificity"] == 0.0 and r["frozen"]["sensitivity"] == 1.0, site
        for m in ("2", "4"):
            v = r["m"][m]
            assert len(v["draws"]) == 6
            assert v["mean"]["specificity"] > 0.6 and v["mean"]["sensitivity"] == 1.0, (site, m, v["mean"])
            # the control patients of a draw are never among the patients it is scored on
            assert all(d["n_neg"] == 12 - int(m) and d["n_pos"] == 10 for d in v["draws"])
            assert all(d["tau"] > 0 for d in v["draws"])
    # deterministic given the seed
    again = commission_by_site(ext_pack, ext_recs, base, ms=(2,), draws=3, seed=0, n_boot=50)
    assert [d["tau"] for d in again["SD-A"]["m"]["2"]["draws"]] == [d["tau"] for d in res["SD-A"]["m"]["2"]["draws"][:3]]


def test_subpack_keeps_detections_aligned():
    recs, pack = _dev()
    sub = subpack(pack, [0, 39])
    assert list(sub["ids"]) == ["dev/0/0", "dev/7/4"]
    assert sub["ptr"].tolist() == [0, 5, 16]  # 5 WBC, then 6 parasites + 5 WBC


# ------------------------------ commission guard

def test_patient_labels_are_preferred_over_field_labels():
    pool = [{"slide_label": 1, "field_label": 0}] * 3 + [{"slide_label": 0, "field_label": 0}] * 3
    s = pool_class_support(pool)
    assert s["classes"] == [0, 1]
    assert s["min_frac"] == 0.5


def test_single_class_pool_has_zero_support():
    pool = [{"field_label": 1}] * 10
    s = pool_class_support(pool)
    assert s["classes"] == [1]
    assert s["min_frac"] == 0.0


def test_ghana_like_pool_is_below_the_5pct_guard():
    pool = [{"field_label": 1}] * 1000 + [{"field_label": 0}] * 2
    assert pool_class_support(pool)["min_frac"] < 0.05


def test_uganda_like_pool_has_no_negatives():
    pool = [{"field_label": 1}] * 788
    assert pool_class_support(pool)["min_frac"] == 0.0
