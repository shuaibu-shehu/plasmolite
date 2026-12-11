"""Helpers of the analysis scripts in tools/."""

from __future__ import annotations

import json

import numpy as np
import pytest

import external_analysis as H
import external_analysis as S
import external_analysis as X
import score_gap as G
from plasmolite.eval.metrics import match_image

# ------------------------------ sudan analysis

def _u(unit, site, label, pred, species=None, ref=float("nan"), est=100.0):
    return {"unit": unit, "site": site, "slide_label": label, "pred": pred, "species": species, "ref_density": ref,
            "est_density": est}


def test_subgroup_counts_by_species_band_and_site():
    units = [_u("a", "SD-GS", 1, 1, "Pf", 150.0), _u("b", "SD-GS", 1, 0, "Pf", 5000.0), _u("c", "SD-GS", 1, 1, "Pv", 30000.0),
             _u("d", "SD-GS", 0, 0), _u("e", "SD-GS", 0, 1), _u("f", "SD-SOR", 1, 1, "mixed", 500.0),
             _u("g", "SD-SOR", None, 1)]                       # no reference label: ignored
    gs = X.subgroup_counts(units, "SD-GS")
    assert gs["positive"] == [2, 3] and gs["species:Pf"] == [1, 2] and gs["species:Pv"] == [1, 1]
    assert gs["band:<200"] == [1, 1] and gs["band:2000-20000"] == [0, 1] and gs["band:>20000"] == [1, 1]
    assert gs["negative"] == [1, 2] and "species:mixed" not in gs
    both = X.subgroup_counts(units, None)
    assert both["positive"] == [3, 4] and both["species:mixed"] == [1, 1] and both["band:200-2000"] == [1, 1]


def test_mean_over_seeds_averages_rates_not_counts():
    m = X.mean_over_seeds([{"positive": [1, 2]}, {"positive": [2, 2], "negative": [3, 4]}])
    assert m["positive"]["rate"] == pytest.approx(0.75) and m["positive"]["n"] == 2 and m["positive"]["rates"] == [0.5, 1.0]
    assert m["negative"]["rate"] == pytest.approx(0.75)


def test_ensemble_scores_average_log_density_over_seeds_on_common_patients():
    s0 = {"a": _u("a", "SD-GS", 1, 1, est=999.0), "b": _u("b", "SD-GS", 0, 0, est=9.0), "c": _u("c", "SD-SOR", 1, 1)}
    s1 = {"a": _u("a", "SD-GS", 1, 1, est=99.0), "b": _u("b", "SD-GS", 0, 0, est=0.0)}
    e = X.ensemble_scores([s0, s1], "SD-GS")
    assert sorted(e) == ["a", "b"] and e["a"][1] is True and e["b"][1] is False
    assert e["a"][0] == pytest.approx((3.0 + 2.0) / 2) and e["b"][0] == pytest.approx((1.0 + 0.0) / 2)
    assert X.ensemble_scores([], "SD-GS") == {}


def test_paired_auroc_is_zero_for_identical_scores_and_signed_otherwise():
    rng = np.random.default_rng(0)
    y = rng.random(80) < 0.5
    good = {str(i): (float(y[i]) + rng.normal(0, 0.3), bool(y[i])) for i in range(80)}
    noise = {str(i): (rng.normal(), bool(y[i])) for i in range(80)}
    same = X.paired_auroc(good, good, n_boot=200)
    assert same["diff"] == 0.0 and same["ci95"] == [0.0, 0.0] and same["n_patients"] == 80
    better = X.paired_auroc(good, noise, n_boot=200)
    assert better["diff"] > 0.3 and better["ci95"][0] > 0 and better["auroc_a"] > better["auroc_b"]


def test_grouped_bootstrap_keeps_groups_together_and_is_zero_for_identical_scores():
    import external_analysis as T

    rng = np.random.default_rng(1)
    y = rng.random(60) < 0.7
    a = {str(i): (float(y[i]) + rng.normal(0, 0.5), bool(y[i])) for i in range(60)}
    groups = {str(i): f"g{i // 3}" for i in range(60)}                 # 20 groups of 3 patients
    same = T.paired_auroc_grouped(a, a, groups, n_boot=100)
    assert same["diff"] == 0.0 and same["ci95"] == [0.0, 0.0] and same["n_groups"] == 20
    noise = {k: (rng.normal(), v[1]) for k, v in a.items()}
    r = T.paired_auroc_grouped(a, noise, groups, n_boot=200)
    assert r["diff"] > 0 and r["ci95"][0] < r["diff"] < r["ci95"][1] and r["n_patients"] == 60


# ------------------------------ without ghana

def _run(tmp, name, split, seed, shift, noise, rng):
    d = tmp / name
    d.mkdir()
    (d / "run.json").write_text(json.dumps({"run_id": name, "split": split, "seed": seed}), encoding="utf-8")
    units = []
    for site in H.SITES:
        for p in range(40):
            pos = p < 20
            base = 3000.0 if pos else 300.0
            dens = max(0.0, base * (1 + shift * pos) + rng.normal(0, noise))
            units.append({"unit": f"{site}:{p}", "site": site, "slide_label": int(pos), "est_density": dens})
    (d / "units_sudan.json").write_text(json.dumps(units), encoding="utf-8")
    return d


def test_detects_a_real_improvement_and_rejects_none(tmp_path):
    rng = np.random.default_rng(0)
    pooled = [_run(tmp_path, f"P{s}", "pooled", s, 0.0, 2500.0, rng) for s in range(3)]
    nogh = [_run(tmp_path, f"N{s}", "loso_GH", s, 0.0, 300.0, rng) for s in range(3)]  # far less noise -> better AUROC
    units_p = [H.load_units(d) for d in pooled]
    units_n = [H.load_units(d) for d in nogh]
    res = {s: H.paired_difference(H.ensemble(units_n, {1, 2}, s), H.ensemble(units_p, {1, 2}, s), 500) for s in H.SITES}
    assert all(r["n_patients"] == 40 and r["n_pos"] == 20 for r in res.values())
    assert H.verdict(res) == "supported"
    same = {s: H.paired_difference(H.ensemble(units_p, {1, 2}, s), H.ensemble(units_p, {1, 2}, s), 200) for s in H.SITES}
    assert all(r["diff"] == 0.0 for r in same.values()) and H.verdict(same) == "not supported"


def test_cli_writes_the_registered_sets(tmp_path):
    rng = np.random.default_rng(1)
    pooled = [_run(tmp_path, f"P{s}", "pooled", s, 0.0, 2500.0, rng) for s in range(3)]
    nogh = [_run(tmp_path, f"N{s}", "loso_GH", s, 0.0, 300.0, rng) for s in range(3)]
    rc = H.main_without_ghana(["MODEL=toy", f"POOLED={','.join(map(str, pooled))}", f"NOGH={','.join(map(str, nogh))}",
                 "NBOOT=200", f"REPORT={tmp_path / 'out'}"])
    out = json.loads((tmp_path / "out" / "toy.json").read_text(encoding="utf-8"))
    assert rc == 0 and out["sets"]["confirmatory"]["seeds"] == [1, 2] and out["sets"]["all"]["seeds"] == [0, 1, 2]
    assert out["sets"]["confirmatory"]["verdict"] == "supported"


# ------------------------------ score gap

def test_greedy_agrees_with_the_evaluation_matcher():
    rng = np.random.default_rng(0)
    for _ in range(20):
        pxy, gxy = rng.uniform(0, 200, (60, 2)), rng.uniform(0, 200, (25, 2))
        score, radius = rng.normal(size=60), rng.uniform(8, 20, 25)
        match, dist, near = G.greedy(pxy, score, gxy, radius)
        assert np.array_equal(match >= 0, match_image(pxy, score, gxy, radius))
        hit = match >= 0
        assert len(set(match[hit])) == hit.sum()  # one-to-one
        assert np.all(dist[hit] <= radius[match[hit]]) and near[hit].all()


def test_greedy_marks_a_duplicate_as_near_but_unmatched():
    gxy, radius = np.array([[50.0, 50.0]]), np.array([8.0])
    pxy, score = np.array([[51.0, 50.0], [53.0, 50.0], [150.0, 150.0]]), np.array([0.9, 0.8, 0.7])
    match, _, near = G.greedy(pxy, score, gxy, radius)
    assert match.tolist() == [0, -1, -1] and near.tolist() == [True, True, False]
    assert G.greedy(np.zeros((0, 2)), np.zeros(0), gxy, radius)[0].shape == (0,)
    assert not G.greedy(pxy, score, np.zeros((0, 2)), np.zeros(0))[2].any()


def test_assign_is_one_to_one_and_respects_the_radius():
    a = np.array([[0.0, 0.0], [3.0, 0.0], [100.0, 0.0]])
    b, bs = np.array([[1.0, 0.0], [2.0, 0.0], [120.0, 0.0]]), np.array([0.5, 0.9, 0.99])
    res = G.assign(a, b, bs, r=8.0)
    # the best-scoring b in reach (0.9 at x=2) takes its nearest a (x=3); the next takes the remaining one; x=100 stays empty
    assert res[1] == 0.9 and res[0] == 0.5 and np.isnan(res[2])
    assert np.isnan(G.assign(a, np.zeros((0, 2)), np.zeros(0), 8.0)).all()


def test_point_nms_and_near_any():
    xy, score = np.array([[0.0, 0.0], [5.0, 0.0], [30.0, 0.0]]), np.array([0.2, 0.9, 0.5])
    assert sorted(G.point_nms(xy, score, 12.0).tolist()) == [1, 2]
    assert G.near_any(xy, np.array([[29.0, 0.0]]), 2.0).tolist() == [False, False, True]
    assert G.near_any(xy, np.array([[29.0, 0.0]]), np.array([40.0])).all()


def test_pr_points_on_a_known_ranking():
    scores, tps = np.array([0.9, 0.8, 0.7, 0.6]), np.array([True, True, False, True])
    pr = G.pr_points(scores, tps, n_gt=4)
    assert pr["recall_ceiling"] == 0.75 and pr["R@P95"] == 0.5 and pr["P@R50"] == 1.0 and pr["P@R80"] is None


# ------------------------------ size auroc

def test_auroc_ci_point_estimate_and_grouped_resampling():
    scores = {f"p{i}": (float(i), i >= 5) for i in range(10)}  # perfectly separated: AUROC 1, CI [1, 1]
    r = S.auroc_ci(scores, n_boot=200)
    assert r["auroc"] == 1.0 and r["ci95"] == [1.0, 1.0] and (r["n"], r["n_pos"], r["n_neg"], r["n_groups"]) == (10, 5, 5, 10)
    mixed = {f"p{i}": (float(i % 4), i % 2 == 0) for i in range(12)}
    g = S.auroc_ci(mixed, groups={f"p{i}": f"g{i // 2}" for i in range(12)}, n_boot=300)
    assert g["n_groups"] == 6 and g["ci95"][0] <= g["auroc"] <= g["ci95"][1]
    assert S.auroc_ci(mixed, n_boot=300, seed=1) == S.auroc_ci(mixed, n_boot=300, seed=1)  # seeded: reproducible
