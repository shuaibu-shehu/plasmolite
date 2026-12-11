"""Leakage test (CLAUDE.md hard rule): zero patient/group/site overlap across partitions.

Runs on synthetic records always, and on every real split file of a data build pulled into results/kaggle/.
"""

import json
from pathlib import Path

import pytest

from plasmolite.data.splits import check_no_leakage, make_all_splits, split_hash


def _recs():
    recs = []
    for site in ("BD", "UG", "GH"):
        for g in range(12):
            for i in range(5):
                recs.append({"id": f"{site}/{g}/{i}", "site": site, "group": f"{site}:{g}",
                             "patient": f"{site}:{g}" if site == "BD" else None, "source": "nlm_pf" if site == "BD"
                             else "lacuna_ug", "annotated": True, "ann_classes": ["parasite", "wbc"],
                             "objs_c": [[0, 1, 1, 10, 0, 0]] * g + [[1, 5, 5, 40, 0, -1]] * 3})
    return recs


def test_splits_have_no_group_patient_or_site_overlap():
    recs = _recs()
    splits = make_all_splits(recs, {"seed": 1, "loso_sites": ["BD", "UG", "GH"]})
    assert set(splits) == {"pooled", "loso_BD", "loso_UG", "loso_GH"}
    for name, sp in splits.items():
        check_no_leakage(sp, recs, name)
        ids = [i for p in ("train", "val", "test", "commission_pool") for i in sp[p]]
        assert len(ids) == len(set(ids)) == len(recs)


def test_leakage_check_fails_on_group_overlap():
    recs = _recs()
    sp = make_all_splits(recs, {"seed": 1})["pooled"]
    moved = sp["train"][0]
    sp["test"].append(moved)  # same image (hence same group) in train and test
    with pytest.raises(AssertionError):
        check_no_leakage(sp, recs, "tampered")


def test_leakage_check_fails_on_site_leak_in_loso():
    recs = _recs()
    sp = make_all_splits(recs, {"seed": 1, "loso_sites": ["UG"]})["loso_UG"]
    ug_test = sp["test"][:5]
    sp["test"] = sp["test"][5:]
    sp["train"] = sp["train"] + ug_test
    sp["hash"] = split_hash(sp)
    with pytest.raises(AssertionError):
        check_no_leakage(sp, recs, "loso_UG")


def test_splits_are_deterministic():
    a = make_all_splits(_recs(), {"seed": 7})
    b = make_all_splits(_recs(), {"seed": 7})
    assert {k: v["hash"] for k, v in a.items()} == {k: v["hash"] for k, v in b.items()}


REAL = sorted((Path(__file__).resolve().parents[1] / "results" / "kaggle").glob("**/data/v2/splits/*.json"))


@pytest.mark.skipif(not REAL, reason="no data build pulled yet (results/kaggle/**/data/v2/splits/*.json)")
@pytest.mark.parametrize("path", REAL, ids=lambda p: p.name)
def test_real_split_files(path):
    sp = json.loads(path.read_text(encoding="utf-8"))
    if "train" not in sp:
        pytest.skip("index file")
    groups = sp["groups"]
    seen = {}
    for part, gs in groups.items():
        for g in gs:
            assert g not in seen, f"group {g} in {seen[g]} and {part}"
            seen[g] = part
    assert sp["hash"] == split_hash(sp)


def test_allocation_of_one_stratum_is_independent_of_the_others():
    """Per-stratum RNG: changing one source's groups must not reshuffle another source's partitions."""
    base = _recs()
    extra = [dict(r, id=r["id"] + "/x", group="BD:extra", patient="BD:extra") for r in base if r["group"] == "BD:0"]
    a = make_all_splits(base, {"seed": 3, "loso_sites": []})["pooled"]
    b = make_all_splits(base + extra, {"seed": 3, "loso_sites": []})["pooled"]
    part_a = {i: p for p in ("train", "val", "test") for i in a[p]}
    part_b = {i: p for p in ("train", "val", "test") for i in b[p]}
    for rid, part in part_a.items():
        if not rid.startswith("BD/"):
            assert part_b[rid] == part


def test_negative_only_sessions_reach_the_evaluation_partitions():
    """Two all-negative sessions (as in Uganda) must not both fall into training by chance."""
    recs = _recs()
    for g, n in (("UG:negA", 622), ("UG:negB", 66)):  # real sizes: 0.7 * 688 / 0.7 != 0.1 * 688 / 0.1 in floats
        recs += [{"id": f"UG/{g}/{i}", "site": "UG", "group": g, "patient": None, "source": "lacuna_ug",
                  "annotated": True, "ann_classes": ["parasite"], "objs_c": [], "field_label": 0} for i in range(n)]
    for seed in range(5):
        sp = make_all_splits(recs, {"seed": seed, "loso_sites": ["UG", "BD"]})
        where = {name: {p: sorted(g for g in s["groups"][p] if "neg" in g) for p in s["groups"]} for name, s in sp.items()}
        assert len(where["pooled"]["test"]) == 1 and len(where["pooled"]["val"]) == 1 and not where["pooled"]["train"]
        assert len(where["loso_UG"]["test"]) == 1 and len(where["loso_UG"]["commission_pool"]) == 1
        assert len(where["loso_BD"]["val"]) == 1 and len(where["loso_BD"]["train"]) == 1
