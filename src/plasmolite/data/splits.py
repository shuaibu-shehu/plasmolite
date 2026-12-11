"""Group-aware splits with a hard leakage check.

Leakage unit = `group`: the real patient id for NLM (one slide per patient is assumed: flagged in the audit), or the
inferred device-day session for Lacuna (no slide ids are public). Partitions never share a group, patient, or (for
leave-one-site-out) a site. Splits are deterministic given (records, config, seed) and are stored with a content hash.

Strata: site | source | density band (NLM P. falciparum) | "neg" for imaging sessions whose fields are all labelled
negative. Uganda's negative fields come almost entirely from two sessions of one phone; without their own stratum
both can land in one partition by chance, leaving a split with no negatives to validate, commission or test on.
Ties in the greedy allocation go to the LATER partition, so a stratum with fewer groups than partitions fills the
evaluation partitions first (pooled: test, then validation; LOSO: validation / test before train / commissioning).

Split families
- pooled: every site split 70/10/20 by group, stratified as above.
- loso_<SITE>: train/val from the other sites (by group); the held-out site is split by group into a commissioning
  pool (used only by the K-shot commissioning experiment) and a fixed test part (used for K = 0 and every K > 0).
"""

from __future__ import annotations

import random
from collections import defaultdict

from plasmolite import WBC_PER_UL
from plasmolite.data.cache import CLS_PARASITE, CLS_WBC
from plasmolite.utils import stable_hash

PARTS = ("train", "val", "test", "commission_pool")
DENSITY_BANDS = ((0, 200, "<200"), (200, 2000, "200-2000"), (2000, 20000, "2000-20000"), (20000, float("inf"), ">20000"))


def density_band(density: float | None) -> str:
    if density is None or density != density:  # NaN
        return "unknown"
    for lo, hi, name in DENSITY_BANDS:
        if lo <= density < hi:
            return name
    return "unknown"


def reference_counts(recs: list[dict]) -> tuple[int, int, int]:
    """(parasites, wbc, n_images) over annotated images whose classes are exhaustively labelled."""
    par = wbc = n = 0
    for r in recs:
        if not r.get("annotated"):
            continue
        objs = r.get("objs_c") or r.get("objs_raw") or r.get("objs") or []
        if "parasite" in r["ann_classes"]:
            par += sum(1 for o in objs if o[0] == CLS_PARASITE)
        if "wbc" in r["ann_classes"]:
            wbc += sum(1 for o in objs if o[0] == CLS_WBC)
        n += 1
    return par, wbc, n


def reference_density(recs: list[dict]) -> float | None:
    """Parasites/uL = parasites per WBC x 8,000 (WHO convention), from annotations of images where BOTH classes are
    exhaustively labelled (NLM P. falciparum). None when WBCs were not annotated."""
    both = [r for r in recs if r.get("annotated") and {"parasite", "wbc"} <= set(r["ann_classes"])]
    par, wbc, _ = reference_counts(both)
    if wbc == 0:
        return None
    return WBC_PER_UL * par / wbc


def _group_table(recs: list[dict]) -> dict[str, dict]:
    groups: dict[str, dict] = {}
    for r in recs:
        g = groups.setdefault(r["group"], {"site": r["site"], "sources": set(), "n": 0, "recs": []})
        if g["site"] != r["site"]:
            raise ValueError(f"group {r['group']} spans sites {g['site']} and {r['site']}")
        g["sources"].add(r["source"])
        g["n"] += 1
        g["recs"].append(r)
    for g in groups.values():
        src = sorted(g["sources"])[0]
        band = density_band(reference_density(g["recs"])) if src == "nlm_pf" else "na"
        neg_only = all(r.get("field_label") == 0 for r in g["recs"])  # image-level negatives only (Lacuna sessions)
        g["stratum"] = f"{g['site']}|{src}|{'neg' if neg_only else band}"
    return groups


def _allocate(groups: dict[str, dict], names: list[str], ratios: list[float], seed: int) -> dict[str, str]:
    """Greedy, stratified allocation of whole groups to partitions so image counts approach the ratios.

    Each stratum has its own RNG (seeded by seed + stratum name), so a change in one source's groups cannot reshuffle
    the other sources' partitions."""
    by_stratum: dict[str, list[str]] = defaultdict(list)
    for gid in sorted(groups):
        by_stratum[groups[gid]["stratum"]].append(gid)
    out: dict[str, str] = {}
    for stratum in sorted(by_stratum):
        gids = by_stratum[stratum]
        random.Random(f"{seed}|{stratum}").shuffle(gids)
        total = sum(groups[g]["n"] for g in gids)
        filled = dict.fromkeys(names, 0)
        for gid in gids:
            # put the group where the relative deficit is largest; ties go to the later (evaluation) partition
            deficits = [(ratios[i] * total - filled[n]) / max(ratios[i], 1e-9) for i, n in enumerate(names)]
            # (rounded: equal deficits differ by float noise, e.g. 0.7 * 688 / 0.7 vs 0.1 * 688 / 0.1)
            pick = names[max(range(len(names)), key=lambda i: (round(deficits[i], 6), i))]
            out[gid] = pick
            filled[pick] += groups[gid]["n"]
    return out


def _materialise(recs: list[dict], assign: dict[str, str], meta: dict) -> dict:
    split = {p: [] for p in PARTS}
    for r in sorted(recs, key=lambda r: r["id"]):
        part = assign.get(r["group"])
        if part:
            split[part].append(r["id"])
    split["groups"] = {p: sorted({g for g, a in assign.items() if a == p}) for p in PARTS}
    split["meta"] = meta
    split["hash"] = split_hash(split)
    return split


def split_hash(split: dict) -> str:
    return stable_hash({p: sorted(split.get(p, [])) for p in PARTS})


def make_pooled(recs: list[dict], seed: int, ratios=(0.7, 0.1, 0.2)) -> dict:
    groups = _group_table(recs)
    assign = _allocate(groups, ["train", "val", "test"], list(ratios), seed)
    return _materialise(recs, assign, {"family": "pooled", "seed": seed, "ratios": list(ratios)})


def make_loso(recs: list[dict], held_out: str, seed: int, val_frac: float = 0.15, commission_frac: float = 0.3) -> dict:
    groups = _group_table(recs)
    inside = {g: v for g, v in groups.items() if v["site"] != held_out}
    outside = {g: v for g, v in groups.items() if v["site"] == held_out}
    if not outside:
        raise ValueError(f"no groups for held-out site {held_out}")
    a1 = _allocate(inside, ["train", "val"], [1 - val_frac, val_frac], seed)
    a2 = _allocate(outside, ["commission_pool", "test"], [commission_frac, 1 - commission_frac], seed + 1)
    return _materialise(
        recs,
        {**a1, **a2},
        {"family": "loso", "held_out": held_out, "seed": seed, "val_frac": val_frac, "commission_frac": commission_frac},
    )


def make_all_splits(recs: list[dict], cfg: dict) -> dict[str, dict]:
    seed = int(cfg.get("seed", 20261110))
    sites = sorted({r["site"] for r in recs})
    out = {"pooled": make_pooled(recs, seed, tuple(cfg.get("pooled_ratios", (0.7, 0.1, 0.2))))}
    for s in cfg.get("loso_sites", sites):
        if s in sites:
            out[f"loso_{s}"] = make_loso(recs, s, seed, cfg.get("val_frac", 0.15), cfg.get("commission_frac", 0.3))
    for name, sp in out.items():
        check_no_leakage(sp, recs, name)
    return out


def check_no_leakage(split: dict, recs: list[dict], name: str = "") -> None:
    """Raise AssertionError if any group, patient, or (LOSO) site appears in more than one partition."""
    by_id = {r["id"]: r for r in recs}
    seen: dict[str, dict[str, set]] = {"group": {}, "patient": {}, "site": {}}
    for part in PARTS:
        for rid in split.get(part, []):
            r = by_id[rid]
            for key, val in (("group", r["group"]), ("patient", r.get("patient")), ("site", r["site"])):
                if val is None:
                    continue
                seen[key].setdefault(val, set()).add(part)
    bad_groups = {g: p for g, p in seen["group"].items() if len(p) > 1}
    bad_patients = {g: p for g, p in seen["patient"].items() if len(p) > 1}
    msgs = []
    if bad_groups:
        msgs.append(f"groups in >1 partition: {list(bad_groups.items())[:5]}")
    if bad_patients:
        msgs.append(f"patients in >1 partition: {list(bad_patients.items())[:5]}")
    if split.get("meta", {}).get("family") == "loso":
        held = split["meta"]["held_out"]
        train_sites = {by_id[i]["site"] for p in ("train", "val") for i in split.get(p, [])}
        test_sites = {by_id[i]["site"] for p in ("test", "commission_pool") for i in split.get(p, [])}
        if held in train_sites or test_sites - {held}:
            msgs.append(f"site leakage: train sites {train_sites}, test sites {test_sites}, held-out {held}")
    if msgs:
        raise AssertionError(f"leakage in split {name}: " + "; ".join(msgs))
    if split.get("hash") and split["hash"] != split_hash(split):
        raise AssertionError(f"split {name} content does not match its stored hash")
