"""Data preparation stages (CPU kernel): index -> cache -> splits -> audit.

Every stage is resumable: pass-1 analysis writes per-chunk results, the cache commits per chunk, and the ledger
(pipeline/state.py) skips stages already done with the same configuration key.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from plasmolite.data import harmonize as hz
from plasmolite.data.cache import CLS_PARASITE, CLS_WBC, CacheReader, build_cache
from plasmolite.data.sources import discover, scan_all
from plasmolite.data.splits import make_all_splits, reference_density
from plasmolite.utils import Deadline, Heartbeat, atomic_write_json, log, read_json, read_jsonl, write_jsonl


def _analyse_job(rec: dict) -> tuple[str, dict]:
    try:
        return rec["id"], hz.analyse_image(rec)
    except Exception as exc:  # noqa: BLE001 - one unreadable image must not kill the stage
        return rec["id"], {"error": f"{type(exc).__name__}: {exc}"}


def stage_index(out_dir: Path, cfg: dict, input_roots: list[Path], deadline: Deadline | None, workers: int,
                records: list[dict] | None = None) -> str:
    """Scan sources, analyse every image (EXIF, label frame, FOV), and write index_raw.jsonl."""
    out_dir.mkdir(parents=True, exist_ok=True)
    if records is None:
        bases = discover(input_roots, cfg["sources"])
        missing = [s for s in cfg["sources"] if s not in bases]
        atomic_write_json(out_dir / "sources_found.json", {k: str(v) for k, v in bases.items()} | {"missing": missing})
        if missing:
            log(f"index: WARNING sources not found under {input_roots}: {missing}")
        if not bases:
            raise RuntimeError("no dataset sources found; check kernel dataset_sources")
        recs, issues = scan_all(bases)
    else:
        recs, issues = records, []
    log(f"index: {len(recs)} records from {Counter(r['source'] for r in recs)}")
    part_dir = out_dir / "index_parts"
    part_dir.mkdir(exist_ok=True)
    chunk = 512
    hb = Heartbeat(45, "index")
    pool = ProcessPoolExecutor(max_workers=workers) if workers > 1 else None
    analysed: dict[str, dict] = {}
    try:
        for ci in range(0, len(recs), chunk):
            pf = part_dir / f"part_{ci // chunk:05d}.jsonl"
            if pf.exists():
                for row in read_jsonl(pf):
                    analysed[row["id"]] = row["a"]
                continue
            if deadline is not None and deadline.expired(margin_s=float(cfg.get("deadline_margin_s", 600))):
                log("index: deadline reached; partial (resumable)")
                return "partial"
            batch = recs[ci : ci + chunk]
            res = list(pool.map(_analyse_job, batch, chunksize=8)) if pool else [_analyse_job(r) for r in batch]
            write_jsonl(pf, [{"id": i, "a": a} for i, a in res])
            analysed.update(dict(res))
            hb.beat(lambda ci=ci: f"{min(ci + chunk, len(recs))}/{len(recs)} analysed")
    finally:
        if pool:
            pool.shutdown()
    good = []
    for r in recs:
        a = analysed.get(r["id"])
        if a is None or "error" in a:
            issues.append({"source": r["source"], "item": r["id"], "reason": f"unreadable image: {a and a.get('error')}"})
            continue
        r.update(a)
        good.append(r)
    n_changed = hz.resolve_ambiguous_frames(good)
    for r in good:
        hz.finalize_objects(r)
        for d in r.get("dropped", []):
            issues.append({"source": r["source"], "item": r["id"], "reason": d["reason"]})
    hz.infer_groups(good, cfg.get("group_mode", "device_day"))
    # label-geometry gate (before the expensive cache): labels must lie inside the microscope field of view
    qcfg = cfg.get("frame_qc", {})
    qc = hz.frame_qc(good, float(qcfg.get("min_inside", 0.95)), int(qcfg.get("min_labels", 200)))
    atomic_write_json(out_dir / "frame_qc.json", qc)
    for src, v in qc["sources"].items():
        log(f"frame_qc: {src:10s} {v['labels']:7d} labels in {v['images']:5d} images, inside FOV {v['inside']}")
    if qc["violations"]:
        for v in qc["violations"]:
            log(f"frame_qc: VIOLATION {v}")
        if qcfg.get("enforce", True):
            raise RuntimeError(f"label-geometry QC failed ({len(qc['violations'])} violations; see frame_qc.json): "
                               + "; ".join(qc["violations"][:3]))
    # point annotations get the per-class median diameter of circles/boxes of the same source (raw px)
    per_source: dict[str, list[dict]] = defaultdict(list)
    for r in good:
        per_source[r["source"]].append(r)
    for rs in per_source.values():
        dflt = hz.default_diameters(rs)
        for r in rs:
            for o in r["objs_raw"]:
                if o[3] <= 0:
                    o[3] = dflt.get(o[0], -1.0)
    meds = hz.device_fov_medians(good)
    target = float(cfg["target_fov_px"])
    for r in good:
        fb = meds.get((r["source"], r.get("model"), r["raw_w"], r["raw_h"]))
        r["scale"], r["scale_method"] = hz.scale_for(r, target, fb)
        r["crop"] = list(hz.crop_box(r))
    write_jsonl(out_dir / "index_raw.jsonl", good)
    atomic_write_json(out_dir / "issues.json", {"n": len(issues), "frame_majority_changes": n_changed,
                                                "issues": issues[:5000], "counts": Counter(i["reason"].split(":")[0]
                                                                                           for i in issues)})
    log(f"index: wrote {len(good)} records; {len(issues)} issues logged")
    return "done"


def stage_cache(out_dir: Path, cfg: dict, deadline: Deadline | None, workers: int) -> str:
    recs = list(read_jsonl(out_dir / "index_raw.jsonl"))
    ccfg = {"jpeg_quality": cfg.get("jpeg_quality", 90), "target_fov_px": cfg["target_fov_px"],
            "deadline_margin_s": cfg.get("deadline_margin_s", 600)}
    return build_cache(recs, out_dir / "cache", ccfg, deadline=deadline, workers=workers)


def stage_splits(out_dir: Path, cfg: dict) -> str:
    recs = list(read_jsonl(out_dir / "cache" / "index.jsonl"))
    splits = make_all_splits(recs, cfg.get("splits", {}))
    sdir = out_dir / "splits"
    for name, sp in splits.items():
        existing = read_json(sdir / f"{name}.json")
        if existing and existing.get("hash") != sp["hash"]:
            raise RuntimeError(f"split {name} would change (hash {existing.get('hash')} -> {sp['hash']}); "
                               "splits are never silently regenerated: bump prep_version instead")
        atomic_write_json(sdir / f"{name}.json", sp)
    atomic_write_json(sdir / "SPLITS_INDEX.json", {n: {"hash": s["hash"], **{p: len(s[p]) for p in
                                                   ("train", "val", "test", "commission_pool")}} for n, s in splits.items()})
    parts = [f"{n}={s['hash']}" for n, s in splits.items()]
    log("splits: " + ", ".join(parts))
    return "done"


def _q(v: list[float]) -> dict:
    if not v:
        return {}
    a = np.asarray(v, dtype=np.float64)
    return {"n": len(a), "p10": float(np.percentile(a, 10)), "median": float(np.median(a)), "p90": float(np.percentile(a, 90))}


def stage_audit(out_dir: Path, cfg: dict) -> str:
    """Counts, harmonisation checks (parasite size after scaling per site), group sizes, label overlays."""
    recs = list(read_jsonl(out_dir / "cache" / "index.jsonl"))
    by_src: dict[str, list[dict]] = defaultdict(list)
    for r in recs:
        by_src[r["source"]].append(r)
    report: dict = {"n_images": len(recs), "sources": {}}
    for src, rs in sorted(by_src.items()):
        par_d = [o[3] for r in rs for o in r["objs_c"] if o[0] == CLS_PARASITE and o[3] > 0]
        wbc_d = [o[3] for r in rs for o in r["objs_c"] if o[0] == CLS_WBC and o[3] > 0]
        groups = Counter(r["group"] for r in rs)
        patients = {r["patient"] for r in rs if r.get("patient")}
        dens = []
        if src == "nlm_pf":
            per_p = defaultdict(list)
            for r in rs:
                per_p[r["patient"]].append(r)
            dens = [d for d in (reference_density(v) for v in per_p.values()) if d is not None]
        report["sources"][src] = {
            "site": rs[0]["site"],
            "images": len(rs),
            "annotated_images": sum(1 for r in rs if r["annotated"]),
            "patients": len(patients) or "no ids",
            "groups": len(groups),
            "group_kind": Counter(r["group_kind"] for r in rs).most_common(1)[0][0],
            "largest_group_share": round(max(groups.values()) / len(rs), 3),
            "parasites": sum(1 for r in rs for o in r["objs_c"] if o[0] == CLS_PARASITE),
            "wbc": sum(1 for r in rs for o in r["objs_c"] if o[0] == CLS_WBC),
            "negative_fields": sum(1 for r in rs if r.get("field_label") == 0),
            "parasite_diam_px_after_scaling": _q(par_d),
            "wbc_diam_px_after_scaling": _q(wbc_d),
            "fov_ok_share": round(sum(1 for r in rs if (r.get("fov") or {}).get("ok")) / len(rs), 3),
            "scale_methods": dict(Counter(r["scale_method"] for r in rs)),
            "frames": dict(Counter(f"{r['frame']}:{r.get('frame_info', {}).get('reason')}" for r in rs)),
            "orientations": dict(Counter(str(r.get("orientation")) for r in rs)),
            "devices": dict(Counter(f"{r.get('make')} {r.get('model')} {r['raw_w']}x{r['raw_h']}" for r in rs)
                            .most_common(12)),
            "cache_px": _q([r["cache"]["w"] * r["cache"]["h"] / 1e6 for r in rs]),
            "reference_density_per_ul": _q(dens),
        }
    qc = read_json(out_dir / "frame_qc.json", default=None)
    if qc is not None:  # label-geometry QC from the index stage (share of labels inside the field of view)
        report["frame_qc"] = {k: qc[k] for k in ("min_inside", "sources", "cells", "violations")}
        for src, v in qc["sources"].items():
            if src in report["sources"]:
                report["sources"][src]["labels_inside_fov"] = v["inside"]
    atomic_write_json(out_dir / "audit" / "audit.json", report)
    _overlays(out_dir, recs, int(cfg.get("audit", {}).get("overlays_per_source", 4)))
    log("audit: written audit/audit.json and overlay previews")
    return "done"


def _overlay_sample(recs: list[dict], per_source: int, rng: np.random.Generator) -> list[dict]:
    """`per_source` random labelled images per source, plus one per inferred leakage group (device-day sessions can
    differ in phone, orientation and label quality, so every session gets a visual check)."""
    by_src: dict[str, list[dict]] = defaultdict(list)
    for r in recs:
        if r["objs_c"]:
            by_src[r["source"]].append(r)
    picked: dict[str, dict] = {}
    for rs in by_src.values():
        for r in rng.choice(np.array(rs, dtype=object), size=min(per_source, len(rs)), replace=False):
            picked[r["id"]] = r
        by_group: dict[str, list[dict]] = defaultdict(list)
        for r in rs:
            if r.get("group_kind") != "patient":
                by_group[r["group"]].append(r)
        for g in sorted(by_group):
            r = by_group[g][int(rng.integers(len(by_group[g])))]
            picked[r["id"]] = r
    return [picked[k] for k in sorted(picked)]


def _overlays(out_dir: Path, recs: list[dict], per_source: int) -> None:
    from PIL import Image, ImageDraw

    reader = CacheReader(out_dir / "cache", recs)
    (out_dir / "audit" / "overlays").mkdir(parents=True, exist_ok=True)
    for r in _overlay_sample(recs, per_source, np.random.default_rng(0)):
        img = Image.fromarray(reader.image(r))
        d = ImageDraw.Draw(img)
        for o in r["objs_c"]:
            rad = max(4.0, o[3] / 2 if o[3] > 0 else 8.0)
            col = (0, 200, 0) if o[0] == CLS_PARASITE else (230, 0, 0)
            d.ellipse([o[1] - rad, o[2] - rad, o[1] + rad, o[2] + rad], outline=col, width=2)
        if r.get("fov_c"):
            cx, cy, rr = r["fov_c"]
            d.ellipse([cx - rr, cy - rr, cx + rr, cy + rr], outline=(255, 200, 0), width=2)
        s = 900 / max(img.size)
        img = img.resize((max(1, int(img.size[0] * s)), max(1, int(img.size[1] * s))))
        img.save(out_dir / "audit" / "overlays" / f"{r['id'].replace('/', '__')}.jpg", quality=85)
    reader.close()
