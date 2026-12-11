"""NLM Malaria Screener Sudan dataset (Yu et al., Malaria Journal 2023): external, evaluation-only source.

Two hospitals (Gezira Slanj "GS", Alsororab "SOR"), one slide per patient, 190 patients (100 positive, 90 negative),
image-level expert counts (parasites, WBC) by WHO Level-1 microscopists. No boxes -> never used to train detectors.
Licence (NLM Data License Agreement): commercial and non-commercial use and redistribution
permitted with attribution ("Courtesy of the U.S. National Library of Medicine") and citation of Yu et al. 2023.

Images are streamed member-by-member from the remote ZIP with HTTP range requests (only thick-smear PNGs, ~38 GB of
transfer); each chunk is harmonised into the standard shard cache and the temporary files are deleted.
"""

from __future__ import annotations

import csv
import io
import shutil
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from dataclasses import asdict
from pathlib import Path

from plasmolite.data import harmonize as hz
from plasmolite.data.cache import encode_one, make_record
from plasmolite.data.sources import Member, list_members, read_member
from plasmolite.utils import Deadline, Heartbeat, atomic_write_bytes, atomic_write_json, log, read_json, read_jsonl, write_jsonl

SITES = {"GS": "SD-GS", "SOR": "SD-SOR"}


def _norm_row(row: dict) -> dict:
    return {k.strip().lower(): (v or "").strip() for k, v in row.items() if k}


def _index_members(members: list[Member]) -> tuple[dict, dict]:
    """name -> member, and (hospital, category, basename) -> members (for folder-naming mismatches)."""
    by_name, by_stem = {}, {}
    for m in members:
        by_name[m.name] = m
        parts = m.name.split("/")
        if len(parts) == 6 and parts[1] == "thick" and parts[2] == "images" and m.name.endswith(".png"):
            by_stem.setdefault((parts[0], parts[3], parts[-1]), []).append(m)
    return by_name, by_stem


def _resolve_member(by_name: dict, by_stem: dict, hosp: str, category: str, folder: str, stem: str,
                    issues: list) -> Member | None:
    """Exact path first; otherwise a unique image stem in the same hospital/category.

    The archive's folder name is not always `{patient_id}_{slide_id}` (e.g. GT `0171a1_1` -> folder `0171a_1`),
    which silently dropped 41 GT rows (3 patients) before this fallback.
    """
    name = f"{hosp}/thick/images/{category}/{folder}/{stem}.png"
    mem = by_name.get(name)
    if mem is not None:
        return mem
    cands = by_stem.get((hosp, category, f"{stem}.png"), [])
    if len(cands) == 1:
        issues.append({"source": "sudan", "item": name, "reason": f"resolved by unique image stem -> {cands[0].name}"})
        return cands[0]
    issues.append({"source": "sudan", "item": name,
                   "reason": "GT row without image member" if not cands else f"ambiguous stem ({len(cands)} candidates)"})
    return None


def build_records(url: str, members: list[Member], issues: list) -> list[dict]:
    by_name, by_stem = _index_members(members)
    recs = []
    for m in members:
        parts = m.name.split("/")
        if len(parts) != 4 or parts[1] != "thick" or parts[2] != "GT" or not parts[3].endswith(".csv"):
            continue
        hosp, category = parts[0], parts[3][:-4]
        site = SITES.get(hosp)
        if site is None:
            continue
        text = read_member(url, m).decode("utf-8-sig", errors="replace")
        cat_l = category.lower()
        if "negative" in cat_l:
            label, species = 0, None
        elif "mixed" in cat_l:
            label, species = 1, "mixed"
        elif "falciparum" in cat_l:
            label, species = 1, "Pf"
        elif "vivax" in cat_l:
            label, species = 1, "Pv"
        else:
            issues.append({"source": "sudan", "item": m.name, "reason": "unknown category; skipped"})
            continue
        for row in csv.DictReader(io.StringIO(text)):
            r = _norm_row(row)
            pid, sid, img = r.get("patient_id_thick"), r.get("slide_id_thick"), r.get("image_id_thick")
            if not (pid and sid and img):
                issues.append({"source": "sudan", "item": str(row), "reason": "incomplete GT row"})
                continue
            stem = img[:-4] if img.lower().endswith(".png") else img
            folder = f"{pid}_{sid}"
            mem = _resolve_member(by_name, by_stem, hosp, category, folder, stem, issues)
            if mem is None:
                continue
            name = mem.name
            try:
                par, wbc = int(float(r.get("parasite_count_gt", "nan"))), int(float(r.get("wbc_count_gt", "nan")))
            except ValueError:
                issues.append({"source": "sudan", "item": name, "reason": "non-numeric counts"})
                continue
            recs.append(make_record(
                id=f"sudan/{hosp}/{folder}/{stem}", source="sudan", site=site, patient=f"{hosp}:{folder}",
                group=f"sd:{hosp}:{folder}", group_kind="patient", species=species, slide_label=label,
                annotated=False, ann_classes=[], path=name, rel=name, label_frame="raw", coord_mode="abs", objs=[],
                counts={"parasite": par, "wbc": wbc}, field_label=1 if par > 0 else 0, remote=asdict(mem)))
    return recs


def _download(job: tuple[str, dict, str]) -> str:
    url, mem, out = job
    data = read_member(url, Member(**mem))
    atomic_write_bytes(out, data)
    return out


def _process(job: tuple[dict, dict]) -> tuple[str, dict, bytes, dict]:
    rec, cfg = job
    a = hz.analyse_image(rec)
    rec = {**rec, **a}
    hz.finalize_objects(rec)
    rec["scale"], rec["scale_method"] = hz.scale_for(rec, float(cfg["target_fov_px"]), None)
    rec["crop"] = list(hz.crop_box(rec))
    rid, meta, data = encode_one((rec, cfg))
    return rid, meta, data, rec


def ingest(out_dir: Path, cfg: dict, scratch: Path, deadline: Deadline | None, workers: int = 4,
           chunk: int = 48) -> str:
    """Resumable: members.json, records.jsonl, then shards/chunks like build_cache. Returns done|partial."""
    scfg = cfg["data"]["external"]["sudan"]
    url = scfg["url"]
    out_dir.mkdir(parents=True, exist_ok=True)
    mpath = out_dir / "members.json"
    if not mpath.exists():
        members = list_members(url)
        atomic_write_json(mpath, [asdict(m) for m in members])
    members = [Member(**m) for m in read_json(mpath)]
    rpath = out_dir / "records.jsonl"
    if not rpath.exists():
        issues: list = []
        recs = build_records(url, members, issues)
        write_jsonl(rpath, recs)
        atomic_write_json(out_dir / "issues.json", {"n": len(issues), "issues": issues[:2000]})
    recs = sorted(read_jsonl(rpath), key=lambda r: r["id"])
    if scfg.get("max_images"):
        recs = recs[: int(scfg["max_images"])]
    cache = out_dir / "cache"
    (cache / "shards").mkdir(parents=True, exist_ok=True)
    (cache / "chunks").mkdir(parents=True, exist_ok=True)
    chunks = [recs[i : i + chunk] for i in range(0, len(recs), chunk)]
    ccfg = {"jpeg_quality": cfg["data"].get("jpeg_quality", 90), "target_fov_px": cfg["data"]["target_fov_px"]}
    hb = Heartbeat(45, "sudan")
    tmp = scratch / "sudan_tmp"
    with ProcessPoolExecutor(max_workers=workers) as pool, ThreadPoolExecutor(max_workers=8) as tpool:
        for ci, recs_c in enumerate(chunks):
            marker = cache / "chunks" / f"chunk_{ci:05d}.jsonl"
            if marker.exists():
                continue
            if deadline is not None and deadline.expired(margin_s=900):
                log("sudan: deadline reached; partial (resumable)")
                return "partial"
            tmp.mkdir(parents=True, exist_ok=True)
            jobs = [(url, r["remote"], str(tmp / (r["id"].replace("/", "__") + ".png"))) for r in recs_c]
            local = list(tpool.map(_download, jobs))
            work = [({**r, "path": p}, ccfg) for r, p in zip(recs_c, local)]
            results = list(pool.map(_process, work))
            blob, off, rows = bytearray(), 0, []
            shard = f"shard_{ci:05d}.bin"
            for _rid, meta, data, full in results:
                row = {**full, "path": full["rel"]}
                row["cache"] = {"shard": shard, "off": off, "len": len(data), **{k: meta[k] for k in
                                ("w", "h", "sx", "sy", "x0", "y0")}}
                row["fov_c"], row["objs_c"] = meta["fov_c"], meta["objs_c"]
                blob += data
                off += len(data)
                rows.append(row)
            atomic_write_bytes(cache / "shards" / shard, bytes(blob))
            write_jsonl(marker, rows)
            shutil.rmtree(tmp, ignore_errors=True)
            hb.beat(lambda ci=ci: f"{min((ci + 1) * chunk, len(recs))}/{len(recs)} Sudan images cached")
    rows = []
    for ci in range(len(chunks)):
        rows.extend(read_jsonl(cache / "chunks" / f"chunk_{ci:05d}.jsonl"))
    write_jsonl(cache / "index.jsonl", rows)
    atomic_write_json(cache / "manifest.json", {"n_images": len(rows), "bytes": sum(r["cache"]["len"] for r in rows),
                                                "source": url, "cfg": ccfg})
    by_patient: dict = {}
    for r in rows:
        by_patient.setdefault(r["patient"], set()).add(r.get("slide_label"))
    pos = sum(1 for v in by_patient.values() if 1 in v)
    log(f"sudan: cached {len(rows)} images, {len(by_patient)} patients ({pos} positive, "
        f"{len(by_patient) - pos} negative)")
    return "done"
