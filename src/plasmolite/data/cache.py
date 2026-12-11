"""The record format shared by all datasets, and the sharded image cache."""

from __future__ import annotations

import io
import math
import mmap
import os
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from plasmolite import CLASSES, SPECIES
from plasmolite.utils import (
    Deadline,
    Heartbeat,
    atomic_write_bytes,
    atomic_write_json,
    log,
    read_json,
    read_jsonl,
    stable_hash,
    write_jsonl,
)

# ======================================================================
# Unified record schema shared by every dataset adapter.
#
# A record is a plain JSON-serialisable dict (one per field image) so that the index can be stored as JSON lines,
# inspected by hand, hashed, and read on Kaggle without extra dependencies.
#
# Required keys (set by adapters):
#     id            unique image id, "<source>/<group-ish>/<stem>"
#     source        nlm_pf | nlm_pv | nlm_u | lacuna_ug | lacuna_gh | synthetic
#     site          BD | UG | GH | SYN   (country/site used for leave-one-site-out)
#     patient       patient id or None (only NLM has real patient ids)
#     group         leakage group used for splitting (patient, or inferred session); never None
#     group_kind    "patient" | "device_day" | "synthetic"
#     species       "Pf" | "Pv" | None
#     slide_label   1 positive patient/slide, 0 negative, None unknown
#     annotated     True if the image has an annotation file / label rows
#     ann_classes   classes exhaustively annotated in this image (others are unknown -> loss masked)
#     path          absolute path of the raw image at build time
#     rel           path relative to the dataset root (portable)
#     label_frame   "raw" | "display" | "auto" (EXIF frame the labels were drawn in; "auto" = decide from pixels)
#     coord_mode    "abs" | "norm"   (YOLO-normalised labels are "norm")
#     objs          list of [cls, x, y, d, shape, species] in label-frame coordinates
#                     cls: 0 parasite, 1 wbc; d: diameter in px (or -1 unknown); shape: 0 circle, 1 point, 2 box;
#                     species: 0 Pf, 1 Pv, -1 unknown
# Keys added by harmonisation/caching: raw_w, raw_h, orientation, make, model, datetime, frame, fov, cache, objs_c.
# ======================================================================

CLS_PARASITE = 0
CLS_WBC = 1
SHAPE_CIRCLE, SHAPE_POINT, SHAPE_BOX = 0, 1, 2
SPECIES_UNKNOWN = -1

SITES = ("BD", "UG", "GH")
REQUIRED_KEYS = (
    "id",
    "source",
    "site",
    "patient",
    "group",
    "group_kind",
    "species",
    "slide_label",
    "annotated",
    "ann_classes",
    "path",
    "rel",
    "label_frame",
    "coord_mode",
    "objs",
)


def species_index(name: str | None) -> int:
    return SPECIES.index(name) if name in SPECIES else SPECIES_UNKNOWN


def make_record(**kw: Any) -> dict:
    rec = {k: kw.get(k) for k in REQUIRED_KEYS}
    rec.update({k: v for k, v in kw.items() if k not in rec})
    validate_record(rec)
    return rec


def validate_record(rec: dict) -> None:
    missing = [k for k in REQUIRED_KEYS if k not in rec]
    if missing:
        raise ValueError(f"record {rec.get('id')} missing keys {missing}")
    if not rec["group"]:
        raise ValueError(f"record {rec['id']} has an empty leakage group")
    for c in rec["ann_classes"]:
        if c not in CLASSES:
            raise ValueError(f"record {rec['id']} has unknown class {c}")
    for o in rec["objs"]:
        if len(o) != 6 or int(o[0]) not in (CLS_PARASITE, CLS_WBC):
            raise ValueError(f"record {rec['id']} has malformed object {o}")
    if rec["coord_mode"] not in ("abs", "norm"):
        raise ValueError(f"record {rec['id']} bad coord_mode {rec['coord_mode']}")
    if rec["label_frame"] not in ("raw", "display", "auto"):
        raise ValueError(f"record {rec['id']} bad label_frame {rec['label_frame']}")


def class_mask(rec: dict) -> list[int]:
    """1 for classes exhaustively annotated in this image, else 0 (used to mask the loss)."""
    return [1 if c in rec["ann_classes"] else 0 for c in CLASSES]


# ======================================================================
# Shard cache of harmonised field images (FOV-cropped, scale-normalised JPEGs).
#
# Layout of `cache_dir`:
#     shards/shard_00012.bin     concatenated JPEG bytes of chunk 12
#     chunks/chunk_00012.jsonl   the chunk's records with their `cache` entry (written last = commit marker)
#     index.jsonl                all records (written when every chunk is committed)
#     manifest.json              parameters + content hashes
#
# Resumable: committed chunks are never recomputed; a partially written shard is simply overwritten.
# Kaggle prefers a few large files over thousands of small ones, hence shards.
# ======================================================================

def _draft_factor(scale: float) -> int:
    """Largest JPEG DCT reduction (1, 2, 4, 8) that still decodes at or above the target resolution."""
    k = 1
    for cand in (2, 4, 8):
        if 1.0 / cand >= scale:
            k = cand
    return k


def encode_one(job: tuple[dict, dict]) -> tuple[str, dict, bytes]:
    """Crop the FOV box, resample to the normalised scale, map labels, and JPEG-encode. Top-level for pickling."""
    rec, cfg = job
    s = float(rec["scale"])
    x0, y0, x1, y1 = rec["crop"]
    tw, th = max(8, round((x1 - x0) * s)), max(8, round((y1 - y0) * s))
    with Image.open(rec["path"]) as im:
        w, h = im.size
        if im.format == "JPEG":
            k = _draft_factor(s)
            if k > 1:
                im.draft("RGB", (math.ceil(w / k), math.ceil(h / k)))
        im = im.convert("RGB")
        fx, fy = im.size[0] / w, im.size[1] / h
        box = (x0 * fx, y0 * fy, x1 * fx, y1 * fy)
        out = im.resize((tw, th), Image.Resampling.LANCZOS, box=box, reducing_gap=3.0)
    buf = io.BytesIO()
    out.save(buf, format="JPEG", quality=int(cfg.get("jpeg_quality", 90)), subsampling=cfg.get("jpeg_subsampling", 2))
    sx, sy = tw / (x1 - x0), th / (y1 - y0)
    objs_c = []
    for cls, x, y, d, shape, sp in rec.get("objs_raw", []):
        objs_c.append([cls, (x - x0) * sx, (y - y0) * sy, d * (sx + sy) / 2 if d > 0 else -1.0, shape, sp])
    fov = rec.get("fov") or {}
    fov_c = None
    if fov.get("ok"):
        fov_c = [(fov["cx"] - x0) * sx, (fov["cy"] - y0) * sy, fov["r"] * (sx + sy) / 2]
    meta = {"w": tw, "h": th, "sx": sx, "sy": sy, "x0": x0, "y0": y0, "fov_c": fov_c, "objs_c": objs_c}
    return rec["id"], meta, buf.getvalue()


def build_cache(
    recs: list[dict],
    cache_dir: str | Path,
    cfg: dict,
    deadline: Deadline | None = None,
    workers: int = 4,
    chunk_size: int = 256,
    progress: Callable[[str], None] | None = None,
) -> str:
    """Build (or resume) the shard cache. Returns "done" or "partial" (deadline hit)."""
    cache_dir = Path(cache_dir)
    (cache_dir / "shards").mkdir(parents=True, exist_ok=True)
    (cache_dir / "chunks").mkdir(parents=True, exist_ok=True)
    order = sorted(recs, key=lambda r: r["id"])
    chunks = [order[i : i + chunk_size] for i in range(0, len(order), chunk_size)]
    hb = Heartbeat(45, "cache")
    done = 0
    pool = ProcessPoolExecutor(max_workers=workers) if workers > 1 else None
    try:
        for ci, chunk in enumerate(chunks):
            marker = cache_dir / "chunks" / f"chunk_{ci:05d}.jsonl"
            if marker.exists():
                done += len(chunk)
                continue
            if deadline is not None and deadline.expired(margin_s=float(cfg.get("deadline_margin_s", 600))):
                log(f"cache: deadline reached after {ci}/{len(chunks)} chunks; stopping (resumable)")
                return "partial"
            jobs = [(r, cfg) for r in chunk]
            results = list(pool.map(encode_one, jobs, chunksize=4)) if pool else [encode_one(j) for j in jobs]
            shard_name = f"shard_{ci:05d}.bin"
            blob, off, rows = bytearray(), 0, []
            by_id = {r["id"]: r for r in chunk}
            for rid, meta, data in results:
                rec = dict(by_id[rid])
                rec["cache"] = {"shard": shard_name, "off": off, "len": len(data), **{k: meta[k] for k in
                                ("w", "h", "sx", "sy", "x0", "y0")}}
                rec["fov_c"] = meta["fov_c"]
                rec["objs_c"] = meta["objs_c"]
                blob += data
                off += len(data)
                rows.append(rec)
            atomic_write_bytes(cache_dir / "shards" / shard_name, bytes(blob))
            write_jsonl(marker, rows)  # commit marker written after the shard
            done += len(chunk)
            hb.beat(lambda done=done, ci=ci: f"{done}/{len(order)} images cached ({ci + 1}/{len(chunks)} chunks)")
            if progress:
                progress(f"{done}/{len(order)}")
    finally:
        if pool:
            pool.shutdown()
    rows = []
    for ci in range(len(chunks)):
        rows.extend(read_jsonl(cache_dir / "chunks" / f"chunk_{ci:05d}.jsonl"))
    write_jsonl(cache_dir / "index.jsonl", rows)
    total = sum(r["cache"]["len"] for r in rows)
    atomic_write_json(
        cache_dir / "manifest.json",
        {
            "n_images": len(rows),
            "bytes": total,
            "n_shards": len(chunks),
            "cfg": {k: v for k, v in cfg.items() if k != "deadline_margin_s"},
            "index_hash": stable_hash([[r["id"], r["cache"]["len"], r["objs_c"]] for r in rows]),
        },
    )
    log(f"cache: {len(rows)} images, {total / 1e9:.2f} GB in {len(chunks)} shards")
    return "done"


class CacheReader:
    """Random access to cached images. Safe to use from DataLoader workers (mmaps are opened per process)."""

    def __init__(self, cache_dir: str | Path, records: list[dict] | None = None) -> None:
        self.dir = Path(cache_dir)
        self.records = records if records is not None else list(read_jsonl(self.dir / "index.jsonl"))
        self.by_id = {r["id"]: i for i, r in enumerate(self.records)}
        self._maps: dict[str, mmap.mmap] = {}
        self._pid = os.getpid()
        self.manifest = read_json(self.dir / "manifest.json", default={})

    def __len__(self) -> int:
        return len(self.records)

    def __getstate__(self):
        st = dict(self.__dict__)
        st["_maps"] = {}
        return st

    def _map(self, shard: str) -> mmap.mmap:
        if os.getpid() != self._pid:
            self._maps, self._pid = {}, os.getpid()
        m = self._maps.get(shard)
        if m is None:
            with open(self.dir / "shards" / shard, "rb") as fh:
                m = mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ)
            self._maps[shard] = m
        return m

    def jpeg_bytes(self, rec: dict) -> bytes:
        c = rec["cache"]
        return self._map(c["shard"])[c["off"] : c["off"] + c["len"]]

    def image(self, rec: dict, reduce: int = 1) -> np.ndarray:
        """Decode to RGB uint8 HxWx3. reduce in {1,2,4,8} uses JPEG DCT scaling (fast half/quarter resolution)."""
        with Image.open(io.BytesIO(self.jpeg_bytes(rec))) as im:
            if reduce > 1:
                im.draft("RGB", (math.ceil(im.size[0] / reduce), math.ceil(im.size[1] / reduce)))
            return np.asarray(im.convert("RGB"))

    def close(self) -> None:
        for m in self._maps.values():
            m.close()
        self._maps = {}
