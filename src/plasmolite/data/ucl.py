"""UCL thick blood films (Manescu et al. 2020, doi:10.5522/04/12173568.v1): external, evaluation-only source.

Licence CC BY-NC-SA 4.0 (non-commercial): used to evaluate frozen models only; never to train, tune or calibrate, and
nothing derived from it is released permissively. Giemsa thick films imaged with an Olympus BX63 (100x/1.4 NA) and a
PCO Edge 5.5c colour camera; extended-depth-of-field fields of 2,560 x 2,160 px (166 x 142 um). A microscope camera,
not a phone: there is no eyepiece circle, so the cache scale is fixed by a fixed white-cell size rule.

Two parts:
1. Diagnosed samples: two tar.gz archives (153.9 + 127.9 GB) with one folder per sample (100 fields, FieldPos100-199,
   plus the authors' model output `predicted_simple_*.json`, which is ignored). They are streamed once from the
   repository (GET requests only; the storage rejects HEAD) through a prefetching reader that reconnects with Range
   requests and checks the archive MD5 against the repository's. Fields whose FieldPos number is divisible by
   `keep_every` are kept. Reference: the per-sample manual count in `tbf_samples_parasite_count.csv` (positive = parasite
   count > 0; counted at the microscope, not on these images), stored as `unit_counts` on every field of the sample.
   Sample ids are not patient ids: `patient` is the sample, `group` the sample id without a repeat suffix (r1, r2, ...).
2. Annotated fields (`FASTMAL_THICK_FILMS.zip`, read member by member with range requests): parasite and WBC boxes
   (x, y = top-left corner, checked on the images) for object-level AP; IGNORE and crowd boxes are kept as regions in
   which detections are neither true nor false positives (`ignore_c`); background regions are ordinary background.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import queue
import re
import shutil
import statistics
import struct
import tarfile
import threading
import time
import urllib.request
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from plasmolite.data import harmonize as hz
from plasmolite.data.cache import CLS_PARASITE, CLS_WBC, SHAPE_BOX, SPECIES_UNKNOWN, encode_one, make_record
from plasmolite.data.sources import USER_AGENT, Member, _parse_central_directory, http_range, read_member
from plasmolite.utils import atomic_write_bytes, atomic_write_json, log, read_json, read_jsonl, stable_hash, write_jsonl

SITE, SITE_ANN = "UCL", "UCL-ANN"
FIELD_RE = re.compile(r"^FieldPos(\d+)_EDOF_RGB\.tiff$")
SAMPLE_RE = re.compile(r"^\d{6}-\d{1,2}(r\d+)?$")
BOX_TYPES = {"FASTMAL:PARASITE": CLS_PARASITE, "FASTMAL:WHITE_CELL": CLS_WBC}
BACKGROUND_TYPES = ("FASTMAL:BACKGROUND",)


# --------------------------------------------------------------------------------------------------- labels
def base_id(sample: str) -> str:
    """Sample id without a repeat suffix: '271217-01r2' -> '271217-01' (repeats resample together)."""
    return re.sub(r"r\d+$", "", sample)


def parse_counts_csv(text: str) -> dict[str, dict]:
    """{sample: {"label": 0|1, "parasite": int, "wbc": int, "base": str}} from tbf_samples_parasite_count.csv."""
    out: dict[str, dict] = {}
    for row in csv.DictReader(io.StringIO(text)):
        r = {(k or "").strip().lower(): (v or "").strip() for k, v in row.items()}
        sid = r.get("sample-id", "")
        if not sid:
            continue
        if sid in out:
            raise ValueError(f"duplicate sample id {sid} in the count file")
        par, wbc = int(float(r["parasite count"])), int(float(r["wbc count"]))
        if par < 0 or wbc < 0:
            raise ValueError(f"negative count for {sid}")
        out[sid] = {"label": int(par > 0), "parasite": par, "wbc": wbc, "base": base_id(sid)}
    return out


def keep_field(name: str, keep_every: int) -> int | None:
    """FieldPos number if this member is a field to keep (number divisible by keep_every), else None."""
    m = FIELD_RE.match(name)
    if not m:
        return None
    n = int(m.group(1))
    return n if n % int(keep_every) == 0 else None


def sample_record(sample: str, field_pos: int, member: str, info: dict, archive: str) -> dict:
    return make_record(
        id=f"ucl/{sample}/FieldPos{field_pos:03d}", source="ucl", site=SITE, patient=f"ucl:{sample}",
        group=f"ucl:{info['base']}", group_kind="sample_base_id", species=None, slide_label=info["label"],
        annotated=False, ann_classes=[], path="", rel=member, label_frame="raw", coord_mode="abs", objs=[],
        unit_counts={"parasite": info["parasite"], "wbc": info["wbc"]}, counts=None, field_label=None,
        archive=archive, field_pos=field_pos, sample=sample)


def annotated_objects(rois: list[dict]) -> tuple[list[list], list[list], Counter]:
    """FASTMAL rectangles -> objects [cls, cx, cy, d, SHAPE_BOX, species] and ignore regions [x0, y0, x1, y1, type].

    x, y are the top-left corner (verified by drawing WBC boxes on the images: centred nuclei only with this reading).
    Unknown types are kept as ignore regions (conservative) and counted."""
    objs, ignore, seen = [], [], Counter()
    for r in rois:
        t = r.get("type", "")
        seen[t] += 1
        if r.get("shape", "rectangle") != "rectangle":
            seen["non_rectangle:" + str(r.get("shape"))] += 1
        x, y, w, h = float(r["x"]), float(r["y"]), float(r["width"]), float(r["height"])
        if t in BOX_TYPES:
            objs.append([BOX_TYPES[t], x + w / 2, y + h / 2, (w + h) / 2, SHAPE_BOX, SPECIES_UNKNOWN])
        elif t in BACKGROUND_TYPES:
            continue
        else:
            ignore.append([x, y, x + w, y + h, t])
    return objs, ignore, seen


def wbc_median_px(ann: dict[str, dict]) -> float:
    """Median WBC box size (w + h)/2 over every annotated slide (the scale rule fixed before evaluation)."""
    sizes = [(float(r["width"]) + float(r["height"])) / 2 for d in ann.values() for im in d["rois"]
             for r in im["roi"] if r.get("type") == "FASTMAL:WHITE_CELL"]
    if not sizes:
        raise ValueError("no WBC boxes in the annotated set")
    return float(statistics.median(sizes))


# --------------------------------------------------------------------------------------------------- HTTP stream
def http_open_at(url: str, pos: int, timeout: float = 120.0):
    """GET from byte `pos` (Range for pos > 0); a server that ignores the Range is an error, never silently re-read."""
    headers = {"User-Agent": USER_AGENT}
    if pos:
        headers["Range"] = f"bytes={pos}-"
    resp = urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=timeout)
    if pos:
        cr = resp.headers.get("Content-Range", "") or ""
        if resp.status != 206 or not cr.startswith(f"bytes {pos}-"):
            resp.close()
            raise OSError(f"range request ignored (HTTP {resp.status}, Content-Range {cr!r})")
    return resp


class PrefetchStream(io.RawIOBase):
    """Read-only stream of a remote file: a background thread downloads ahead, hashes (MD5) and reconnects.

    `opener(pos)` returns a file-like object positioned at byte `pos` (tests inject a local one)."""

    def __init__(self, opener, size: int, chunk: int = 4 << 20, depth: int = 16, retries: int = 30,
                 backoff_s: float = 5.0) -> None:
        super().__init__()
        self.opener, self.size, self.chunk, self.retries, self.backoff_s = opener, int(size), chunk, retries, backoff_s
        self.q: queue.Queue = queue.Queue(maxsize=depth)
        self.md5 = hashlib.md5()
        self.pos = 0  # bytes downloaded (hashed) so far
        self.reconnects = 0
        self._stop = threading.Event()
        self._cur, self._off, self._eof = b"", 0, False
        self._t = threading.Thread(target=self._run, daemon=True)
        self._t.start()

    def _put(self, item) -> bool:
        while not self._stop.is_set():
            try:
                self.q.put(item, timeout=1.0)
                return True
            except queue.Full:
                continue
        return False

    def _run(self) -> None:
        failures = 0
        while self.pos < self.size and not self._stop.is_set():
            resp = None
            try:
                resp = self.opener(self.pos)
                while not self._stop.is_set():
                    b = resp.read(self.chunk)
                    if not b:
                        break
                    if self.pos + len(b) > self.size:
                        raise OSError(f"server sent more than the expected {self.size} bytes")
                    self.md5.update(b)
                    self.pos += len(b)
                    failures = 0
                    if not self._put(b):
                        return
                if self.pos < self.size and not self._stop.is_set():
                    raise OSError(f"connection ended at byte {self.pos} of {self.size}")
            except Exception as exc:  # noqa: BLE001 - reconnect from the current byte
                failures += 1
                self.reconnects += 1
                if failures > self.retries:
                    self._put(OSError(f"download failed after {failures - 1} retries at byte {self.pos}: {exc}"))
                    return
                time.sleep(min(120.0, self.backoff_s * failures))
            finally:
                if resp is not None:
                    try:
                        resp.close()
                    except Exception:  # noqa: BLE001
                        pass
        self._put(None)

    def readable(self) -> bool:
        return True

    def read(self, n: int = -1) -> bytes:
        if self._eof:
            return b""
        while self._off >= len(self._cur):
            item = self.q.get()
            if item is None:
                self._eof = True
                return b""
            if isinstance(item, Exception):
                raise item
            self._cur, self._off = item, 0
        if n is None or n < 0:
            n = len(self._cur) - self._off
        out = self._cur[self._off : self._off + n]
        self._off += len(out)
        return bytes(out)

    def readinto(self, b) -> int:
        data = self.read(len(b))
        b[: len(data)] = data
        return len(data)

    def drain(self) -> int:
        """Read to the end (bytes after the tar end-of-archive still count for the MD5). Returns bytes drained."""
        n = 0
        while True:
            b = self.read(1 << 20)
            if not b:
                return n
            n += len(b)

    def close(self) -> None:
        self._stop.set()
        super().close()


# --------------------------------------------------------------------------------------------------- shards
class ShardWriter:
    """Accumulate encoded fields; commit a shard and then its chunk marker every `chunk` fields (resumable)."""

    def __init__(self, cache: Path, prefix: str, chunk: int, start_index: int) -> None:
        self.cache, self.prefix, self.chunk, self.ci = cache, prefix, chunk, start_index
        self.rows: list[dict] = []
        self.blob = bytearray()

    def add(self, row: dict, data: bytes) -> None:
        shard = f"shard_{self.prefix}_{self.ci:05d}.bin"
        row["cache"] = {**row["cache"], "shard": shard, "off": len(self.blob), "len": len(data)}
        self.blob += data
        self.rows.append(row)
        if len(self.rows) >= self.chunk:
            self.flush()

    def flush(self) -> None:
        if not self.rows:
            return
        atomic_write_bytes(self.cache / "shards" / f"shard_{self.prefix}_{self.ci:05d}.bin", bytes(self.blob))
        write_jsonl(self.cache / "chunks" / f"chunk_{self.prefix}_{self.ci:05d}.jsonl", self.rows)
        self.ci += 1
        self.rows, self.blob = [], bytearray()


def committed(cache: Path, prefix: str) -> tuple[set[str], int]:
    """Ids already committed for this prefix, and the next free chunk index."""
    ids, n = set(), 0
    for p in sorted((cache / "chunks").glob(f"chunk_{prefix}_*.jsonl")):
        n = max(n, int(p.stem.rsplit("_", 1)[1]) + 1)
        ids.update(r["id"] for r in read_jsonl(p))
    return ids, n


def encode_field(rec: dict, tiff_path: Path, ccfg: dict, scale: float) -> tuple[dict, bytes]:
    """Header, full-frame crop, fixed scale, shared encoder (identical resampling and JPEG settings to every source)."""
    rec = {**rec, "path": str(tiff_path)}
    rec.update(hz.read_header(tiff_path))
    rec["frame"], rec["frame_info"] = "raw", {"reason": "camera_full_frame"}
    rec["fov"] = {"ok": False, "reason": "camera_full_frame"}
    hz.finalize_objects(rec)
    rec["scale"], rec["scale_method"] = float(scale), "wbc_size_rule"
    rec["crop"] = list(hz.crop_box(rec))
    _rid, meta, data = encode_one((rec, ccfg))
    row = {**rec, "path": rec["rel"]}
    row["cache"] = {k: meta[k] for k in ("w", "h", "sx", "sy", "x0", "y0")}
    row["fov_c"], row["objs_c"] = meta["fov_c"], meta["objs_c"]
    if rec.get("ignore_raw"):
        x0, y0, sx, sy = meta["x0"], meta["y0"], meta["sx"], meta["sy"]
        row["ignore_c"] = [[(a - x0) * sx, (b - y0) * sy, (c - x0) * sx, (d - y0) * sy, t]
                           for a, b, c, d, t in rec["ignore_raw"]]
    return row, data


# --------------------------------------------------------------------------------------------------- archives
def stream_archive(job: dict) -> dict:
    """Stream one tar.gz archive; keep, encode and commit the selected fields (one thread per archive).

    job: {ai, url, size, md5, name, samples, out_dir, scratch, ccfg, scale, keep_every, chunk, deadline_ts, margin_s,
          max_samples, opener (optional, tests)}"""
    cache = Path(job["out_dir"]) / "cache"
    prefix = f"a{job['ai']}"
    done_ids, next_ci = committed(cache, prefix)
    writer = ShardWriter(cache, prefix, int(job["chunk"]), next_ci)
    tmp = Path(job["scratch"]) / f"ucl_tmp_{prefix}"
    tmp.mkdir(parents=True, exist_ok=True)
    samples: dict = job["samples"]
    opener = job.get("opener") or (lambda pos, u=job["url"]: http_open_at(u, pos))
    stream = PrefetchStream(opener, job["size"])
    st = Counter()
    issues: list[dict] = []
    seen_samples: dict[str, int] = {}
    t0, last = time.time(), 0.0
    status = "done"
    try:
        deadline_ts = float(job["deadline_ts"]) - float(job.get("margin_s", 900)) if job.get("deadline_ts") else None
        n_labelled = 0
        with tarfile.open(fileobj=stream, mode="r|gz", bufsize=8 << 20) as tf:
            for m in tf:
                if deadline_ts is not None and time.time() > deadline_ts:
                    status = "partial"
                    break
                st["members"] += 1
                if not m.isfile():
                    continue
                parts = m.name.split("/")
                fname, sample = parts[-1], (parts[-2] if len(parts) >= 2 else "")
                if fname.startswith("predicted_simple_"):
                    st["authors_predictions_ignored"] += 1
                    continue
                if not FIELD_RE.match(fname):
                    st["other_files"] += 1
                    issues.append({"item": m.name, "reason": "unexpected member"})
                    continue
                if sample not in samples:
                    if sample not in seen_samples:
                        issues.append({"item": sample, "reason": "sample folder without a row in the count file"})
                    seen_samples[sample] = seen_samples.get(sample, 0) + 1
                    st["fields_without_label"] += 1
                    continue
                if sample not in seen_samples:
                    if job.get("max_samples") and n_labelled >= int(job["max_samples"]):  # tests and smoke runs only
                        continue
                    n_labelled += 1
                seen_samples[sample] = seen_samples.get(sample, 0) + 1
                st["fields_seen"] += 1
                pos = keep_field(fname, int(job["keep_every"]))
                if pos is None:
                    continue
                rec = sample_record(sample, pos, m.name, samples[sample], job["name"])
                if rec["id"] in done_ids:
                    st["fields_already_cached"] += 1
                    continue
                fh = tf.extractfile(m)
                data = fh.read() if fh is not None else b""
                if len(data) != m.size:
                    raise OSError(f"short member {m.name}: {len(data)} of {m.size} bytes")
                path = tmp / f"{sample}__{fname}"
                path.write_bytes(data)
                try:
                    row, jpg = encode_field(rec, path, job["ccfg"], job["scale"])
                finally:
                    path.unlink(missing_ok=True)
                writer.add(row, jpg)
                done_ids.add(rec["id"])
                st["fields_kept"] += 1
                now = time.time()
                if now - last > 60:
                    last = now
                    mb = stream.pos / 1e6
                    log(f"ucl[{job['name']}]: {mb / 1e3:.1f}/{job['size'] / 1e9:.1f} GB "
                        f"({mb / max(now - t0, 1e-6):.1f} MB/s, {stream.reconnects} reconnects), "
                        f"{n_labelled} samples, {st['fields_kept']} fields kept")
        writer.flush()
        if status == "done":
            stream.drain()
            if stream.pos != int(job["size"]):
                raise OSError(f"downloaded {stream.pos} bytes, expected {job['size']}")
            got = stream.md5.hexdigest()
            if job.get("md5") and got != job["md5"]:
                raise ValueError(f"MD5 mismatch for {job['name']}: {got} != {job['md5']}")
            st["md5_ok"] = 1
    finally:
        writer.flush()
        stream.close()
        shutil.rmtree(tmp, ignore_errors=True)
    return {"status": status, "name": job["name"], "md5": stream.md5.hexdigest() if status == "done" else None,
            "bytes": stream.pos, "reconnects": stream.reconnects, "seconds": round(time.time() - t0, 1),
            "counts": dict(st), "fields_seen_per_sample": {s: n for s, n in seen_samples.items() if s in samples},
            "issues": issues[:500]}


# --------------------------------------------------------------------------------------------------- annotated zip
def zip_members(url: str, size: int, fetch=http_range) -> list[Member]:
    """Central directory of a remote ZIP whose size is known (GET range requests only)."""
    tail_len = min(size, 1 << 16)
    tail = fetch(url, size - tail_len, size - 1)
    i = tail.rfind(b"PK\x05\x06")
    if i < 0:
        raise ValueError("end of central directory not found")
    cd_size, cd_off = struct.unpack("<II", tail[i + 12 : i + 20])
    if cd_off == 0xFFFFFFFF or cd_size == 0xFFFFFFFF:
        raise ValueError("ZIP64 central directory not supported here")
    return _parse_central_directory(fetch(url, cd_off, cd_off + cd_size - 1))


def load_annotations(url: str, members: list[Member], read=read_member) -> dict[str, dict]:
    """{slide: annotation json} for every <slide>/<slide>.json member."""
    out = {}
    for m in members:
        parts = m.name.split("/")
        if m.name.endswith(".json") and len(parts) >= 2 and parts[-1] == f"{parts[-2]}.json":
            out[parts[-2]] = json.loads(read(url, m))
    return out


def annotated_records(ann: dict[str, dict], members: list[Member]) -> tuple[list[tuple[dict, Member]], dict]:
    by_name = {m.name: m for m in members}
    recs, st = [], Counter()
    for slide, d in sorted(ann.items()):
        for im in d["rois"]:
            mname = next((n for n in (f"FASTMAL_THICK_FILMS/{slide}/{im['image_name']}", f"{slide}/{im['image_name']}")
                          if n in by_name), None)
            if mname is None:
                st["annotation_without_image"] += 1
                continue
            objs, ignore, seen = annotated_objects(im["roi"])
            st.update({f"box:{k}": v for k, v in seen.items()})
            stem = Path(im["image_name"]).stem.replace("_EDOF_RGB", "")
            rec = make_record(
                id=f"ucl_ann/{slide}/{stem}", source="ucl_ann", site=SITE_ANN, patient=None, group=f"ucl_ann:{slide}",
                group_kind="slide", species=None, slide_label=None, annotated=True, ann_classes=["parasite", "wbc"],
                path="", rel=mname, label_frame="raw", coord_mode="abs", objs=objs, ignore_raw=ignore,
                unit_counts=None, counts=None, field_label=None, slide=slide)
            recs.append((rec, by_name[mname]))
    return recs, dict(st)


# --------------------------------------------------------------------------------------------------- driver
def _fetch_small(url: str, size: int, md5: str | None, fetch=http_range) -> bytes:
    data = fetch(url, 0, size - 1)
    if len(data) != size:
        raise OSError(f"{url}: got {len(data)} bytes, expected {size}")
    got = hashlib.md5(data).hexdigest()
    if md5 and got != md5:
        raise ValueError(f"MD5 mismatch for {url}: {got} != {md5}")
    return data


def ingest(out_dir: Path, cfg: dict, scratch: Path, deadline, workers: int = 2, chunk: int = 48,
           fetch=http_range, read=read_member, openers: dict | None = None) -> str | tuple[str, dict]:
    """Resumable ingest into <out_dir>/cache (shards + index), plus samples.json, issues.json, manifest.json.

    `fetch`, `read` and `openers` ({archive index: opener}) are injected by the tests (no network)."""
    ucfg = cfg["data"]["external"]["ucl"]
    out_dir, scratch = Path(out_dir), Path(scratch)
    cache = out_dir / "cache"
    (cache / "shards").mkdir(parents=True, exist_ok=True)
    (cache / "chunks").mkdir(parents=True, exist_ok=True)
    ccfg = {"jpeg_quality": cfg["data"].get("jpeg_quality", 90), "target_fov_px": cfg["data"]["target_fov_px"]}
    scale = float(ucfg["scale"])
    # 1. reference counts
    c = ucfg["csv"]
    samples = parse_counts_csv(_fetch_small(c["url"], int(c["size"]), c.get("md5"), fetch).decode("utf-8-sig"))
    bad = [s for s in samples if not SAMPLE_RE.match(s)]
    atomic_write_json(out_dir / "samples.json", {"n": len(samples), "irregular_ids": bad, "samples": samples})
    # 2. annotated subset: annotations, the scale check, fields
    a = ucfg["annotated"]
    members = zip_members(a["url"], int(a["size"]), fetch)
    ann = load_annotations(a["url"], members, read)
    med = wbc_median_px(ann)
    if abs(med - float(ucfg["wbc_median_px"])) > 0.01:
        raise ValueError(f"WBC box median {med} differs from the configured {ucfg['wbc_median_px']}")
    ann_recs, ann_stats = annotated_records(ann, members)
    done_ids, next_ci = committed(cache, "ann")
    writer = ShardWriter(cache, "ann", chunk, next_ci)
    tmp = scratch / "ucl_tmp_ann"
    tmp.mkdir(parents=True, exist_ok=True)
    for rec, mem in ann_recs:
        if rec["id"] in done_ids:
            continue
        path = tmp / Path(mem.name).name
        path.write_bytes(read(a["url"], mem))
        try:
            row, jpg = encode_field(rec, path, ccfg, scale)
        finally:
            path.unlink(missing_ok=True)
        writer.add(row, jpg)
    writer.flush()
    shutil.rmtree(tmp, ignore_errors=True)
    log(f"ucl: annotated subset cached ({len(ann_recs)} fields from {len(ann)} slides; WBC box median {med:.1f} px)")
    # 3. diagnosed samples: both archives in parallel processes
    jobs = []
    for ai, arc in enumerate(ucfg["archives"]):
        job = {"ai": ai, "url": arc["url"], "size": int(arc["size"]), "md5": arc.get("md5"), "name": arc["name"],
               "samples": samples, "out_dir": str(out_dir), "scratch": str(scratch), "ccfg": ccfg, "scale": scale,
               "keep_every": int(ucfg["keep_every"]), "chunk": chunk, "margin_s": 900,
               "deadline_ts": (deadline.start + deadline.budget_s) if deadline is not None and deadline.budget_s
               else None, "max_samples": int(ucfg.get("max_samples") or 0)}
        if openers and ai in openers:
            job["opener"] = openers[ai]
        jobs.append(job)
    if workers <= 1:
        results = [stream_archive(j) for j in jobs]
    else:  # threads, not processes: downloading, zlib, MD5 and PIL release the GIL, and nothing forks the notebook
        with ThreadPoolExecutor(max_workers=min(workers, len(jobs))) as pool:
            results = list(pool.map(stream_archive, jobs))
    prev = read_json(out_dir / "archives.json", default={}) or {}
    for r in results:
        if r["status"] == "done" or r["name"] not in prev:
            prev[r["name"]] = r
    atomic_write_json(out_dir / "archives.json", prev)
    if any(r["status"] != "done" for r in results):
        log("ucl: deadline reached before both archives were streamed; partial (resumable, the stream restarts)")
        return "partial", {"archives": {r["name"]: r["status"] for r in results}}
    return finalize(out_dir, samples, ann_stats, results, ucfg, ccfg, med)


def finalize(out_dir: Path, samples: dict, ann_stats: dict, results: list[dict], ucfg: dict, ccfg: dict,
             wbc_med: float) -> tuple[str, dict]:
    cache = out_dir / "cache"
    rows, seen, dups = [], set(), []
    for p in sorted((cache / "chunks").glob("chunk_*.jsonl")):  # a0 < a1 < ann: the first archive wins a duplicate
        for r in read_jsonl(p):
            if r["id"] in seen:
                dups.append(r["id"])
                continue
            seen.add(r["id"])
            rows.append(r)
    if dups:
        log(f"ucl: WARNING {len(dups)} field ids appear in both archives; the first archive's copy is kept")
    rows.sort(key=lambda r: r["id"])
    write_jsonl(cache / "index.jsonl", rows)
    per_sample = Counter(r["sample"] for r in rows if r["source"] == "ucl")
    missing = sorted(s for s in samples if s not in per_sample)
    pos = sum(1 for s in per_sample if samples[s]["label"] == 1)
    manifest = {
        "source": "UCL thick films, Manescu et al. 2020, doi:10.5522/04/12173568.v1 (CC BY-NC-SA 4.0; evaluation only)",
        "n_images": len(rows), "n_sample_fields": sum(per_sample.values()),
        "n_annotated_fields": sum(1 for r in rows if r["source"] == "ucl_ann"),
        "n_samples": len(per_sample), "n_positive": pos, "n_negative": len(per_sample) - pos,
        "n_clusters": len({samples[s]["base"] for s in per_sample}),
        "fields_per_sample": dict(Counter(per_sample.values())), "samples_without_fields": missing,
        "archives": {r["name"]: {"md5_ok": bool(r["counts"].get("md5_ok")), "md5": r["md5"], "bytes": r["bytes"],
                                 "reconnects": r["reconnects"], "seconds": r["seconds"], "counts": r["counts"]}
                     for r in results},
        "duplicate_ids": dups[:100], "n_duplicate_ids": len(dups),
        "fields_seen_per_sample": dict(Counter(n for r in results for n in r["fields_seen_per_sample"].values())),
        "annotated": ann_stats, "wbc_box_median_px": wbc_med, "scale": float(ucfg["scale"]),
        "keep_every": int(ucfg["keep_every"]), "cfg": ccfg, "bytes": sum(r["cache"]["len"] for r in rows),
        "index_hash": stable_hash([[r["id"], r["cache"]["len"], r["objs_c"]] for r in rows]),
    }
    atomic_write_json(cache / "manifest.json", manifest)
    issues = [i for r in results for i in r["issues"]]
    atomic_write_json(out_dir / "issues.json", {"n": len(issues), "by_reason": dict(Counter(i["reason"] for i in issues)),
                                                "issues": issues[:2000]})
    md5_ok = ", ".join(f"{k}: {v['md5_ok']}" for k, v in manifest["archives"].items())  # Python 3.10-safe quoting
    log(f"ucl: cached {len(rows)} fields; {len(per_sample)} samples ({pos} positive, {len(per_sample) - pos} negative), "
        f"{len(missing)} samples of the count file without fields; MD5 {md5_ok}")
    return "done", {k: manifest[k] for k in ("n_images", "n_samples", "n_positive", "n_negative",
                                             "n_annotated_fields")}
