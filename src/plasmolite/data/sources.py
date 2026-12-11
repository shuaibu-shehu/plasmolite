"""Readers for the raw datasets, including members of remote ZIP archives read by HTTP range requests."""

from __future__ import annotations

import csv
import math
import struct
import time
import urllib.request
import zlib
from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from plasmolite.data.cache import (
    CLS_PARASITE,
    CLS_WBC,
    SHAPE_BOX,
    SHAPE_CIRCLE,
    SHAPE_POINT,
    SPECIES_UNKNOWN,
    make_record,
    species_index,
)

# ======================================================================
# Read individual members of a remote ZIP over HTTP range requests (no full download, stdlib only).
#
# Used to ingest the NLM Malaria Screener Sudan archive (~49 GB) on a Kaggle CPU kernel: only thick-smear members are
# fetched, decoded, harmonised and cached; the raw archive never touches disk. Supports ZIP64, stored and deflate.
# ======================================================================

USER_AGENT = "plasmolite-research-prototype/0.1 (+offline malaria microscopy research)"


def http_range(url: str, start: int, end: int, retries: int = 5, timeout: float = 120.0) -> bytes:
    """Bytes [start, end] inclusive, with exponential-backoff retries."""
    last: Exception | None = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"Range": f"bytes={start}-{end}", "User-Agent": USER_AGENT})
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                data = resp.read()
            if resp.status not in (200, 206):
                raise OSError(f"HTTP {resp.status}")
            if resp.status == 200 and start > 0:  # server ignored Range
                data = data[start : end + 1]
            return data
        except Exception as exc:  # noqa: BLE001
            last = exc
            time.sleep(min(60, 2**attempt))
    raise OSError(f"range request failed after {retries} attempts: {url} [{start}-{end}]: {last}")


def http_size(url: str) -> int:
    req = urllib.request.Request(url, method="HEAD", headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=60) as resp:
        return int(resp.headers["Content-Length"])


@dataclass
class Member:
    name: str
    comp_size: int
    size: int
    method: int
    crc: int
    local_offset: int


def _parse_central_directory(cd: bytes) -> list[Member]:
    out, p = [], 0
    while p + 46 <= len(cd) and cd[p : p + 4] == b"PK\x01\x02":
        (_, _, _, flags, method, _, _, crc, csize, usize, nlen, elen, clen, _, _, _, loff) = struct.unpack(
            "<IHHHHHHIIIHHHHHII", cd[p : p + 46]
        )
        name = cd[p + 46 : p + 46 + nlen].decode("utf-8" if flags & 0x800 else "cp437")
        extra = cd[p + 46 + nlen : p + 46 + nlen + elen]
        if 0xFFFFFFFF in (csize, usize, loff):
            q = 0
            while q + 4 <= len(extra):
                hid, hlen = struct.unpack("<HH", extra[q : q + 4])
                if hid == 0x0001:
                    vals, r = [], q + 4
                    for flag in (usize, csize, loff):
                        if flag == 0xFFFFFFFF:
                            vals.append(struct.unpack("<Q", extra[r : r + 8])[0])
                            r += 8
                        else:
                            vals.append(None)
                    usize = vals[0] if vals[0] is not None else usize
                    csize = vals[1] if vals[1] is not None else csize
                    loff = vals[2] if vals[2] is not None else loff
                    break
                q += 4 + hlen
        out.append(Member(name, csize, usize, method, crc, loff))
        p += 46 + nlen + elen + clen
    return out


def list_members(url: str) -> list[Member]:
    size = http_size(url)
    tail_len = min(size, 1 << 16)
    tail = http_range(url, size - tail_len, size - 1)
    i = tail.rfind(b"PK\x05\x06")
    if i < 0:
        raise ValueError("end of central directory not found")
    cd_size, cd_off = struct.unpack("<II", tail[i + 12 : i + 20])
    if cd_off == 0xFFFFFFFF or cd_size == 0xFFFFFFFF:
        j = tail.rfind(b"PK\x06\x07", 0, i)
        if j < 0:
            raise ValueError("zip64 locator not found")
        z64_off = struct.unpack("<Q", tail[j + 8 : j + 16])[0]
        rec = http_range(url, z64_off, z64_off + 55)
        if rec[:4] != b"PK\x06\x06":
            raise ValueError("bad zip64 end record")
        cd_size, cd_off = struct.unpack("<QQ", rec[40:56])
    cd = http_range(url, cd_off, cd_off + cd_size - 1)
    return _parse_central_directory(cd)


def read_member(url: str, m: Member, extra_guess: int = 1024) -> bytes:
    """Fetch and decompress one member; verifies CRC-32."""
    end = m.local_offset + 30 + len(m.name.encode("utf-8")) + extra_guess + m.comp_size
    blob = http_range(url, m.local_offset, end)
    if blob[:4] != b"PK\x03\x04":
        raise ValueError(f"bad local header for {m.name}")
    nlen, elen = struct.unpack("<HH", blob[26:30])
    start = 30 + nlen + elen
    if start + m.comp_size > len(blob):
        blob += http_range(url, m.local_offset + len(blob), m.local_offset + start + m.comp_size - 1)
    raw = blob[start : start + m.comp_size]
    if m.method == 0:
        data = raw
    elif m.method == 8:
        data = zlib.decompressobj(-15).decompress(raw)
    else:
        raise ValueError(f"unsupported compression method {m.method} for {m.name}")
    if zlib.crc32(data) & 0xFFFFFFFF != m.crc:
        raise ValueError(f"CRC mismatch for {m.name}")
    return data


# ======================================================================
# Dataset adapters: each public dataset's on-disk layout -> unified records (see cache.py).
#
# Adapters never read pixels; harmonisation (EXIF frame, field-of-view, scale) happens in harmonize.py.
# Every dropped or ambiguous label is appended to an `issues` list with a reason.
#
# Layouts (Kaggle mirrors):
# - NLM P. falciparum (ThickBloodSmears_150): <base>/<Patient>/<img>.jpg, <base>/GT_updated/<Patient>/<img>.txt
#   (parasite + WBC, circle/point; annotation stops after 200 WBC, so images without a GT file are NOT negatives).
# - NLM P. vivax: <base>/All_PvTk/<PvTkN>/<img>.jpg, <base>/All_annotations/<PvTkN>/<img>.txt (parasites only).
#   1,210 annotation names drop the underscore of the image stem: match on stem.replace("_", "").
# - NLM uninfected: <base>/Uninfected Patients/<Patient>/tiled/<img>.tiff, <base>/Annotations/<Patient>/<img>.txt
#   (WBC points). A second copy in Annotations/<Patient>/<number>/ and 100 orphan files are ignored (logged).
# - Lacuna Uganda (Zindi challenge): <base>/Train.csv (Image_ID,class,confidence,ymin,xmin,ymax,xmax) + <base>/images/.
#   Classes Trophozoite, WBC, NEG (NEG = image without parasites; WBC then unannotated). Test.csv has no labels.
# - Lacuna Ghana (Harvard Dataverse VEADSE): <base>/images/<n>.jpg + <base>/labels_yolo/<n>.txt (0 parasite, 1 WBC,
#   YOLO-normalised). Labels are in the EXIF *display* frame (drawn in a tool that applies the orientation tag).
#
# Leakage groups for NLM: 16 P. falciparum folders share 7 sample codes (e.g. TF98_CT12, TF141_CT12, TF146_CT12). The
# public files do not say whether a code identifies a person, so folders sharing a code form ONE leakage group
# (coarsest known grouping); the patient-level unit stays the folder.
# ======================================================================

IMG_EXT = {".jpg", ".jpeg", ".png", ".tif", ".tiff"}
NLM_TYPES = {"parasite": CLS_PARASITE, "parasitized": CLS_PARASITE, "white_blood_cell": CLS_WBC}


def _issue(issues: list, source: str, item: str, reason: str) -> None:
    issues.append({"source": source, "item": item, "reason": reason})


def find_dirs(root: Path, predicate: Callable[[Path], bool], max_depth: int = 6) -> list[Path]:
    """Breadth-first search for directories satisfying `predicate` (mount layouts differ between mirrors)."""
    root = Path(root)
    if not root.exists():
        return []
    found, frontier = [], [(root, 0)]
    while frontier:
        d, depth = frontier.pop(0)
        try:
            if predicate(d):
                found.append(d)
                continue
            if depth >= max_depth:
                continue
            for c in sorted(d.iterdir()):
                if c.is_dir() and not c.name.startswith("."):
                    frontier.append((c, depth + 1))
        except (PermissionError, OSError):
            continue
    return found


def _images_in(d: Path) -> list[Path]:
    return sorted(p for p in d.rglob("*") if p.is_file() and p.suffix.lower() in IMG_EXT)


# ----------------------------------------------------------------------------------------------- NLM text format
def parse_nlm_txt(text: str) -> tuple[list[float], list[list[str]]]:
    """First line "N,H,W" (count, then two image dimensions); then one comma-separated row per object:
    id, Type, Comment, Shape, n_points, x1, y1[, x2, y2]."""
    lines = [ln.strip() for ln in text.replace("\r", "").split("\n") if ln.strip()]
    if not lines:
        return [], []
    header = [float(v) for v in lines[0].split(",") if v.strip() != ""]
    rows = [[f.strip() for f in ln.split(",")] for ln in lines[1:]]
    return header, rows


def nlm_rows_to_objs(rows: list[list[str]], species: int, issues: list, source: str, item: str) -> list[list]:
    objs = []
    for r in rows:
        if len(r) < 7:
            _issue(issues, source, item, f"short row dropped: {r}")
            continue
        typ, shape = r[1].strip().lower(), r[3].strip().lower()
        cls = NLM_TYPES.get(typ)
        if cls is None:
            _issue(issues, source, item, f"unknown object type '{r[1]}' dropped")
            continue
        try:
            x1, y1 = float(r[5]), float(r[6])
        except ValueError:
            _issue(issues, source, item, f"non-numeric coordinates dropped: {r}")
            continue
        if shape == "circle" and len(r) >= 9:
            try:
                d = 2.0 * math.hypot(float(r[7]) - x1, float(r[8]) - y1)
            except ValueError:
                d = -1.0
            shp = SHAPE_CIRCLE
            if d <= 0:
                _issue(issues, source, item, "circle with zero radius kept as point")
                d, shp = -1.0, SHAPE_POINT
        else:
            d, shp = -1.0, SHAPE_POINT
        objs.append([cls, x1, y1, d, shp, species if cls == CLS_PARASITE else SPECIES_UNKNOWN])
    return objs


def _read_text(p: Path) -> str:
    return p.read_text(encoding="utf-8", errors="replace")


def nlm_group(folder: str) -> str:
    """Leakage group of an NLM patient folder "TF<n>_<code>": the sample code after the first underscore.

    Folders that share a code (possibly the same person sampled more than once) fall into one group, so they can
    never straddle train/validation/test. Folders without an underscore (P. vivax "PvTk<n>") keep their own name."""
    code = folder.split("_", 1)[1] if "_" in folder else folder
    return f"nlm:{code or folder}"


def dedupe_objects(objs: list[list], tol: float = 2.0) -> tuple[list[list], int]:
    """Drop same-class objects whose centre lies within `tol` px of an earlier one (duplicate annotation rows)."""
    kept: list[list] = []
    dropped = 0
    for o in objs:
        if any(k[0] == o[0] and abs(k[1] - o[1]) <= tol and abs(k[2] - o[2]) <= tol for k in kept):
            dropped += 1
            continue
        kept.append(o)
    return kept, dropped


# ----------------------------------------------------------------------------------------------- NLM adapters
def scan_nlm_pf(base: Path, issues: list) -> list[dict]:
    base = Path(base)
    gt_root = base / "GT_updated"
    sp = species_index("Pf")
    recs = []
    for pdir in sorted(p for p in base.iterdir() if p.is_dir() and p.name != "GT_updated"):
        for img in sorted(p for p in pdir.iterdir() if p.is_file() and p.suffix.lower() in IMG_EXT):
            gt = gt_root / pdir.name / (img.stem + ".txt")
            objs, annotated = [], gt.exists()
            if annotated:
                header, rows = parse_nlm_txt(_read_text(gt))
                objs = nlm_rows_to_objs(rows, sp, issues, "nlm_pf", f"{pdir.name}/{img.name}")
                if header and int(header[0]) != len(rows):
                    _issue(issues, "nlm_pf", f"{pdir.name}/{img.name}", f"header count {header[0]} != rows {len(rows)}")
            recs.append(
                make_record(
                    id=f"nlm_pf/{pdir.name}/{img.stem}",
                    source="nlm_pf",
                    site="BD",
                    patient=pdir.name,
                    group=nlm_group(pdir.name),
                    group_kind="patient",
                    species="Pf",
                    slide_label=1,
                    annotated=annotated,
                    ann_classes=["parasite", "wbc"] if annotated else [],
                    path=str(img),
                    rel=str(img.relative_to(base)).replace("\\", "/"),
                    label_frame="raw",
                    coord_mode="abs",
                    objs=objs,
                )
            )
    n_unann = sum(1 for r in recs if not r["annotated"])
    if n_unann:
        _issue(issues, "nlm_pf", "*", f"{n_unann} images without GT file (annotation stopped after 200 WBC); "
               "kept for slide-level inference only, excluded from object-level training/metrics")
    return recs


def _norm_stem(s: str) -> str:
    return s.replace("_", "").lower()


def scan_nlm_pv(base: Path, issues: list) -> list[dict]:
    base = Path(base)
    sp = species_index("Pv")
    ann_index: dict[tuple[str, str], Path] = {}
    for p in sorted((base / "All_annotations").rglob("*.txt")):
        key = (p.parent.name, _norm_stem(p.stem))
        if key in ann_index:
            _issue(issues, "nlm_pv", str(p.name), "duplicate annotation after name normalisation; first kept")
            continue
        ann_index[key] = p
    used, recs = set(), []
    for pdir in sorted(p for p in (base / "All_PvTk").iterdir() if p.is_dir()):
        for img in sorted(p for p in pdir.iterdir() if p.is_file() and p.suffix.lower() in IMG_EXT):
            key = (pdir.name, _norm_stem(img.stem))
            gt = ann_index.get(key)
            objs, annotated = [], gt is not None
            if annotated:
                used.add(key)
                header, rows = parse_nlm_txt(_read_text(gt))
                objs = nlm_rows_to_objs(rows, sp, issues, "nlm_pv", f"{pdir.name}/{img.name}")
                if any(o[0] == CLS_WBC for o in objs):
                    _issue(issues, "nlm_pv", f"{pdir.name}/{img.name}", "unexpected WBC rows in P. vivax set")
            recs.append(
                make_record(
                    id=f"nlm_pv/{pdir.name}/{img.stem}",
                    source="nlm_pv",
                    site="BD",
                    patient=pdir.name,
                    group=nlm_group(pdir.name),
                    group_kind="patient",
                    species="Pv",
                    slide_label=1,
                    annotated=annotated,
                    ann_classes=["parasite"] if annotated else [],  # WBC never annotated in this set
                    path=str(img),
                    rel=str(img.relative_to(base)).replace("\\", "/"),
                    label_frame="raw",
                    coord_mode="abs",
                    objs=objs,
                )
            )
    orphans = len(set(ann_index) - used)
    if orphans:
        _issue(issues, "nlm_pv", "*", f"{orphans} annotation files without a matching image (ignored)")
    return recs


def scan_nlm_u(base: Path, issues: list) -> list[dict]:
    base = Path(base)
    img_root = base / "Uninfected Patients"
    if not img_root.exists():  # tolerate case differences between mirrors
        cands = [p for p in base.iterdir() if p.is_dir() and p.name.lower() == "uninfected patients"]
        img_root = cands[0] if cands else img_root
    ann_root = base / "Annotations"
    recs, used = [], set()
    for pdir in sorted(p for p in img_root.iterdir() if p.is_dir()):
        for img in _images_in(pdir):
            gt = ann_root / pdir.name / (img.stem + ".txt")
            objs, annotated = [], gt.exists()
            if annotated:
                used.add(gt)
                header, rows = parse_nlm_txt(_read_text(gt))
                objs = nlm_rows_to_objs(rows, SPECIES_UNKNOWN, issues, "nlm_u", f"{pdir.name}/{img.name}")
                bad = [o for o in objs if o[0] != CLS_WBC]
                if bad:
                    _issue(issues, "nlm_u", f"{pdir.name}/{img.name}", f"{len(bad)} non-WBC objects in uninfected set dropped")
                    objs = [o for o in objs if o[0] == CLS_WBC]
            recs.append(
                make_record(
                    id=f"nlm_u/{pdir.name}/{img.stem}",
                    source="nlm_u",
                    site="BD",
                    patient=pdir.name,
                    group=nlm_group(pdir.name),
                    group_kind="patient",
                    species=None,
                    slide_label=0,
                    annotated=annotated,
                    # parasites are known absent (uninfected patient by the dataset's reference standard)
                    ann_classes=["parasite", "wbc"] if annotated else ["parasite"],
                    path=str(img),
                    rel=str(img.relative_to(base)).replace("\\", "/"),
                    label_frame="raw",
                    coord_mode="abs",
                    objs=objs,
                )
            )
    if ann_root.exists():
        primary = {p for pd in ann_root.iterdir() if pd.is_dir() for p in pd.glob("*.txt")}
        orphans = len(primary - used)
        nested = sum(1 for pd in ann_root.iterdir() if pd.is_dir() for _ in pd.glob("*/*.txt"))
        if orphans:
            _issue(issues, "nlm_u", "*", f"{orphans} annotation files without a matching image (ignored)")
        if nested:
            _issue(issues, "nlm_u", "*", f"{nested} annotation files in numbered sub-folders (second copy) ignored")
    return recs


# ----------------------------------------------------------------------------------------------- Lacuna adapters
def scan_lacuna_ug(base: Path, issues: list) -> list[dict]:
    """Zindi 'Lacuna Malaria Detection Challenge' release (Uganda). Leakage groups are inferred later from EXIF
    (device + capture day) because the public files carry no slide ids."""
    base = Path(base)
    by_img: dict[str, list[dict]] = defaultdict(list)
    with open(base / "Train.csv", encoding="utf-8", newline="") as fh:
        for r in csv.DictReader(fh):
            by_img[r["Image_ID"]].append(r)
    img_dir = base / "images"
    recs = []
    for image_id in sorted(by_img):
        rows = by_img[image_id]
        path = img_dir / image_id
        if not path.exists():
            _issue(issues, "lacuna_ug", image_id, "image listed in Train.csv not found; skipped")
            continue
        objs, has_neg = [], False
        for r in rows:
            c = r["class"].strip()
            if c == "NEG":
                has_neg = True
                continue
            cls = {"Trophozoite": CLS_PARASITE, "WBC": CLS_WBC}.get(c)
            if cls is None:
                _issue(issues, "lacuna_ug", image_id, f"unknown class '{c}' dropped")
                continue
            x0, y0, x1, y1 = (float(r[k]) for k in ("xmin", "ymin", "xmax", "ymax"))
            if x1 <= x0 or y1 <= y0:
                _issue(issues, "lacuna_ug", image_id, f"degenerate box dropped {x0, y0, x1, y1}")
                continue
            objs.append([cls, (x0 + x1) / 2, (y0 + y1) / 2, ((x1 - x0) + (y1 - y0)) / 2, SHAPE_BOX, SPECIES_UNKNOWN])
        objs, n_dup = dedupe_objects(objs)
        if n_dup:
            _issue(issues, "lacuna_ug", image_id, f"duplicate annotation rows dropped: {n_dup} (same class, centre within 2 px)")
        has_par = any(o[0] == CLS_PARASITE for o in objs)
        has_wbc = any(o[0] == CLS_WBC for o in objs)
        if has_neg and objs:
            _issue(issues, "lacuna_ug", image_id, "NEG row together with objects; objects kept")
        ann = ["parasite"] + (["wbc"] if has_wbc else [])  # WBC boxes are absent from some positive images
        recs.append(
            make_record(
                id=f"lacuna_ug/{Path(image_id).stem}",
                source="lacuna_ug",
                site="UG",
                patient=None,
                group="ug:pending",  # replaced by an inferred device-day group in harmonize.assign_inferred_groups
                group_kind="device_day",
                species=None,
                slide_label=None,
                annotated=True,
                ann_classes=ann,
                path=str(path),
                rel=f"images/{image_id}",
                label_frame="auto",
                coord_mode="abs",
                objs=objs,
                field_label=1 if has_par else 0,
            )
        )
    return recs


def scan_lacuna_gh(base: Path, issues: list) -> list[dict]:
    """Harvard Dataverse VEADSE Ghana thick smears: images/<n>.jpg + labels_yolo/<n>.txt (0 parasite, 1 WBC)."""
    base = Path(base)
    recs = []
    lab_dir = base / "labels_yolo"
    for img in sorted((base / "images").iterdir(), key=lambda p: (len(p.stem), p.stem)):
        if not (img.is_file() and img.suffix.lower() in IMG_EXT):
            continue
        lab = lab_dir / (img.stem + ".txt")
        objs, annotated = [], lab.exists()
        if annotated:
            for ln in _read_text(lab).splitlines():
                parts = ln.split()
                if not parts:
                    continue
                if len(parts) < 5:
                    _issue(issues, "lacuna_gh", img.name, f"short YOLO row dropped: {ln}")
                    continue
                c = int(float(parts[0]))
                if c not in (0, 1):
                    _issue(issues, "lacuna_gh", img.name, f"unknown YOLO class {c} dropped")
                    continue
                x, y, w, h = (float(v) for v in parts[1:5])
                # normalised coordinates; d is resolved to pixels once the frame dimensions are known
                objs.append([CLS_PARASITE if c == 0 else CLS_WBC, x, y, -1.0, SHAPE_BOX, SPECIES_UNKNOWN, w, h])
        else:
            _issue(issues, "lacuna_gh", img.name, "no label file; image skipped")
            continue
        has_wbc = any(o[0] == CLS_WBC for o in objs)
        rec = make_record(
            id=f"lacuna_gh/{img.stem}",
            source="lacuna_gh",
            site="GH",
            patient=None,
            group="gh:pending",
            group_kind="device_day",
            species=None,
            slide_label=None,
            annotated=True,
            ann_classes=["parasite"] + (["wbc"] if has_wbc else []),
            path=str(img),
            rel=f"images/{img.name}",
            label_frame="display",  # documented: see the module docstring (verified by field-of-view containment)
            coord_mode="norm",
            objs=[o[:6] for o in objs],
            norm_wh=[[o[6], o[7]] for o in objs],
            field_label=1 if any(o[0] == CLS_PARASITE for o in objs) else 0,
        )
        recs.append(rec)
    return recs


# ----------------------------------------------------------------------------------------------- discovery
SOURCE_SPECS: dict[str, dict] = {
    "nlm_pf": {"scan": scan_nlm_pf, "marker": lambda d: (d / "GT_updated").is_dir()},
    "nlm_pv": {"scan": scan_nlm_pv, "marker": lambda d: (d / "All_PvTk").is_dir() and (d / "All_annotations").is_dir()},
    "nlm_u": {"scan": scan_nlm_u, "marker": lambda d: (d / "Annotations").is_dir()
              and any(c.is_dir() and c.name.lower() == "uninfected patients" for c in d.iterdir())},
    "lacuna_ug": {"scan": scan_lacuna_ug, "marker": lambda d: (d / "Train.csv").is_file() and (d / "images").is_dir()},
    "lacuna_gh": {"scan": scan_lacuna_gh, "marker": lambda d: (d / "labels_yolo").is_dir() and (d / "images").is_dir()
                  and "thick" in str(d).lower()},
}


def discover(input_roots: list[Path], sources: list[str], max_depth: int = 7) -> dict[str, Path]:
    """Locate each source's base directory under the Kaggle input mounts (first match wins, logged by caller)."""
    out: dict[str, Path] = {}
    for name in sources:
        spec = SOURCE_SPECS[name]
        for root in input_roots:
            hits = find_dirs(Path(root), spec["marker"], max_depth=max_depth)
            if hits:
                out[name] = hits[0]
                break
    return out


def scan_all(bases: dict[str, Path]) -> tuple[list[dict], list[dict]]:
    issues: list[dict] = []
    recs: list[dict] = []
    for name, base in bases.items():
        recs.extend(SOURCE_SPECS[name]["scan"](base, issues))
    ids = [r["id"] for r in recs]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate record ids across sources")
    return recs, issues
