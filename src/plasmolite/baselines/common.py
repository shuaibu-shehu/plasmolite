"""Shared helpers for pretrained box-detector baselines: tiling, isolated venvs, killable training subprocesses,
and conversion of box detections into the common prediction pack (centres + diameters + logits).

Box detectors cannot mask unannotated classes (e.g. WBCs in the NLM P. vivax set), so unlabelled WBCs act as
background for them; this is a documented limitation of the baselines, not of the evaluation.
"""

from __future__ import annotations

import contextlib
import json
import math
import os
import re
import signal
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

from plasmolite.data.cache import CacheReader
from plasmolite.preprocess import QUALITY_FEATURES, field_quality, resize_for_model, white_balance_u8
from plasmolite.utils import Deadline, Heartbeat, atomic_write_json, log, read_json

DEFAULT_BOX = {0: 24.0, 1: 56.0}  # cache-pixel box sizes for point-only labels (parasite, WBC)
# Test-time settings shared by the box baselines (reported via report/tables.py config_macros)
TILE_OVERLAP = 0.2   # overlap of the full-field inference tiles
MIN_CONF = 0.01      # confidence floor of the baseline detectors (the object threshold is fitted later)
RFDETR_TILE = 640    # RF-DETR inference tile (the model itself runs at its training resolution)


def tile_grid(w: int, h: int, tile: int, overlap: float) -> list[tuple[int, int]]:
    step = max(1, int(tile * (1 - overlap)))
    xs = list(range(0, max(1, w - tile) + 1, step)) or [0]
    ys = list(range(0, max(1, h - tile) + 1, step)) or [0]
    if xs[-1] + tile < w:
        xs.append(max(0, w - tile))
    if ys[-1] + tile < h:
        ys.append(max(0, h - tile))
    return [(x, y) for y in ys for x in xs]


_TILE_READER: CacheReader | None = None


def _tile_init(reader: CacheReader) -> None:
    global _TILE_READER
    _TILE_READER = reader


def _tile_one(job: tuple) -> tuple[int, int, list]:
    """Tile one cached field (worker). Returns (n_tiles, n_boxes, [(file_name, anns)]) for COCO assembly."""
    rec, i, split, out_dir, input_scale, tile, overlap, neg_keep, seed, max_tiles, wb = job
    rng = np.random.default_rng([seed, i, 7])
    img = resize_for_model(_TILE_READER.image(rec), input_scale)
    if wb:  # field-level white balance, exactly as the HeatNet input path (preprocess.model_input)
        img = white_balance_u8(img)
    h, w = img.shape[:2]
    objs = np.asarray(rec.get("objs_c") or [], np.float32).reshape(-1, 6)
    grid = tile_grid(w, h, tile, overlap)
    if max_tiles and len(grid) > max_tiles:
        ox, oy = objs[:, 1] * input_scale, objs[:, 2] * input_scale

        def n_in(xy):
            x0, y0 = xy
            return int(((ox >= x0) & (ox < x0 + tile) & (oy >= y0) & (oy < y0 + tile)).sum())

        jitter = rng.random(len(grid))
        order = sorted(range(len(grid)), key=lambda k: (-n_in(grid[k]), jitter[k]))
        grid = [grid[k] for k in order[:max_tiles]]
    img_dir, lab_dir = Path(out_dir) / "images" / split, Path(out_dir) / "labels" / split
    n_t = n_o = 0
    entries = []
    for x0, y0 in grid:
        t = img[y0 : y0 + tile, x0 : x0 + tile]
        if t.mean() < 12:  # outside the field of view
            continue
        lines, anns = [], []
        for o in objs:
            cx, cy = o[1] * input_scale - x0, o[2] * input_scale - y0
            if not (0 <= cx < t.shape[1] and 0 <= cy < t.shape[0]):
                continue
            sz = (o[3] if o[3] > 0 else DEFAULT_BOX[int(o[0])]) * input_scale
            bx0, by0 = max(0.0, cx - sz / 2), max(0.0, cy - sz / 2)
            bx1, by1 = min(t.shape[1], cx + sz / 2), min(t.shape[0], cy + sz / 2)
            bw, bh = bx1 - bx0, by1 - by0
            if bw < 2 or bh < 2:
                continue
            lines.append(f"{int(o[0])} {(bx0 + bw / 2) / tile:.6f} {(by0 + bh / 2) / tile:.6f} {bw / tile:.6f} {bh / tile:.6f}")
            anns.append([int(o[0]), float(bx0), float(by0), float(bw), float(bh)])
        if not lines and rng.random() > neg_keep:
            continue
        name = f"{rec['id'].replace('/', '__')}__{x0}_{y0}"
        canvas = np.zeros((tile, tile, 3), np.uint8)
        canvas[: t.shape[0], : t.shape[1]] = t
        Image.fromarray(canvas).save(img_dir / f"{name}.jpg", quality=95)
        (lab_dir / f"{name}.txt").write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
        entries.append((f"{name}.jpg", anns))
        n_t += 1
        n_o += len(lines)
    return n_t, n_o, entries


def export_tiles(reader: CacheReader, recs_by_split: dict[str, list[dict]], out_dir: Path, input_scale: float,
                 tile: int = 640, overlap: float = 0.2, neg_keep: float = 0.25, seed: int = 0,
                 coco: bool = False, max_tiles_per_image: int = 3, workers: int | None = None,
                 wb: bool = True) -> dict:
    """Write YOLO-format tiles (and optionally COCO json per split) using all CPU cores.

    wb: apply the shared field-level white balance before tiling (baselines then see the same harmonised pixels as
    HeatNet; `tiled_predict` must use the same setting).

    Deterministic regardless of scheduling (per-image RNG). Resumable via a done-marker per split."""
    from concurrent.futures import ProcessPoolExecutor

    workers = workers or max(1, min(4, os.cpu_count() or 1))
    stats = {}
    for split, recs in recs_by_split.items():
        marker = out_dir / f".{split}.done.json"
        if marker.exists():
            stats[split] = read_json(marker)
            continue
        (out_dir / "images" / split).mkdir(parents=True, exist_ok=True)
        (out_dir / "labels" / split).mkdir(parents=True, exist_ok=True)
        jobs = [(r, i, split, str(out_dir), input_scale, tile, overlap, neg_keep, seed, max_tiles_per_image, wb)
                for i, r in enumerate(recs)]
        hb = Heartbeat(45, f"tiles:{split}")
        coco_imgs, coco_anns, n_t, n_o = [], [], 0, 0
        if workers > 1 and len(jobs) > 8:
            pool = ProcessPoolExecutor(max_workers=workers, initializer=_tile_init, initargs=(reader,))
            results = pool.map(_tile_one, jobs, chunksize=8)
        else:
            _tile_init(reader)
            pool, results = None, map(_tile_one, jobs)
        try:
            for k, (nt, no, entries) in enumerate(results):
                n_t, n_o = n_t + nt, n_o + no
                for fname, anns in entries:
                    iid = len(coco_imgs)
                    coco_imgs.append({"id": iid, "file_name": fname, "width": tile, "height": tile})
                    for c, bx, by, bw, bh in anns:
                        coco_anns.append({"id": len(coco_anns), "image_id": iid, "category_id": c,
                                          "bbox": [bx, by, bw, bh], "area": bw * bh, "iscrowd": 0})
                hb.beat(lambda k=k, n_t=n_t, n_o=n_o, nj=len(jobs): f"{k + 1}/{nj} fields -> {n_t} tiles, {n_o} boxes")
        finally:
            if pool is not None:
                pool.shutdown()
        if coco:
            atomic_write_json(out_dir / "images" / split / "_annotations.coco.json", {
                "images": coco_imgs, "annotations": coco_anns,
                "categories": [{"id": 0, "name": "parasite", "supercategory": "cell"},
                               {"id": 1, "name": "wbc", "supercategory": "cell"}]})
        stats[split] = {"tiles": n_t, "boxes": n_o, "fields": len(jobs)}
        atomic_write_json(marker, stats[split])
        log(f"tiles[{split}]: {len(jobs)} fields -> {n_t} tiles, {n_o} boxes")
    (out_dir / "data.yaml").write_text(
        f"path: {out_dir.as_posix()}\ntrain: images/train\nval: images/val\nnames:\n  0: parasite\n  1: wbc\n",
        encoding="utf-8")
    return stats


@contextlib.contextmanager
def file_lock(path: Path):
    """Exclusive lock between processes on one machine (POSIX flock; released by the OS if the holder dies). A no-op
    where fcntl is missing (Windows test machines, which run one worker)."""
    try:
        import fcntl
    except ImportError:
        yield
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a+") as fh:
        fcntl.flock(fh, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(fh, fcntl.LOCK_UN)


def ensure_venv(name: str, packages: list[str], root: Path) -> str:
    """Isolated venv that still sees Kaggle's preinstalled torch (--system-site-packages). Returns its python.

    Kaggle's /usr/bin/python3 cannot bootstrap pip (`venv` fails at ensurepip), so create the venv without pip and
    install with the system pip (visible through --system-site-packages), falling back to `pip --python`.
    """
    import shutil

    venv = root / f"venv_{name}"
    py = venv / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    marker = venv / ".installed.json"

    def ready() -> bool:
        return marker.exists() and json.loads(marker.read_text()) == packages and py.exists()

    if ready():
        return str(py)
    # two GPU workers can need the same venv at the same moment (e.g. two RF-DETR seeds): build it once
    with file_lock(root / f".venv_{name}.lock"):
        if ready():  # built by the other worker while this one waited
            return str(py)
        if venv.exists():  # a previous attempt may have left a broken venv without pip
            shutil.rmtree(venv, ignore_errors=True)
        base = [sys.executable, "-m", "venv", "--system-site-packages"]
        try:
            subprocess.run([*base, "--without-pip", str(venv)], check=True)
        except subprocess.CalledProcessError:
            subprocess.run([*base, str(venv)], check=True)
        try:
            subprocess.run([str(py), "-m", "pip", "install", "-q", *packages], check=True)
        except subprocess.CalledProcessError:
            subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--python", str(py), *packages], check=True)
        marker.write_text(json.dumps(packages))
    return str(py)


def _gpu_mem_gb(index: str) -> float:
    """Used memory (GB) of one physical GPU via nvidia-smi (0.0 when unavailable)."""
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits", "-i", index],
                             capture_output=True, text=True, timeout=10).stdout.strip()
        return float(out.splitlines()[0]) / 1024.0 if out else 0.0
    except Exception:  # noqa: BLE001
        return 0.0


def cannot_finish_epoch(samples: list[tuple[float, float]], epochs: int, remaining_s: float, pad_s: float = 300.0,
                        min_samples: int = 5, min_span_s: float = 120.0) -> bool:
    """True when, at the progress rate seen in this session, the current epoch cannot complete in `remaining_s`.

    Ultralytics and RF-DETR write their resume checkpoint at epoch ends. Work in an epoch that cannot finish is
    lost anyway, so stopping at once saves the session time (quota) it would burn: up to ~55 min per session for
    RF-DETR. `samples` = (time, fraction of the whole run); `pad_s` covers validation and the checkpoint write.
    Never triggers without a stable rate, nor once training has reached 100% (final evaluation is running)."""
    if epochs <= 0 or len(samples) < min_samples or samples[-1][0] - samples[0][0] < min_span_s:
        return False
    frac = samples[-1][1]
    rate = (frac - samples[0][1]) / (samples[-1][0] - samples[0][0])  # fraction of the whole run per second
    if rate <= 0 or frac >= 1.0 - 1e-6:
        return False
    pos = frac * epochs
    to_boundary = (math.floor(pos) + 1.0 - pos) / epochs  # fraction of the whole run left in this epoch
    return to_boundary / rate + pad_s > remaining_s


def run_killable(cmd: list[str], log_path: Path, deadline: Deadline | None, margin_s: float = 900,
                 env: dict | None = None, smoke_s: float = 0.0, progress=None, epochs: int | None = None) -> str:
    """Run a child training process with a heartbeat, peak GPU memory and a measured progress rate; stop it (SIGINT,
    then kill) after `smoke_s` seconds (smoke mode), before the session deadline, or as soon as the current epoch
    can no longer finish before that deadline (`epochs` given). `progress(text)` returns the fraction of the whole
    training done (0..1) or None. Writes <log>.stats.json, plus smoke.json after a smoke stop."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    gpu_index = (os.environ.get("CUDA_VISIBLE_DEVICES") or "0").split(",")[0]
    samples: list[tuple[float, float]] = []
    peak = 0.0
    t0 = time.time()

    def stats(kind: str) -> dict:
        st = {"stopped_by": kind, "elapsed_s": round(time.time() - t0, 1), "peak_gpu_mem_gb": round(peak, 2),
              "progress_frac": samples[-1][1] if samples else None, "n_progress_samples": len(samples)}
        if len(samples) >= 2 and samples[-1][1] > samples[0][1]:
            rate = (samples[-1][1] - samples[0][1]) / (samples[-1][0] - samples[0][0])  # fraction per second
            st["projected_total_hours"] = round(1.0 / rate / 3600.0, 3)
            st["remaining_hours"] = round((1.0 - samples[-1][1]) / rate / 3600.0, 3)
        atomic_write_json(log_path.with_suffix(".stats.json"), st)
        return st

    def stop(proc) -> None:
        try:  # SIGINT lets Ultralytics/RF-DETR exit cleanly on Linux; Windows only supports terminate()
            proc.send_signal(signal.SIGINT if os.name != "nt" else signal.SIGTERM)
        except (ValueError, OSError):
            proc.terminate()
        try:
            proc.wait(timeout=120)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=30)

    log_start = log_path.stat().st_size if log_path.exists() else 0  # the log is appended to across sessions
    with open(log_path, "ab") as fh:
        proc = subprocess.Popen(cmd, stdout=fh, stderr=subprocess.STDOUT, env={**os.environ, **(env or {})})
        hb = Heartbeat(55, "child")
        while proc.poll() is None:
            time.sleep(5)
            peak = max(peak, _gpu_mem_gb(gpu_index))
            if progress is not None:
                f = progress(_tail_text(log_path, since=log_start))
                if f is not None and (not samples or f > samples[-1][1]):
                    samples.append((time.time(), float(f)))
            hb.beat(lambda pk=peak: f"{_tail(log_path)} | gpu_mem_peak={pk:.1f}GB"
                                    f" progress={samples[-1][1] if samples else 0:.3f}")
            if smoke_s and time.time() - t0 > smoke_s:
                stop(proc)
                st = stats("smoke")
                atomic_write_json(log_path.parent / "smoke.json", st)
                log(f"SMOKE stop: {st}")
                return "partial"
            if deadline is not None and deadline.expired(margin_s=margin_s):
                log("child: deadline reached -> interrupting (last epoch checkpoint is kept for resume)")
                stop(proc)
                stats("deadline")
                return "partial"
            if deadline is not None and epochs and cannot_finish_epoch(samples, int(epochs),
                                                                       deadline.remaining() - margin_s):
                log(f"child: the current epoch cannot finish before the session deadline (progress "
                    f"{samples[-1][1]:.3f}) -> stopping now; the last epoch checkpoint is kept for resume")
                stop(proc)
                stats("deadline_epoch")
                return "partial"
    stats("exit")
    if proc.returncode != 0:
        raise RuntimeError(f"child failed (exit {proc.returncode}); see {log_path}: {_tail(log_path, 600)}")
    return "done"


def _tail_text(p: Path, nbytes: int = 20000, since: int = 0) -> str:
    """Last `nbytes` of the log, never reaching back before byte `since` (text from earlier sessions: a resumed
    run must not read the previous session's last epoch as its own progress)."""
    try:
        with open(p, "rb") as fh:
            fh.seek(max(since, p.stat().st_size - nbytes))
            return fh.read().decode("utf-8", "replace").replace("\r", "\n")
    except OSError:
        return ""


_PROGRESS_RE = re.compile(r"PLASMO_PROGRESS (\d+) (\d+) (\d+) (\d+)")
_DETR_RE = re.compile(r"Epoch: \[(\d+)\]\s*\[\s*(\d+)\s*/\s*(\d+)\]")


def progress_parser(epochs_total: int):
    """Fraction of training done from the child's log: our PLASMO_PROGRESS lines (0-based epoch, epochs, batch,
    batches per epoch) or DETR-style MetricLogger lines ("Epoch: [e] [i/N]")."""

    def parse(text: str) -> float | None:
        m = list(_PROGRESS_RE.finditer(text))
        if m:
            e, ee, b, nb = map(int, m[-1].groups())
            return min(1.0, (e + b / max(nb, 1)) / max(ee, 1))
        m = list(_DETR_RE.finditer(text))
        if m:
            e, b, nb = map(int, m[-1].groups())
            return min(1.0, (e + b / max(nb, 1)) / max(epochs_total, 1))
        return None

    return parse


def _tail(p: Path, n: int = 240) -> str:
    try:
        with open(p, "rb") as fh:
            fh.seek(max(0, p.stat().st_size - 4000))
            lines = fh.read().decode("utf-8", "replace").replace("\r", "\n").strip().splitlines()
        return lines[-1][-n:] if lines else ""
    except OSError:
        return ""


def merge_tile_boxes(boxes: np.ndarray, dist_frac: float = 0.5) -> np.ndarray:
    """boxes [N, 6] = (cls, cx, cy, conf, d, nan) in field pixels; greedy point-NMS across overlapping tiles."""
    if len(boxes) == 0:
        return boxes
    keep = []
    for c in np.unique(boxes[:, 0]):
        b = boxes[boxes[:, 0] == c]
        b = b[np.argsort(-b[:, 3])]
        taken = np.zeros(len(b), bool)
        for i in range(len(b)):
            if taken[i]:
                continue
            keep.append(b[i])
            d = np.hypot(b[:, 1] - b[i, 1], b[:, 2] - b[i, 2])
            taken |= d < dist_frac * max(b[i, 4], 4.0)
    return np.asarray(keep, np.float32)


def boxes_to_pack(recs: list[dict], det_per_rec: list[np.ndarray], quals: np.ndarray, input_scale: float) -> dict:
    """Detections (conf in [0,1]) at model scale -> common pack in cache pixels with logit scores."""
    out = []
    for det in det_per_rec:
        d = det.copy()
        conf = np.clip(d[:, 3], 1e-6, 1 - 1e-6)
        d[:, 3] = np.log(conf / (1 - conf))
        d[:, 1:3] /= input_scale
        d[:, 4] /= input_scale
        out.append(d.astype(np.float32))
    ptr = np.zeros(len(recs) + 1, np.int64)
    ptr[1:] = np.cumsum([len(d) for d in out])
    return {"ids": np.asarray([r["id"] for r in recs]), "ptr": ptr,
            "det": np.concatenate(out) if ptr[-1] else np.zeros((0, 6), np.float32),
            "quality": quals.astype(np.float32), "input_scale": np.float32(input_scale)}


def tiled_predict(reader: CacheReader, recs: list[dict], input_scale: float, tile: int, overlap: float,
                  predict_tiles, wb: bool = True) -> dict:
    """Generic tiled full-field inference. predict_tiles(list[np.ndarray RGB uint8]) -> list[[N,6]
    (cls,cx,cy,conf,d,nan)]. Tiles are RGB; adapters must convert if their library expects another order."""
    dets, quals = [], np.zeros((len(recs), len(QUALITY_FEATURES)), np.float32)
    hb = Heartbeat(45, "tiled-predict")
    for i, rec in enumerate(recs):
        full = reader.image(rec)
        quals[i] = field_quality(full, rec.get("fov_c"))
        img = resize_for_model(full, input_scale)
        if wb:
            img = white_balance_u8(img)
        h, w = img.shape[:2]
        grid = [(x, y) for x, y in tile_grid(w, h, tile, overlap) if img[y : y + tile, x : x + tile].mean() >= 12]
        tiles = []
        for x0, y0 in grid:
            canvas = np.zeros((tile, tile, 3), np.uint8)
            t = img[y0 : y0 + tile, x0 : x0 + tile]
            canvas[: t.shape[0], : t.shape[1]] = t
            tiles.append(canvas)
        allb = []
        for (x0, y0), b in zip(grid, predict_tiles(tiles) if tiles else []):
            if len(b):
                b = np.asarray(b, np.float32).copy()
                b[:, 1] += x0
                b[:, 2] += y0
                allb.append(b)
        merged = merge_tile_boxes(np.concatenate(allb)) if allb else np.zeros((0, 6), np.float32)
        merged = merged[(merged[:, 1] < w) & (merged[:, 2] < h)] if len(merged) else merged
        dets.append(merged)
        hb.beat(lambda i=i: f"{i + 1}/{len(recs)} fields")
    return boxes_to_pack(recs, dets, quals, input_scale)


def logit(p: float) -> float:
    p = min(max(p, 1e-6), 1 - 1e-6)
    return math.log(p / (1 - p))
