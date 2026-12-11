"""RF-DETR baseline (Roboflow; Apache-2.0 code and N/S weights). Pretrained, fine-tuned on COCO-format tiles.

The rfdetr API is version-specific; calls are wrapped defensively and the stage fails loudly (recorded in the ledger)
rather than silently changing the protocol. Verify in the Kaggle smoke run before relying on this baseline.
"""

from __future__ import annotations

import inspect
import json
import math
import textwrap
from pathlib import Path

import numpy as np

from plasmolite.baselines.common import (
    MIN_CONF,
    RFDETR_TILE,
    TILE_OVERLAP,
    ensure_venv,
    progress_parser,
    run_killable,
    tiled_predict,
)
from plasmolite.utils import Deadline, log

VARIANTS = {"nano": "RFDETRNano", "small": "RFDETRSmall", "base": "RFDETRBase"}


def pick_resume(paths: list[str]) -> str | None:
    """Checkpoint to resume from. rfdetr >= 1.12 (Lightning) writes `last.ckpt` after every epoch and
    `checkpoint_{epoch}.ckpt` every few epochs; `checkpoint.pth` is the legacy name. File times are useless here:
    restoring a previous session's output re-copies every file, so mtime order is arbitrary and once picked an
    older checkpoint over last.ckpt, discarding 8 epochs. Order: last.ckpt, then the highest epoch number,
    then the legacy file."""
    import os
    import re

    names = {os.path.basename(p): p for p in paths}
    if "last.ckpt" in names:
        return names["last.ckpt"]
    numbered = [(int(m.group(1)), p) for n, p in names.items() if (m := re.fullmatch(r"checkpoint_(\d+)\.ckpt", n))]
    if numbered:
        return max(numbered)[1]
    return names.get("checkpoint.pth")

TRAIN_SCRIPT = textwrap.dedent(
    """
    import sys, json, os, glob
    import rfdetr
    a = json.loads(sys.argv[1])
    cls = getattr(rfdetr, a["cls"])
    try:
        import fcntl
    except ImportError:
        fcntl = None
    # the pretrained weights download to one shared path (~/.roboflow/models): two GPU workers must not fetch it at once
    with open(os.path.join(os.path.expanduser("~"), ".plasmolite_rfdetr.lock"), "a+") as lock:
        if fcntl is not None:
            fcntl.flock(lock, fcntl.LOCK_EX)
        model = cls()
        if fcntl is not None:
            fcntl.flock(lock, fcntl.LOCK_UN)
    out = a["output_dir"]
    resume = pick_resume(glob.glob(os.path.join(out, "*.ckpt")) + glob.glob(os.path.join(out, "checkpoint.pth")))
    kw = dict(dataset_dir=a["dataset_dir"], epochs=a["epochs"], batch_size=a["batch"], grad_accum_steps=a["accum"],
              lr=a["lr"], output_dir=out, resolution=a["resolution"], seed=a["seed"])
    if resume:
        kw["resume"] = resume
        print("resuming from", resume, flush=True)
    model.train(**kw)
    print("RFDETR_TRAIN_DONE", flush=True)
    """
)


def train_script() -> str:
    """The child script with pick_resume inlined (the child runs in its own venv without plasmolite)."""
    head, _, body = TRAIN_SCRIPT.partition("import rfdetr\n")
    return head + "import rfdetr\n" + inspect.getsource(pick_resume) + "\n\n" + body


def _csv_step(path: Path, skip_lines: int = 0) -> tuple[int, int] | None:
    """Last (epoch, global optimizer step) row written by RF-DETR's CSV logger, ignoring the first `skip_lines`
    lines (rows written by an earlier session: the file is appended to across sessions)."""
    last = None
    try:
        with open(path, encoding="utf-8", errors="replace") as fh:
            for i, line in enumerate(fh):
                if i < skip_lines:
                    continue
                parts = line.strip().split(",")
                if len(parts) >= 2 and parts[0].isdigit() and parts[1].isdigit():
                    last = (int(parts[0]), int(parts[1]))
    except OSError:
        return None
    return last


def prepare_dataset(tiles_dir: Path, ds_dir: Path) -> None:
    """RF-DETR expects <dir>/{train,valid,test}/ with images + _annotations.coco.json (link, don't copy)."""
    import os
    import shutil

    for src, dst in (("train", "train"), ("val", "valid"), ("val", "test")):
        d = ds_dir / dst
        if (d / ".linked").exists():
            continue
        d.mkdir(parents=True, exist_ok=True)
        for p in (tiles_dir / "images" / src).iterdir():
            q = d / p.name
            if not q.exists():
                try:
                    os.symlink(p, q)
                except OSError:
                    shutil.copy2(p, q)
        (d / ".linked").write_text("ok", encoding="utf-8")


def train(run_dir: Path, tiles_dir: Path, spec: dict, venv_root: Path, deadline: Deadline | None) -> str:
    tr = spec["train"]
    py = ensure_venv("rfdetr", [spec.get("package") or "rfdetr[train,loggers]==1.12.0"], venv_root)
    ds_dir = tiles_dir.parent / f"rfdetr_{tiles_dir.name}"  # scratch, next to the tiles (never in the saved output)
    prepare_dataset(tiles_dir, ds_dir)
    out = run_dir / "rfdetr"
    out.mkdir(parents=True, exist_ok=True)
    epochs = int(tr.get("epochs", 30))
    args = {"cls": VARIANTS[spec.get("variant") or "nano"], "dataset_dir": str(ds_dir), "output_dir": str(out),
            "epochs": epochs, "batch": int(tr.get("batch", 8)), "accum": int(tr.get("grad_accum", 2)),
            "lr": float(tr.get("lr", 1e-4)), "resolution": int(tr.get("resolution", 576)), "seed": int(tr.get("seed", 0))}
    script = run_dir / "rfdetr_train.py"
    script.write_text(train_script(), encoding="utf-8")
    n_tiles = len(list((tiles_dir / "images" / "train").glob("*"))) if (tiles_dir / "images" / "train").exists() else 0
    steps_total = max(1, math.ceil(n_tiles / max(1, args["batch"] * args["accum"]))) * epochs
    base = progress_parser(epochs)
    csv = out / "metrics.csv"
    csv_skip = 0  # rows already in the file belong to earlier sessions
    if csv.exists():
        with open(csv, encoding="utf-8", errors="replace") as fh:
            csv_skip = sum(1 for _ in fh)

    def progress(text: str) -> float | None:
        """Log-line progress first; otherwise RF-DETR's CSV logger (one row per 50 optimizer steps). Both only see
        what this session wrote (run_killable passes the log text written since launch)."""
        f = base(text)
        if f is not None:
            return f
        row = _csv_step(csv, csv_skip)
        return min(1.0, row[1] / steps_total) if row else None

    return run_killable([py, str(script), json.dumps(args)], run_dir / "rfdetr_train.log", deadline,
                        smoke_s=float(tr.get("smoke_minutes") or 0) * 60, progress=progress, epochs=epochs)


def predict(run_dir: Path, reader, recs: list[dict], spec: dict, venv_root: Path) -> dict:
    py = ensure_venv("rfdetr", [spec.get("package") or "rfdetr[train,loggers]==1.12.0"], venv_root)
    from plasmolite.baselines.yolo import _add_venv_site

    _add_venv_site(py)
    import rfdetr

    out = run_dir / "rfdetr"
    cands = [out / n for n in ("checkpoint_best_total.pth", "checkpoint_best_ema.pth", "checkpoint_best_regular.pth",
                                "checkpoint.pth") if (out / n).exists()]
    if not cands:
        raise RuntimeError("no RF-DETR checkpoint found")
    model = getattr(rfdetr, VARIANTS[spec.get("variant") or "nano"])(pretrain_weights=str(cands[0]))
    tile = RFDETR_TILE

    def pred(tiles):
        res = []
        for t in tiles:
            det = model.predict(t, threshold=MIN_CONF)
            if det is None or len(det) == 0:
                res.append(np.zeros((0, 6), np.float32))
                continue
            xyxy = np.asarray(det.xyxy, np.float32)
            cx, cy = (xyxy[:, 0] + xyxy[:, 2]) / 2, (xyxy[:, 1] + xyxy[:, 3]) / 2
            d = ((xyxy[:, 2] - xyxy[:, 0]) + (xyxy[:, 3] - xyxy[:, 1])) / 2
            cls = np.asarray(det.class_id, np.float32)
            res.append(np.stack([cls, cx, cy, np.asarray(det.confidence, np.float32), d,
                                 np.full(len(cx), np.nan, np.float32)], 1))
        return res

    log(f"rfdetr: predicting {len(recs)} fields with {cands[0].name}")
    # rfdetr documents numpy/PIL inputs as RGB ("The images should be in RGB channel order"), so tiles pass as is
    return tiled_predict(reader, recs, float(spec["train"].get("input_scale", 0.75)), tile, TILE_OVERLAP, pred,
                         wb=bool(spec["train"].get("wb", True)))
