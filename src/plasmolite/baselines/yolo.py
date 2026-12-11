"""Ultralytics YOLO baseline (AGPL-3.0: baseline only, never shipped). Pretrained COCO weights, fine-tuned on tiles.

Training runs in a child process inside an isolated venv; Ultralytics writes `last.pt` (with optimiser) every epoch,
so an interrupted session resumes with `resume=True` in the next one.
"""

from __future__ import annotations

import sys
import textwrap
from pathlib import Path

import numpy as np

from plasmolite.baselines.common import MIN_CONF, TILE_OVERLAP, ensure_venv, progress_parser, run_killable, tiled_predict
from plasmolite.utils import Deadline, log

TRAIN_SCRIPT = textwrap.dedent(
    """
    import json, os, sys
    from ultralytics import YOLO
    a = json.loads(sys.argv[1])
    st = {"b": 0}

    def _epoch_start(tr):
        st["b"] = 0

    def _batch_end(tr):  # machine-readable progress for the parent (tqdm output in a log file is unreliable)
        st["b"] += 1
        if st["b"] % 10 == 0:
            try:
                nb = len(tr.train_loader)
            except Exception:
                nb = 0
            print(f"PLASMO_PROGRESS {tr.epoch} {tr.epochs} {st['b']} {nb}", flush=True)

    last = a["project"] + "/train/weights/last.pt"
    if os.path.exists(last):
        print("resuming from", last, flush=True)
        model = YOLO(last)
        model.add_callback("on_train_epoch_start", _epoch_start)
        model.add_callback("on_train_batch_end", _batch_end)
        model.train(resume=True)
    else:
        model = YOLO(a["weights"])
        model.add_callback("on_train_epoch_start", _epoch_start)
        model.add_callback("on_train_batch_end", _batch_end)
        model.train(data=a["data"], epochs=a["epochs"], imgsz=a["imgsz"], batch=a["batch"], device=0,
                    workers=a["workers"], seed=a["seed"], project=a["project"], name="train", exist_ok=True, amp=True,
                    cache=False, plots=False, patience=0, cos_lr=True, close_mosaic=10, verbose=False)
    print("YOLO_TRAIN_DONE", flush=True)
    """
)


def train(run_dir: Path, tiles_dir: Path, spec: dict, venv_root: Path, deadline: Deadline | None) -> str:
    tr = spec["train"]
    py = ensure_venv("ultralytics", [spec.get("package") or "ultralytics==8.4.208"], venv_root)
    epochs = int(tr.get("epochs", 60))
    args = {"weights": spec.get("weights") or "yolo26n.pt", "data": str(tiles_dir / "data.yaml"),
            "epochs": epochs, "imgsz": int(tr.get("imgsz", 640)), "batch": int(tr.get("batch", 32)),
            "workers": 3, "seed": int(tr.get("seed", 0)), "project": str(run_dir / "yolo")}
    import json

    script = run_dir / "yolo_train.py"
    script.write_text(TRAIN_SCRIPT, encoding="utf-8")
    status = run_killable([py, str(script), json.dumps(args)], run_dir / "yolo_train.log", deadline,
                          smoke_s=float(tr.get("smoke_minutes") or 0) * 60, progress=progress_parser(epochs),
                          epochs=epochs)
    if status == "done" and not (run_dir / "yolo" / "train" / "weights" / "best.pt").exists():
        raise RuntimeError("YOLO finished without best.pt")
    return status


def predict(run_dir: Path, reader, recs: list[dict], spec: dict, venv_root: Path, device: str = "cuda:0") -> dict:
    """Runs in the current process (adds the venv's site-packages to sys.path for ultralytics)."""
    py = ensure_venv("ultralytics", [spec.get("package") or "ultralytics==8.4.208"], venv_root)
    _add_venv_site(py)
    from ultralytics import YOLO

    model = YOLO(str(run_dir / "yolo" / "train" / "weights" / "best.pt"))
    tile = int(spec["train"].get("imgsz", 640))

    def pred(tiles):
        out = []
        for k in range(0, len(tiles), 16):
            # Ultralytics reads numpy arrays as BGR (docs: "HWC format with BGR channels uint8"); our tiles are RGB.
            batch = [np.ascontiguousarray(t[..., ::-1]) for t in tiles[k : k + 16]]
            res = model.predict(batch, imgsz=tile, conf=MIN_CONF, iou=0.5, verbose=False, device=device,
                                max_det=1000)
            for r in res:
                b = r.boxes
                if b is None or len(b) == 0:
                    out.append(np.zeros((0, 6), np.float32))
                    continue
                xywh = b.xywh.cpu().numpy()
                arr = np.stack([b.cls.cpu().numpy(), xywh[:, 0], xywh[:, 1], b.conf.cpu().numpy(),
                                (xywh[:, 2] + xywh[:, 3]) / 2, np.full(len(xywh), np.nan)], 1)
                out.append(arr.astype(np.float32))
        return out

    log(f"yolo: predicting {len(recs)} fields")
    return tiled_predict(reader, recs, float(spec["train"].get("input_scale", 0.75)), tile, TILE_OVERLAP, pred,
                         wb=bool(spec["train"].get("wb", True)))


def _add_venv_site(py: str) -> None:
    import subprocess

    site = subprocess.run([py, "-c", "import site,sys;print(site.getsitepackages()[0])"], capture_output=True,
                          text=True).stdout.strip()
    if site and site not in sys.path:
        sys.path.insert(0, site)
