"""Resumable training loop for HeatNet-family models (one GPU, fp16 autocast + GradScaler).

Resume contract: `ckpt_last.pt` holds model, EMA, optimiser, scaler, RNG states, epoch and step-in-epoch. It is
written atomically every `ckpt_every_s` seconds, at each epoch end and before a graceful stop. Finished epochs are
never repeated; a mid-epoch resume replays exactly the remaining batches (deterministic epoch order).
"""

from __future__ import annotations

import copy
import math
import random
import time
from pathlib import Path

import numpy as np
import torch

from plasmolite.data.cache import CLS_PARASITE, CLS_WBC, CacheReader
from plasmolite.eval.metrics import collect, summarize
from plasmolite.infer import predict
from plasmolite.model import build_model, count_params
from plasmolite.preprocess import white_balance
from plasmolite.train.data import (
    FieldCrops,
    OffsetSampler,
    augment_batch,
    balance_weights,
    collate,
    detection_losses,
    epoch_order,
    lr_at,
    render_targets,
)
from plasmolite.utils import Deadline, Heartbeat, atomic_torch_save, atomic_write_json, log

DEFAULT_TRAIN = {
    "epochs": 30,
    "batch_images": 8,
    "crops_per_image": 4,
    "crop": 384,
    "lr": 3e-3,
    "weight_decay": 1e-4,
    "warmup_steps": 300,
    "ema": 0.999,
    "fp16": True,
    "input_scale": 0.75,
    "scale_jitter": [0.8, 1.25],
    "pos_frac": 0.7,
    "wb": True,
    "aug": {"geometric": True, "photometric": True, "color": True, "stain": True, "blur": 0.3, "noise": 0.3},
    "jpeg_p": 0.15,
    "balance": "site",
    "loss_weights": {"heat": 1.0, "off": 1.0, "size": 0.2, "species": 0.5},
    "grad_clip": 10.0,
    "val_every": 2,
    "val_max_images": 300,
    "ckpt_every_s": 600,
    "workers": 3,
    "seed": 0,
    "smoke_minutes": 0,
}


class EMA:
    def __init__(self, model: torch.nn.Module, decay: float) -> None:
        self.shadow = copy.deepcopy(model).eval()
        for p in self.shadow.parameters():
            p.requires_grad_(False)
        self.decay, self.updates = decay, 0

    @torch.no_grad()
    def update(self, model: torch.nn.Module) -> None:
        self.updates += 1
        d = self.decay * (1 - math.exp(-self.updates / 2000))
        for (_, e), (_, v) in zip(self.shadow.state_dict().items(), model.state_dict().items()):
            if e.dtype.is_floating_point:
                e.mul_(d).add_(v.detach(), alpha=1 - d)
            else:
                e.copy_(v)


def seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed % (2**32))  # noqa: NPY002 - legacy global RNG used by some libraries
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def _rng_state(gen: torch.Generator) -> dict:
    st = {
        "py": random.getstate(),
        "np": np.random.get_state(),  # noqa: NPY002 - legacy global RNG used by some libraries
        "torch": torch.get_rng_state(),
        "gen": gen.get_state(),
    }
    if torch.cuda.is_available():
        st["cuda"] = torch.cuda.get_rng_state_all()
    return st


def _set_rng_state(st: dict, gen: torch.Generator) -> None:
    random.setstate(st["py"])
    np.random.set_state(st["np"])  # noqa: NPY002
    torch.set_rng_state(st["torch"])
    gen.set_state(st["gen"])
    if "cuda" in st and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(st["cuda"])


@torch.no_grad()
def quick_val(model: torch.nn.Module, reader: CacheReader, recs: list[dict], cfg: dict, device) -> dict:
    """Mean per-site AP on (a fixed subset of) validation fields; used only for checkpoint selection.

    Sites weigh equally, so that the site with the most labels does not select the checkpoint alone."""
    pack = predict(model, reader, recs, cfg["input_scale"], cfg["wb"], device, workers=cfg["workers"],
                   fp16=cfg["fp16"])
    out = {}
    sites: dict[str, list[dict]] = {}
    for rec in recs:
        sites.setdefault(rec["site"], []).append(rec)
    for cls, name, r in ((CLS_PARASITE, "par", 8.0), (CLS_WBC, "wbc", 16.0)):
        aps = {}
        for site, rs in sorted(sites.items()):
            c = collect(pack, rs, cls, r)
            if c["n_gt"]:
                aps[site] = summarize(c, 0.0)["AP"]
        out[f"AP_{name}"] = float(np.mean(list(aps.values()))) if aps else float("nan")
        out[f"AP_{name}_by_site"] = aps
    ap_p = out["AP_par"] if out["AP_par"] == out["AP_par"] else 0.0
    ap_w = out["AP_wbc"] if out["AP_wbc"] == out["AP_wbc"] else 0.0
    out["score"] = ap_p + 0.2 * ap_w
    return out


def train_run(run_dir: Path, model_cfg: dict, train_cfg: dict, reader: CacheReader, train_recs: list[dict],
              val_recs: list[dict], device: str | torch.device, deadline: Deadline | None = None) -> str:
    """Train (or resume). Returns 'done', 'partial' (deadline/smoke stop) — never raises on a deadline."""
    cfg = {**DEFAULT_TRAIN, **train_cfg}
    cfg["aug"] = {**DEFAULT_TRAIN["aug"], **train_cfg.get("aug", {})}
    run_dir.mkdir(parents=True, exist_ok=True)
    dev = torch.device(device)
    seed_all(int(cfg["seed"]))
    if dev.type == "cuda":
        torch.backends.cudnn.benchmark = True
    model = build_model(model_cfg).to(dev)
    if dev.type == "cuda":
        model = model.to(memory_format=torch.channels_last)
    ema = EMA(model, float(cfg["ema"]))
    opt = torch.optim.AdamW(model.parameters(), lr=float(cfg["lr"]), weight_decay=float(cfg["weight_decay"]))
    use_amp = bool(cfg["fp16"]) and dev.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    gen = torch.Generator().manual_seed(int(cfg["seed"]) + 17)

    idx_by_id = {r["id"]: i for i, r in enumerate(reader.records)}
    tr_idx = [idx_by_id[r["id"]] for r in train_recs]
    weights = balance_weights(train_recs, cfg["balance"]) if cfg.get("balance") else None
    ds = FieldCrops(reader, tr_idx, cfg["crop"], cfg["input_scale"], tuple(cfg["scale_jitter"]), cfg["pos_frac"],
                    cfg["crops_per_image"], seed=int(cfg["seed"]), jpeg_p=float(cfg["jpeg_p"]))
    n_img = len(tr_idx)
    steps_per_epoch = max(1, n_img // int(cfg["batch_images"]))
    total_steps = steps_per_epoch * int(cfg["epochs"])
    vrng = np.random.default_rng(int(cfg["seed"]) + 3)
    val_sub = list(vrng.permutation(len(val_recs))[: int(cfg["val_max_images"])])
    val_sub = [val_recs[i] for i in sorted(val_sub)]

    state = {"epoch": 0, "step_in_epoch": 0, "global_step": 0, "best": -1.0, "history": [], "skipped_steps": 0,
             "train_seconds": 0.0}
    ck = run_dir / "ckpt_last.pt"
    if ck.exists():
        blob = torch.load(ck, map_location=dev, weights_only=False)
        model.load_state_dict(blob["model"])
        ema.shadow.load_state_dict(blob["ema"])
        ema.updates = blob.get("ema_updates", 0)
        opt.load_state_dict(blob["opt"])
        scaler.load_state_dict(blob["scaler"])
        _set_rng_state(blob["rng"], gen)
        state.update(blob["state"])
        log(f"resume: epoch {state['epoch']} step {state['step_in_epoch']} (global {state['global_step']})")
    if state["epoch"] >= int(cfg["epochs"]):
        log("train: all epochs already completed")
        return "done"
    log(f"train: params={count_params(model):,} images={n_img} steps/epoch={steps_per_epoch} total={total_steps} "
        f"crop={cfg['crop']} batch={cfg['batch_images']}x{cfg['crops_per_image']} amp={use_amp}")

    def save(tag: str = "last") -> None:
        blob = {"model": model.state_dict(), "ema": ema.shadow.state_dict(), "ema_updates": ema.updates,
                "opt": opt.state_dict(), "scaler": scaler.state_dict(), "rng": _rng_state(gen), "state": state,
                "model_cfg": model_cfg, "train_cfg": cfg}
        atomic_torch_save(blob, run_dir / f"ckpt_{tag}.pt")

    hb = Heartbeat(45, "train")
    t_session = time.time()
    last_ck = time.time()
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(dev)
    smoke_s = float(cfg.get("smoke_minutes") or 0) * 60
    crops_seen, t_rate = 0, time.time()
    while state["epoch"] < int(cfg["epochs"]):
        ep = state["epoch"]
        order = epoch_order(n_img, weights, int(cfg["seed"]), ep)
        ds.set_order(order, ep)
        start = state["step_in_epoch"] * int(cfg["batch_images"])
        dl = torch.utils.data.DataLoader(ds, batch_size=int(cfg["batch_images"]),
                                         sampler=OffsetSampler(len(order), start), num_workers=int(cfg["workers"]),
                                         collate_fn=collate, pin_memory=dev.type == "cuda", drop_last=True,
                                         persistent_workers=False, prefetch_factor=4 if int(cfg["workers"]) else None)
        model.train()
        sums: dict[str, float] = {}
        n_steps = 0
        for imgs, objs, cm in dl:
            x = imgs.to(dev, non_blocking=True).permute(0, 3, 1, 2).float().div_(255.0)
            objs, cm = objs.to(dev), cm.to(dev)
            x, objs = augment_batch(x, objs, gen, cfg["aug"])
            if cfg["wb"]:
                x = white_balance(x)
            if dev.type == "cuda":
                x = x.contiguous(memory_format=torch.channels_last)
            for g in opt.param_groups:
                g["lr"] = lr_at(state["global_step"], total_steps, float(cfg["lr"]), int(cfg["warmup_steps"]))
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
                out = model(x)
            tgt = render_targets(objs, out["heat"].shape[-2:], model.stride)
            losses = detection_losses(out, tgt, cm, cfg["loss_weights"])
            opt.zero_grad(set_to_none=True)
            scaler.scale(losses["total"]).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), float(cfg["grad_clip"]))
            before = scaler.get_scale() if use_amp else 1.0
            scaler.step(opt)
            scaler.update()
            if use_amp and scaler.get_scale() < before:
                state["skipped_steps"] += 1
            ema.update(model)
            state["global_step"] += 1
            state["step_in_epoch"] += 1
            n_steps += 1
            crops_seen += x.shape[0]
            for k, v in losses.items():
                sums[k] = sums.get(k, 0.0) + float(v.detach())

            def _msg(ep=ep, sums=sums, n_steps=n_steps, crops_seen=crops_seen):
                el = time.time() - t_rate
                rate = crops_seen / max(el, 1e-6)
                step_s = el / max(n_steps, 1)
                proj_h = step_s * (total_steps - state["global_step"]) / 3600
                vram = torch.cuda.max_memory_allocated(dev) / 1e9 if dev.type == "cuda" else 0.0
                return (f"ep {ep} step {state['step_in_epoch']}/{steps_per_epoch} loss {sums['total'] / n_steps:.4f} "
                        f"(heat {sums['heat'] / n_steps:.4f}) crops/s {rate:.1f} peakVRAM {vram:.2f}GB "
                        f"scale {scaler.get_scale() if use_amp else 1:.0f} skipped {state['skipped_steps']} "
                        f"remaining~{proj_h:.2f}h")

            hb.beat(_msg)
            now = time.time()
            if now - last_ck > float(cfg["ckpt_every_s"]):
                state["train_seconds"] += now - t_session
                t_session = now
                save()
                last_ck = now
            if smoke_s and now - t_rate > smoke_s:
                hb.beat(_msg, force=True)
                state["train_seconds"] += now - t_session
                save()
                proj = (now - t_rate) / max(n_steps, 1) * total_steps / 3600
                atomic_write_json(run_dir / "smoke.json", {"projected_total_hours": proj, "steps": n_steps,
                                                           "crops_per_s": crops_seen / (now - t_rate),
                                                           "peak_vram_gb": torch.cuda.max_memory_allocated(dev) / 1e9
                                                           if dev.type == "cuda" else 0.0})
                log(f"SMOKE stop: projected total training hours = {proj:.2f}")
                return "partial"
            if deadline is not None and deadline.expired(margin_s=float(cfg.get("deadline_margin_s", 900))):
                state["train_seconds"] += now - t_session
                save()
                log("train: session deadline reached; checkpoint saved, stopping gracefully (resumable)")
                return "partial"
        # epoch end
        state["epoch"] += 1
        state["step_in_epoch"] = 0
        rec = {"epoch": ep, **{k: v / max(n_steps, 1) for k, v in sums.items()}, "lr": opt.param_groups[0]["lr"]}
        if val_sub and (state["epoch"] % int(cfg["val_every"]) == 0 or state["epoch"] == int(cfg["epochs"])):
            v = quick_val(ema.shadow, reader, val_sub, cfg, dev)
            rec.update({f"val_{k}": val for k, val in v.items()})
            if v["score"] > state["best"]:
                state["best"] = v["score"]
                atomic_torch_save({"ema": ema.shadow.state_dict(), "model_cfg": model_cfg, "epoch": ep, "val": v},
                                  run_dir / "best_ema.pt")
            log(f"val ep {ep}: {v}")
        state["history"].append(rec)
        now = time.time()
        state["train_seconds"] += now - t_session
        t_session = now
        save()
        last_ck = now
        atomic_write_json(run_dir / "history.json", state["history"])
    atomic_torch_save({"ema": ema.shadow.state_dict(), "model_cfg": model_cfg, "epoch": state["epoch"] - 1},
                      run_dir / "final_ema.pt")
    if not (run_dir / "best_ema.pt").exists():
        atomic_torch_save({"ema": ema.shadow.state_dict(), "model_cfg": model_cfg, "epoch": state["epoch"] - 1},
                          run_dir / "best_ema.pt")
    atomic_write_json(run_dir / "train_summary.json", {
        "epochs": state["epoch"], "best_val_score": state["best"], "skipped_steps": state["skipped_steps"],
        "train_hours": state["train_seconds"] / 3600, "params": count_params(model),
        "peak_vram_gb": torch.cuda.max_memory_allocated(dev) / 1e9 if dev.type == "cuda" else 0.0})
    return "done"


def load_trained(run_dir: Path, device, which: str = "best_ema") -> torch.nn.Module:
    blob = torch.load(run_dir / f"{which}.pt", map_location="cpu", weights_only=False)
    model = build_model(blob["model_cfg"])
    model.load_state_dict(blob["ema"])
    return model.to(device).eval()
