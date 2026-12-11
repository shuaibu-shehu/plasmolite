"""High-level API called by the standalone Kaggle notebook (one function per notebook section).

Modes (cfg["runtime"]["mode"]):
  full       real data, every stage.
  smoke      real data stages, then each GPU experiment trains for a few minutes and reports peak VRAM, crops/s and
             projected hours (the Kaggle T4 smoke run required before full runs). No evaluation.
  mini       real data, every stage of every run (train, predict, analysis, external set, robustness, commissioning,
             export) on a tiny subset for one epoch. Proves the whole path on Kaggle before long runs; the numbers
             are meaningless and the run ids carry a _MINI suffix so they can never be mistaken for results.
  synthetic  SYNTHETIC fields generated in scratch (no datasets needed): exercises every code path end to end.
"""

from __future__ import annotations

import copy
import json
import os
import subprocess
import sys
import time
from pathlib import Path

from plasmolite.pipeline import state as envmod
from plasmolite.pipeline.config import check_config, data_key, data_scope, expand_runs, seeds_for
from plasmolite.pipeline.runs import Context, execute_run
from plasmolite.pipeline.state import STATE_DIR, Ledger, find_scopes, locate, restore, run_stage
from plasmolite.utils import Deadline, atomic_write_json, log, read_json, stable_hash

_S: dict = {}


def _cfg() -> dict:
    if "cfg" not in _S:
        raise RuntimeError("call setup(cfg) first")
    return _S["cfg"]


def setup(cfg: dict, mode: str | None = None) -> dict:
    """Start the session clock, restore previous state from attached inputs, write env.txt, print a summary."""
    cfg = copy.deepcopy(cfg)
    if mode:
        cfg["runtime"]["mode"] = mode
    mode = cfg["runtime"].setdefault("mode", "full")
    probs = check_config(cfg)
    if probs:
        raise ValueError(f"config problems: {probs}")
    if mode == "synthetic":
        _make_synthetic_cfg(cfg)
    if mode == "smoke":
        for e in cfg["experiments"]:
            e.setdefault("train", {})["smoke_minutes"] = float(cfg["runtime"].get("smoke_minutes", 4))
            e["_base_id"] = e["id"]  # so ONLY_EXPERIMENTS can name the un-suffixed experiment
            e["id"] = e["id"] + "_SMOKE"
            e["splits"] = e.get("splits", ["pooled"])[:1]
    if mode == "mini":
        mc = cfg["runtime"].get("mini", {})
        for e in cfg["experiments"]:
            e.setdefault("train", {}).update({"epochs": int(mc.get("epochs", 1)), "val_every": 1,
                                              "max_train_fields": int(mc.get("max_train_fields", 240)),
                                              "max_eval_fields": int(mc.get("max_eval_fields", 60))})
            e["_base_id"] = e["id"]
            e["id"] = e["id"] + "_MINI"
            # the first experiment also runs one leave-one-site-out split so that commissioning is exercised
            e["splits"] = e.get("splits", ["pooled"])[: 2 if e is cfg["experiments"][0] else 1]
            e["seeds"] = e.get("seeds", [0])[:1]
            e.pop("seeds_by_split", None)
        cfg["eval"]["robustness"] = {"max_fields": 24, "corruptions": {"defocus": [2.0], "jpeg": [30]}}
    budget = float(cfg["runtime"].get("session_budget_h", 11.3)) * 3600
    deadline = Deadline(budget)
    work = envmod.work_dir()
    state = work / STATE_DIR
    inputs = envmod.input_roots()
    # runs are copied (small, resumable); data caches are read in place from inputs unless copy_data is set.
    # restore_listed_runs_only: copy only the listed runs and their cascade parents (external-only evaluation attaches
    # many outputs for a few runs; copying all of them could fill the 20 GB working directory)
    keep_runs = None
    if cfg["runtime"].get("restore_listed_runs_only") and cfg["runtime"].get("run_ids"):
        want = set(cfg["runtime"]["run_ids"])
        keep_runs = want | {r["parent"] for r in expand_runs(cfg) if r["run_id"] in want and r.get("parent")}
    restored = restore(state, inputs, link_only=() if cfg["runtime"].get("copy_data", False) else ("data", "external"),
                       run_ids=keep_runs)
    info = envmod.write_env_txt(state / "env.txt", {"mode": mode, "config_hash": stable_hash(cfg)})
    gpu = None
    try:
        gpu = envmod.gpu_report(cfg["runtime"].get("require_gpu"), 14.0)
    except Exception as exc:  # noqa: BLE001
        gpu = {"ok": False, "reason": str(exc), "n": 0}
    _S.update({"cfg": cfg, "deadline": deadline, "work": work, "state": state, "inputs": inputs, "gpu": gpu,
               "internet": _internet_ok()})
    log(f"PlasmoLite | mode={mode} | work={work} | inputs={[str(p) for p in inputs]}")
    log(f"python {info.get('python')} torch {info.get('v_torch')} cuda {info.get('cuda')} gpus {info.get('gpus')}")
    log(f"GPU check: {'OK' if gpu.get('ok') else 'NOT OK: ' + str(gpu.get('reason'))} | internet: {_S['internet']}")
    log(f"session budget {budget / 3600:.1f} h | restored scopes: {restored or 'none'}")
    if inputs:
        for root in inputs:
            for p in sorted(Path(root).glob("*"))[:30]:
                log(f"  input: {p}")
    atomic_write_json(state / "session.json", {"mode": mode, "started": time.time(), "restored": restored,
                                               "gpu": gpu, "internet": _S["internet"]})
    return {"mode": mode, "gpu": gpu, "restored": restored, "internet": _S["internet"]}


def _internet_ok() -> bool:
    import urllib.request

    try:
        urllib.request.urlopen("https://pypi.org/simple/pip/", timeout=6)
        return True
    except Exception:  # noqa: BLE001
        return False


def _make_synthetic_cfg(cfg: dict) -> None:
    """Shrink everything for a fast end-to-end check on SYNTHETIC data."""
    cfg["data"]["version"] = "synthetic"
    cfg["data"]["sources"] = ["synthetic"]
    cfg["data"]["splits"]["loso_sites"] = ["SYNA", "SYNB", "SYNC"]
    cfg["data"]["target_fov_px"] = 512
    cfg["data"]["external"]["sudan"]["enabled"] = False
    if "ucl" in cfg["data"]["external"]:
        cfg["data"]["external"]["ucl"]["enabled"] = False
    keep = []
    for e in cfg["experiments"]:
        if e.get("kind", "heatnet") != "heatnet" or e.get("model", {}).get("name") == "timm":
            continue
        e = copy.deepcopy(e)
        e["train"] = {**e.get("train", {}), "epochs": 2, "batch_images": 4, "crops_per_image": 2, "crop": 192,
                      "val_every": 1, "val_max_images": 8, "workers": 0, "warmup_steps": 5}
        e["splits"] = ["pooled", "loso_SYNA"]
        keep.append(e)
        break
    for c in cfg["experiments"]:  # a cascade on the kept experiment runs too (code-path check of stage 2)
        if keep and c.get("kind") == "cascade" and c.get("parent") == keep[0]["id"] and c.get("enabled", True):
            c = copy.deepcopy(c)
            c["train"] = {**c.get("train", {}), "epochs": 2, "epoch_crops": 256, "batch": 32, "floor": 0.02,
                          "min_fit": 8, "workers": 0, "warmup_steps": 2, "crop": 32}
            c["splits"], c["seeds"] = ["pooled"], seeds_for(keep[0], "pooled")[:1]
            c.pop("seeds_by_split", None)
            keep.append(c)
            break
    cfg["experiments"] = keep
    cfg["eval"]["robustness"] = {"max_fields": 6, "corruptions": {"defocus": [2.0], "jpeg": [30]}}
    cfg["eval"]["commissioning"] = {"k": [0, 3], "draws": 2}
    cfg["eval"]["analysis"] = {**cfg["eval"].get("analysis", {}), "n_boot": 50, "min_wbc": 5, "tau_boot": 200,
                               "min_neg_fields": 4}
    cfg["export"] = {**cfg.get("export", {}), "input_hw": [416, 416], "calib_fields": 4, "parity_fields": 2}
    cfg["runtime"]["workers"] = 0
    cfg["runtime"]["require_gpu"] = None


# ------------------------------------------------------------------------------------------------ data
def data() -> dict:
    """Index -> cache -> splits -> audit (CPU). Skips everything already done for this data version."""
    from plasmolite.data import prepare

    cfg, st = _cfg(), _S["state"]
    dkey = data_key(cfg)
    found = locate(data_scope(cfg), st, _S["inputs"])
    if found is not None and found != st / data_scope(cfg):
        fl = Ledger(found)
        if all(fl.is_done(s, dkey) for s in ("index", "cache", "splits", "audit")):
            log(f"data: using completed data scope from attached input (read-only): {found}")
            return {"status": "done", "audit": read_json(found / "audit" / "audit.json", default={}), "dir": str(found)}
    scope = st / data_scope(cfg)
    L = Ledger(scope)
    workers = 1 if cfg["runtime"]["mode"] == "synthetic" else max(1, min(4, os.cpu_count() or 1))
    recs = None
    if cfg["runtime"]["mode"] == "synthetic" and not L.is_done("index", dkey):
        from plasmolite.data.synthetic import make_synthetic_dataset

        recs = make_synthetic_dataset(envmod.scratch_dir() / "synthetic_fields", seed=0)
    for name, fn in (
        ("index", lambda: prepare.stage_index(scope, cfg["data"], _S["inputs"], _S["deadline"], workers, recs)),
        ("cache", lambda: prepare.stage_cache(scope, cfg["data"], _S["deadline"], workers)),
        ("splits", lambda: prepare.stage_splits(scope, cfg["data"])),
        ("audit", lambda: prepare.stage_audit(scope, cfg["data"])),
    ):
        status = run_stage(L, name, dkey, fn)
        if status in ("partial", "failed"):
            log(f"data: stopped at {name} ({status}); re-run the notebook (with this output attached) to resume")
            return {"status": status, "stage": name}
    audit = read_json(scope / "audit" / "audit.json", default={})
    for src, a in audit.get("sources", {}).items():
        log(f"  {src:10s} site={a['site']:6s} images={a['images']:5d} annotated={a['annotated_images']:5d} "
            f"patients={a['patients']} groups={a['groups']} parasites={a['parasites']} wbc={a['wbc']} "
            f"fov_ok={a['fov_ok_share']} par_d_med={a['parasite_diam_px_after_scaling'].get('median')}")
    return {"status": "done", "audit": audit}


def sudan() -> dict:
    """External evaluation set (streamed from NLM; needs internet). Safe to skip: evaluation then omits it."""
    from plasmolite.data import sudan as sd

    cfg = _cfg()
    scfg = cfg["data"]["external"].get("sudan", {})
    if not scfg.get("enabled"):
        log("sudan: disabled in config")
        return {"status": "disabled"}
    key = stable_hash([scfg, cfg["data"]["target_fov_px"], cfg["data"]["jpeg_quality"]])
    rel = f"external/sudan_{scfg.get('version') or cfg['data']['version']}"
    found = locate(rel, _S["state"], _S["inputs"])
    if found is not None and found != _S["state"] / rel and Ledger(found).is_done("ingest", key):
        log(f"sudan: using completed external cache from attached input (read-only): {found}")
        return {"status": "done", "dir": str(found)}
    scope = _S["state"] / rel
    L = Ledger(scope)
    if not L.is_done("ingest", key) and not _S["internet"]:
        log("sudan: internet is off; enable Internet in the notebook settings to stream the external set")
        return {"status": "no_internet"}
    st = run_stage(L, "ingest", key, lambda: sd.ingest(scope, cfg, envmod.scratch_dir(), _S["deadline"],
                                                        workers=max(1, min(4, os.cpu_count() or 1))))
    return {"status": st}


def ucl() -> dict:
    """External evaluation-only set: UCL thick films (CC BY-NC-SA 4.0). Streams ~282 GB (needs internet);
    a CPU session is enough. Safe to skip: external_evaluate then finds no cache and evaluates nothing."""
    from plasmolite.data import ucl as ucl_mod

    cfg = _cfg()
    ucfg = cfg["data"]["external"].get("ucl", {})
    if not ucfg.get("enabled"):
        log("ucl: disabled in config")
        return {"status": "disabled"}
    key = stable_hash([ucfg, cfg["data"]["target_fov_px"], cfg["data"]["jpeg_quality"]])
    rel = f"external/ucl_{ucfg.get('version') or cfg['data']['version']}"
    found = locate(rel, _S["state"], _S["inputs"])
    if found is not None and found != _S["state"] / rel and Ledger(found).is_done("ingest", key):
        log(f"ucl: using completed external cache from attached input (read-only): {found}")
        return {"status": "done", "dir": str(found)}
    scope = _S["state"] / rel
    L = Ledger(scope)
    if not L.is_done("ingest", key) and not _S["internet"]:
        log("ucl: internet is off; enable Internet in the notebook settings to stream the external set")
        return {"status": "no_internet"}
    st = run_stage(L, "ingest", key, lambda: ucl_mod.ingest(scope, cfg, envmod.scratch_dir(), _S["deadline"],
                                                             workers=2))
    return {"status": st}


# ------------------------------------------------------------------------------------------------ runs
def _filter_run_ids(runs: list[dict], ids: list[str] | None) -> list[dict]:
    """Keep only explicitly requested run ids (the _SMOKE / _MINI suffix of those modes is ignored)."""
    if not ids:
        return runs
    want = set(ids)
    return [r for r in runs if r["run_id"] in want
            or r["run_id"].replace("_SMOKE", "").replace("_MINI", "") in want]


def plan(only: list[str] | None = None) -> list[dict]:
    runs = _filter_run_ids(expand_runs(_cfg(), only), (_cfg().get("runtime") or {}).get("run_ids"))
    for r in runs:
        led = read_json(_S["state"] / "runs" / r["run_id"] / "ledger.json", default={}) or {}
        stages = led.get("stages", {})
        r["_status"] = "done" if (_S["state"] / "runs" / r["run_id"] / "RUN_DONE.json").exists() else \
            ",".join(f"{k}:{v.get('status')}" for k, v in stages.items()) or "new"
    return runs


def train_and_evaluate(only: list[str] | None = None, allow_cpu: bool = False) -> dict:
    """Run all pending runs: one worker process per visible GPU (T4 x2 -> two runs in parallel)."""
    cfg = _cfg()
    dd = locate(data_scope(cfg), _S["state"], _S["inputs"])
    if dd is None or not Ledger(dd).is_done("splits", data_key(cfg)):
        log("train/eval: the data stages have not completed for this data version; run nb.data() first "
            "(or attach an output that contains them)")
        return {"status": "no_data"}
    runs = [r for r in plan(only) if r["_status"] != "done"]
    if not runs:
        log("train/eval: nothing to do (all runs done)")
        return {"pending": 0}
    if not _S["internet"]:
        skipped = [r["run_id"] for r in runs if r.get("needs_internet")]
        runs = [r for r in runs if not r.get("needs_internet")]
        if skipped:
            log(f"train/eval: internet off -> skipping {skipped}")
    gpu = _S["gpu"] or {}
    synthetic = cfg["runtime"]["mode"] == "synthetic"
    if not gpu.get("ok") and not (allow_cpu or synthetic):
        log(f"train/eval: GPU check failed ({gpu.get('reason')}). Data stages are saved; re-run with "
            "Accelerator = GPU T4 x2 and this version's output attached to continue.")
        return {"pending": len(runs), "status": "no_gpu"}
    n_gpu = gpu.get("n", 0) if gpu.get("ok") else 0
    if n_gpu <= 1:
        ctx = Context(cfg, _S["work"], _S["inputs"], _S["deadline"], "cuda:0" if n_gpu else "cpu")
        results = {}
        margin = float(cfg["runtime"].get("deadline_margin_min", 20)) * 60
        for r in runs:
            if ctx.deadline.expired(margin_s=margin):
                log("train/eval: session deadline reached; remaining runs continue in the next session")
                break
            try:
                results[r["run_id"]] = execute_run(r, ctx)
            except Exception as exc:  # noqa: BLE001 - keep going so other runs and the outputs survive
                log(f"train/eval: run {r['run_id']} crashed: {type(exc).__name__}: {exc}")
                results[r["run_id"]] = "failed"
        return {"results": results}
    return _multi_gpu(runs, n_gpu)


def _run_load(r: dict, split_sizes: dict) -> float:
    """Relative training load: epochs x train fields x a throughput factor per model family."""
    # RF-DETR is slow enough that the scheduler gives it a GPU of its own; the cascade is mining plus a short training
    fam = {"heatnet": 1.0, "yolo": 1.24, "rfdetr": 12.0, "cascade": 0.75}.get(r["kind"], 1.0)
    if r["kind"] == "heatnet" and (r.get("model") or {}).get("name") == "timm":
        fam = 0.76
    return fam * float(r["train"].get("epochs", 1)) * max(1, int(split_sizes.get(r["split"], 1)))


def _split_train_sizes() -> dict:
    d = locate(data_scope(_cfg()), _S["state"], _S["inputs"])
    sizes: dict = {}
    if d is not None:
        for p in (d / "splits").glob("*.json"):
            sp = read_json(p, default={}) or {}
            if "train" in sp:
                sizes[p.stem] = len(sp["train"])
    return sizes


def assign_queues(runs: list[dict], est: dict[str, float], n_gpu: int) -> tuple[list[list[str]], list[float]]:
    """Split pending runs over the GPUs by load; within a GPU the config order (= priority) decides what runs first."""
    loads, queues = [0.0] * n_gpu, [[] for _ in range(n_gpu)]
    # longest-processing-time first, so that no GPU's queue runs past the 12 h session limit
    for r in sorted(runs, key=lambda x: est[x["run_id"]], reverse=True):
        g = min(range(n_gpu), key=lambda i: loads[i])
        queues[g].append(r["run_id"])
        loads[g] += est[r["run_id"]]
    # a second-stage run needs its parent's checkpoint: when the parent is pending in this session, queue it behind the parent
    where = {rid: g for g, q in enumerate(queues) for rid in q}
    for r in runs:
        par = r.get("parent")
        if par in where and where[r["run_id"]] != where[par]:
            queues[where[r["run_id"]]].remove(r["run_id"])
            queues[where[par]].append(r["run_id"])
            loads[where[r["run_id"]]] -= est[r["run_id"]]
            loads[where[par]] += est[r["run_id"]]
            where[r["run_id"]] = where[par]
    priority = {r["run_id"]: i for i, r in enumerate(runs)}
    for q in queues:
        q.sort(key=lambda rid: (priority[rid]))
    for q in queues:  # a parent always precedes its cascade, whatever the config order
        for r in runs:
            if r.get("parent") in q and r["run_id"] in q and q.index(r["run_id"]) < q.index(r["parent"]):
                q.remove(r["run_id"])
                q.insert(q.index(r["parent"]) + 1, r["run_id"])
    return queues, loads


def external_evaluate(name: str = "ucl", only: list[str] | None = None, allow_cpu: bool = False) -> dict:
    """Evaluate FINISHED runs (RUN_IDS) on an additional external set with their frozen analyses.

    Nothing is trained or refitted: each run gets only predict_<name> and evaluate_<name> (runs.evaluate_external).
    Unfinished runs are listed and left alone. One worker per GPU, as for training."""
    cfg = _cfg()
    sc = (cfg["data"].get("external") or {}).get(name, {})
    if not sc.get("enabled"):
        log(f"external[{name}]: disabled in config")
        return {"status": "disabled"}
    rel = f"external/{name}_{sc.get('version') or cfg['data']['version']}"
    if locate(rel, _S["state"], _S["inputs"]) is None:
        log(f"external[{name}]: no {rel} cache; attach the ingest output (or run its ingest stage first)")
        return {"status": "no_external"}
    runs = plan(only)
    done = [r for r in runs if r["_status"] == "done"]
    left = [r["run_id"] for r in runs if r["_status"] != "done"]
    if left:
        log(f"external[{name}]: not finished, NOT evaluated: {left}")
    if not _S["internet"]:
        skipped = [r["run_id"] for r in done if r.get("needs_internet")]
        done = [r for r in done if not r.get("needs_internet")]
        if skipped:
            log(f"external[{name}]: internet off -> skipping {skipped} (their environments need pip)")
    if not done:
        return {"status": "nothing_to_do", "not_finished": left}
    gpu = _S["gpu"] or {}
    if not gpu.get("ok") and not (allow_cpu or cfg["runtime"]["mode"] == "synthetic"):
        log(f"external[{name}]: GPU check failed ({gpu.get('reason')}); nothing evaluated")
        return {"status": "no_gpu"}
    n_gpu = gpu.get("n", 0) if gpu.get("ok") else 0
    if n_gpu <= 1:
        from plasmolite.pipeline.runs import evaluate_external

        ctx = Context(cfg, _S["work"], _S["inputs"], _S["deadline"], "cuda:0" if n_gpu else "cpu")
        margin = float(cfg["runtime"].get("deadline_margin_min", 20)) * 60
        res = {}
        for r in done:
            if ctx.deadline.expired(margin_s=margin):
                log(f"external[{name}]: session deadline reached; the rest continue in the next session")
                break
            try:
                res[r["run_id"]] = evaluate_external(r, ctx, name)
            except Exception as exc:  # noqa: BLE001
                log(f"external[{name}]: {r['run_id']} crashed: {type(exc).__name__}: {exc}")
                res[r["run_id"]] = "failed"
        out = {"results": res}
    else:
        out = _multi_gpu(done, n_gpu, external=name)
    status = {r["run_id"]: (read_json(_S["state"] / "runs" / r["run_id"] / "ledger.json", default={}) or {})
              .get("stages", {}).get(f"evaluate_{name}", {}).get("status", "missing") for r in done}
    for rid, s in status.items():
        log(f"external[{name}]: {rid:45s} evaluate_{name}: {s}")
    out["evaluated"] = status
    out["not_finished"] = left
    return out


def _external_load(r: dict) -> float:
    """Relative inference cost on an external set (RF-DETR predicts tile by tile; YOLO tiles; HeatNet is one pass)."""
    if r["kind"] == "heatnet":
        return 1.2 if (r.get("model") or {}).get("name") == "timm" else 1.0
    return {"cascade": 1.4, "yolo": 2.5, "rfdetr": 8.0}.get(r["kind"], 1.0)


def _multi_gpu(runs: list[dict], n_gpu: int, external: str | None = None) -> dict:
    cfg, st = _cfg(), _S["state"]
    if external:
        est = {r["run_id"]: _external_load(r) for r in runs}
    else:
        sizes = _split_train_sizes()
        est = {r["run_id"]: _run_load(r, sizes) for r in runs}
    queues, loads = assign_queues(runs, est, n_gpu)
    log("load balance: " + ", ".join(f"gpu{g}~{loads[g]:.0f} units" for g in range(n_gpu)))
    src_root = str(Path(__file__).resolve().parents[2])
    (st / "logs").mkdir(parents=True, exist_ok=True)
    margin = float(cfg["runtime"].get("deadline_margin_min", 20)) * 60

    def launch(g: int, run_ids: list[str]):
        spec = {"cfg": cfg, "run_ids": run_ids, "deadline_ts": _S["deadline"].start + _S["deadline"].budget_s,
                "work": str(_S["work"]), "inputs": [str(p) for p in _S["inputs"]], "device": "cuda:0",
                "external": external}
        spec_path = st / "logs" / f"worker_{g}.json"
        spec_path.write_text(json.dumps(spec), encoding="utf-8")
        logf = open(st / "logs" / f"worker_gpu{g}.log", "a", encoding="utf-8")
        env = {**os.environ, "CUDA_VISIBLE_DEVICES": str(g), "PYTHONPATH": src_root + os.pathsep +
               os.environ.get("PYTHONPATH", ""), "PYTHONUNBUFFERED": "1"}
        proc = subprocess.Popen([sys.executable, "-m", "plasmolite.pipeline.runs", str(spec_path)], stdout=logf,
                                stderr=subprocess.STDOUT, env=env)
        log(f"gpu{g}: {run_ids}")
        return {"g": g, "p": proc, "logf": logf, "path": st / "logs" / f"worker_gpu{g}.log", "queue": run_ids}

    workers = {g: launch(g, q) for g, q in enumerate(queues) if q}
    offsets = {g: 0 for g in workers}
    crashes: dict[int, list] = {g: [] for g in workers}
    while workers:
        time.sleep(30)
        for g, w in list(workers.items()):
            try:
                with open(w["path"], encoding="utf-8", errors="replace") as fh:
                    fh.seek(offsets[g])
                    new = fh.read()
                    offsets[g] = fh.tell()
                for line in new.strip().splitlines()[-6:]:
                    print(f"[gpu{g}] {line}", flush=True)
            except OSError:
                pass
            rc = w["p"].poll()
            if rc is None:
                continue
            w["logf"].close()
            del workers[g]
            if rc == 0:
                continue
            # the worker process died (native crash or out-of-memory kill): keep the runs queued behind the active one
            marker = st / "logs" / f"worker_{g}.current"
            active = marker.read_text(encoding="utf-8").strip() if marker.exists() else None
            marker.unlink(missing_ok=True)
            crashes[g].append({"returncode": rc, "active_run": active})
            rest = w["queue"][w["queue"].index(active) + 1:] if active in w["queue"] else []
            if external:  # every run here already has RUN_DONE: what is left is what lacks the external evaluation
                rest = [r for r in rest if not _stage_done(st / "runs" / r, f"evaluate_{external}")]
            else:
                rest = [r for r in rest if not (st / "runs" / r / "RUN_DONE.json").exists()]
            log(f"gpu{g}: worker exited with code {rc} while running {active}; "
                f"{'relaunching with ' + str(rest) if rest else 'nothing left in its queue'}")
            if rest and len(crashes[g]) <= 3 and not _S["deadline"].expired(margin_s=margin):
                workers[g] = launch(g, rest)
    return {"workers": {g: (c or 0) for g, c in crashes.items()}}


def _stage_done(run_dir: Path, stage: str) -> bool:
    led = read_json(run_dir / "ledger.json", default={}) or {}
    return (led.get("stages", {}).get(stage) or {}).get("status") == "done"


def report() -> str:
    from plasmolite.report.compare import build_report

    text = build_report(_S["state"])
    print(text)
    return text


def summary() -> dict:
    """Ledger overview + what happens on the next run."""
    st = _S["state"]
    out = {}
    for led in sorted(st.rglob("ledger.json")):
        d = read_json(led, default={}) or {}
        scope = led.parent.relative_to(st).as_posix()
        out[scope] = {k: v.get("status") for k, v in d.get("stages", {}).items()}
    for scope, stages in out.items():
        log(f"{scope:45s} {stages}")
    pending = [r["run_id"] for r in plan() if r["_status"] != "done"]
    log(f"pending runs: {pending or 'none'}")
    log(f"time used this session: {_S['deadline'].elapsed() / 3600:.2f} h")
    if pending:
        log("NEXT: re-run this notebook with its latest output attached (Add Input -> Your Work -> this notebook). "
            "Finished stages, epochs and runs are skipped; training resumes from the last checkpoint.")
    atomic_write_json(st / "SUMMARY.json", {"scopes": out, "pending": pending, "time": time.time()})
    return out


__all__ = ["setup", "data", "sudan", "ucl", "plan", "train_and_evaluate", "external_evaluate", "report", "summary",
           "find_scopes", "locate", "Ledger", "run_stage", "STATE_DIR"]
