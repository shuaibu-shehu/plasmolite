"""Execute one run (experiment x split x seed) as a chain of resumable stages with its own ledger.

Stages: train -> predict_val -> fit_analysis -> predict_test -> evaluate_test -> predict/evaluate external (Sudan)
-> robustness -> commissioning -> export. The test set is predicted once by the frozen model and evaluated with the
validation-fitted analysis; a different analysis hash on an existing test evaluation is kept and logged (never hidden).
"""

from __future__ import annotations

import json
import sys
import time
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from plasmolite.data.cache import CacheReader
from plasmolite.eval.analyze import evaluate, fit_analysis
from plasmolite.infer import load_pack, predict, save_pack
from plasmolite.pipeline.config import data_scope, expand_runs
from plasmolite.pipeline.state import STATE_DIR, Ledger, locate, run_stage
from plasmolite.utils import Deadline, atomic_write_json, log, read_json, stable_hash

# ======================================================================
# Execute one run (experiment x split x seed) as a chain of resumable stages with its own ledger.
#
# Stages: train -> predict_val -> fit_analysis -> predict_test -> evaluate_test -> predict/evaluate external (Sudan)
# -> robustness -> commissioning -> export. The test set is predicted once by the frozen model and evaluated with the
# validation-fitted analysis; a different analysis hash on an existing test evaluation is kept and logged (never hidden).
# ======================================================================

@dataclass
class Context:
    cfg: dict
    work: Path
    inputs: list[Path]
    deadline: Deadline
    device: str = "cuda:0"
    _cache: dict = field(default_factory=dict)

    @property
    def state(self) -> Path:
        return self.work / STATE_DIR

    def data_dir(self) -> Path:
        d = locate(data_scope(self.cfg), self.state, self.inputs)
        if d is None or not (d / "cache" / "index.jsonl").exists():
            raise RuntimeError(f"data scope {data_scope(self.cfg)} not found; run the data stages first")
        return d

    def reader(self) -> CacheReader:
        if "reader" not in self._cache:
            self._cache["reader"] = CacheReader(self.data_dir() / "cache")
        return self._cache["reader"]

    def split(self, name: str) -> dict:
        key = f"split:{name}"
        if key not in self._cache:
            sp = read_json(self.data_dir() / "splits" / f"{name}.json")
            if sp is None:
                raise RuntimeError(f"split {name} missing")
            self._cache[key] = sp
        return self._cache[key]

    def external_reader(self, name: str = "sudan") -> CacheReader | None:
        key = f"ext:{name}"
        if key not in self._cache:
            sc = (self.cfg["data"].get("external") or {}).get(name, {})
            ver = sc.get("version") or self.cfg["data"]["version"]
            d = locate(f"external/{name}_{ver}", self.state, self.inputs)
            ok = d is not None and (d / "cache" / "index.jsonl").exists()
            self._cache[key] = CacheReader(d / "cache") if ok else None
        return self._cache[key]


def _recs(ctx: Context, ids: list[str]) -> list[dict]:
    r = ctx.reader()
    return [r.records[r.by_id[i]] for i in ids if i in r.by_id]


def _subsample(recs: list[dict], n, seed: int = 0) -> list[dict]:
    """At most n records, drawn evenly across sites (mini mode only; n falsy -> unchanged)."""
    n = int(n or 0)
    if not n or len(recs) <= n:
        return recs
    by_site: dict[str, list[dict]] = {}
    for r in recs:
        by_site.setdefault(r["site"], []).append(r)
    rng = np.random.default_rng([int(seed), 31337])
    quota, out = -(-n // len(by_site)), []
    for site in sorted(by_site):
        rs = by_site[site]
        idx = sorted(rng.choice(len(rs), size=min(quota, len(rs)), replace=False).tolist())
        out.extend(rs[i] for i in idx)
    return out[:n]


def _trainable(recs: list[dict]) -> list[dict]:
    return [r for r in recs if r.get("annotated") and r.get("ann_classes")]


def excluded_sites(run: dict) -> set[str]:
    """Sites left out of training and validation (train.exclude_sites); the test partition is never filtered."""
    return {str(x) for x in (run["train"].get("exclude_sites") or [])}


def keep_sites(run: dict, recs: list[dict]) -> list[dict]:
    ex = excluded_sites(run)
    return [r for r in recs if r.get("site") not in ex] if ex else recs


def tiles_name(run: dict) -> str:
    """Scratch folder of a baseline's tiles: runs that see different training sites never share tiles, and neither do
    seeds (the seed draws which background tiles are kept, and two seeds may export at once on the two GPUs). Seed 0
    keeps the name earlier runs used."""
    ex = excluded_sites(run)
    seed = int(run.get("seed") or 0)
    return (f"tiles_{run['split']}_{_scale(run):.2f}_{'coco' if run['kind'] == 'rfdetr' else 'yolo'}_wb{int(_wb(run))}"
            + (f"_no{'-'.join(sorted(ex))}" if ex else "") + (f"_s{seed}" if seed else ""))


def _wb(run: dict) -> bool:
    return bool(run["train"].get("wb", True))


def _scale(run: dict) -> float:
    return float(run["train"].get("input_scale", 0.75))


def _model(run_dir: Path, run: dict, ctx: Context):
    from plasmolite.train.loop import load_trained

    return load_trained(run_dir, ctx.device)


def _predict_fn(run: dict, run_dir: Path, ctx: Context):
    """Return f(reader, recs, corrupt=None) -> pack for this run's model family."""
    kind = run["kind"]
    if kind == "heatnet":
        model = _model(run_dir, run, ctx)
        return lambda reader, recs, corrupt=None: predict(model, reader, recs, _scale(run), _wb(run), ctx.device,
                                                          workers=int(ctx.cfg["runtime"].get("workers", 3)),
                                                          corrupt=corrupt)
    if kind == "cascade":  # frozen parent HeatNet + verifier; same pack format, parasite scores re-estimated
        from plasmolite import second_stage

        model, verifier, blob = second_stage.load(run_dir, _parent_dir(run, ctx), ctx.device)
        return lambda reader, recs, corrupt=None: second_stage.predict(
            model, verifier, blob, reader, recs, _scale(run), _wb(run), ctx.device,
            workers=int(ctx.cfg["runtime"].get("workers", 3)), corrupt=corrupt)
    venv_root = _venv_root(ctx)
    if kind == "yolo":
        from plasmolite.baselines import yolo

        return lambda reader, recs, corrupt=None: yolo.predict(run_dir, reader, recs, run, venv_root, ctx.device)
    if kind == "rfdetr":
        from plasmolite.baselines import rfdetr_baseline

        return lambda reader, recs, corrupt=None: rfdetr_baseline.predict(run_dir, reader, recs, run, venv_root)
    raise ValueError(kind)


def _parent_dir(run: dict, ctx: Context) -> Path:
    return ctx.state / "runs" / run["parent"]


def _venv_root(ctx: Context) -> Path:
    from plasmolite.pipeline.state import scratch_dir

    return scratch_dir() / "venvs"


def _train(run: dict, run_dir: Path, ctx: Context, sp: dict):
    kind = run["kind"]
    tr = _subsample(_trainable(keep_sites(run, _recs(ctx, sp["train"]))), run["train"].get("max_train_fields"), run["seed"])
    va = _subsample(_trainable(keep_sites(run, _recs(ctx, sp["val"]))), run["train"].get("max_eval_fields"), run["seed"])
    if not tr or not va:
        raise RuntimeError(f"{run['run_id']}: no training or validation fields left after excluding "
                           f"{sorted(excluded_sites(run))}")
    if kind == "heatnet":
        from plasmolite.train.loop import train_run

        t = dict(run["train"])
        t["deadline_margin_s"] = float(ctx.cfg["runtime"].get("deadline_margin_min", 20)) * 60
        t.setdefault("workers", int(ctx.cfg["runtime"].get("workers", 3)))
        return train_run(run_dir, run["model"], t, ctx.reader(), tr, va, ctx.device, ctx.deadline)
    if kind == "cascade":  # validation fields are not used here: selection happens on held-out training groups
        from plasmolite import second_stage

        return second_stage.train(run, run_dir, _parent_dir(run, ctx), ctx.reader(), tr, ctx.device,
                             ctx.cfg.get("eval", {}).get("analysis", {}), int(ctx.cfg["runtime"].get("workers", 3)))
    from plasmolite.baselines.common import export_tiles
    from plasmolite.pipeline.state import scratch_dir

    # tiles are derived, regenerable and large: keep them in scratch (not in the persisted output)
    tiles = scratch_dir() / "baseline_data" / tiles_name(run)
    export_tiles(ctx.reader(), {"train": tr, "val": va}, tiles, _scale(run), coco=kind == "rfdetr",
                 seed=int(run["seed"]), wb=_wb(run))
    if kind == "yolo":
        from plasmolite.baselines import yolo

        return yolo.train(run_dir, tiles, run, _venv_root(ctx), ctx.deadline)
    from plasmolite.baselines import rfdetr_baseline

    return rfdetr_baseline.train(run_dir, tiles, run, _venv_root(ctx), ctx.deadline)


def execute_run(run: dict, ctx: Context) -> str:
    """Run every stage of one run. Returns 'done', 'partial' (deadline) or 'failed'."""
    run_dir = ctx.state / "runs" / run["run_id"]
    run_dir.mkdir(parents=True, exist_ok=True)
    atomic_write_json(run_dir / "run.json", run)
    L = Ledger(run_dir)
    sp = ctx.split(run["split"])
    a_cfg = ctx.cfg.get("eval", {}).get("analysis", {})
    t0 = time.time()

    st = run_stage(L, "train", run["key"], lambda: _train(run, run_dir, ctx, sp))
    if st in ("partial", "failed"):
        return st
    pred = None

    def get_pred():
        nonlocal pred
        if pred is None:
            pred = _predict_fn(run, run_dir, ctx)
        return pred

    cap = run["train"].get("max_eval_fields")  # mini mode only
    val_all = _subsample(keep_sites(run, _recs(ctx, sp["val"])), cap, run["seed"])  # thresholds fitted on training sites
    test_all = _subsample(_recs(ctx, sp["test"]), cap, run["seed"])
    stage_list = [
        ("predict_val", run["key"], lambda: save_pack(run_dir / "pred_val.npz", get_pred()(ctx.reader(), val_all))),
        ("fit_analysis", stable_hash([run["key"], a_cfg]),
         lambda: atomic_write_json(run_dir / "analysis.json", fit_analysis(load_pack(run_dir / "pred_val.npz"),
                                                                            ctx.reader().records, a_cfg))),
        ("predict_test", run["key"], lambda: save_pack(run_dir / "pred_test.npz", get_pred()(ctx.reader(), test_all))),
        ("evaluate_test", stable_hash([run["key"], a_cfg]), lambda: _evaluate_split(run_dir, "test", ctx.reader().records,
                                                                                   L)),
    ]
    for name, key, fn in stage_list:
        if ctx.deadline.expired(margin_s=float(ctx.cfg["runtime"].get("deadline_margin_min", 20)) * 60):
            return "partial"
        if run_stage(L, name, key, fn) == "failed":
            return "failed"
    ext = ctx.external_reader("sudan")
    if ext is not None:
        sc = (ctx.cfg["data"].get("external") or {}).get("sudan", {})
        ext_ver = str(sc.get("version") or ctx.cfg["data"]["version"])

        ext_recs = _subsample(ext.records, cap, run["seed"])

        def _ext():
            save_pack(run_dir / "pred_sudan.npz", get_pred()(ext, ext_recs))
        if run_stage(L, "predict_sudan", stable_hash([run["key"], ext_ver]), _ext) in ("done", "skipped"):
            run_stage(L, "evaluate_sudan", stable_hash([run["key"], a_cfg, ext_ver]),
                      lambda: _evaluate_split(run_dir, "sudan", ext_recs, L, by_site=True))
    if run.get("robustness"):
        run_stage(L, "robustness", stable_hash([run["key"], ctx.cfg["eval"].get("robustness", {})]),
                  lambda: _robustness(run, run_dir, ctx, test_all, get_pred))
    if run["split"].startswith("loso_"):
        run_stage(L, "commissioning", stable_hash([run["key"], a_cfg, ctx.cfg["eval"].get("commissioning", {})]),
                  lambda: _commission(run, run_dir, ctx, sp, get_pred))
    if run.get("export") and run["kind"] == "heatnet":
        run_stage(L, "export", stable_hash([run["key"], ctx.cfg.get("export", {})]),
                  lambda: _export(run, run_dir, ctx, val_all))
    atomic_write_json(run_dir / "RUN_DONE.json", {"run_id": run["run_id"], "finished_at": time.time(),
                                                  "session_seconds": time.time() - t0})
    return "done"


def evaluate_external(run: dict, ctx: Context, name: str) -> str:
    """Predict and evaluate one FINISHED run on an additional external set with its frozen validation analysis.

    Only two new stages run (predict_<name>, evaluate_<name>); training, the validation analysis and every other stage
    are never touched. Refused (nothing written) unless the run has RUN_DONE and analysis.json and its training stage
    was done under the same key as the current configuration. Returns done | skipped | refused | no_external | failed.
    """
    run_dir = ctx.state / "runs" / run["run_id"]
    L = Ledger(run_dir)
    tr = L.get("train")
    reason = ("not finished (no RUN_DONE.json)" if not (run_dir / "RUN_DONE.json").exists() else
              "no frozen analysis.json" if not (run_dir / "analysis.json").exists() else
              f"training stage {tr.get('status')!r} under key {tr.get('key')!r} != configuration key {run['key']!r}"
              if not L.is_done("train", run["key"]) else None)
    if reason:
        log(f"external[{name}]: {run['run_id']} refused: {reason}")
        return "refused"
    ext = ctx.external_reader(name)
    if ext is None:
        log(f"external[{name}]: no external/{name} cache attached or built; nothing to evaluate")
        return "no_external"
    sc = (ctx.cfg["data"].get("external") or {}).get(name, {})
    ext_ver = str(sc.get("version") or ctx.cfg["data"]["version"])
    a_cfg = ctx.cfg.get("eval", {}).get("analysis", {})
    recs = ext.records
    pred = None

    def _pred():
        nonlocal pred
        if pred is None:
            pred = _predict_fn(run, run_dir, ctx)
        save_pack(run_dir / f"pred_{name}.npz", pred(ext, recs))

    def _eval():
        _evaluate_split(run_dir, name, recs, L, by_site=True)
        m = read_json(run_dir / f"metrics_{name}.json")
        ref = read_json(run_dir / "metrics_sudan.json") or {}
        m["analysis_hash_sudan"] = ref.get("analysis_hash")  # checked by the analysis (same frozen analysis)
        atomic_write_json(run_dir / f"metrics_{name}.json", m)
        if ref and ref.get("analysis_hash") != m["analysis_hash"]:
            log(f"external[{name}]: WARNING {run['run_id']}: analysis hash {m['analysis_hash']} differs from the "
                f"one behind its Sudan metrics ({ref.get('analysis_hash')})")

    st = run_stage(L, f"predict_{name}", stable_hash([run["key"], ext_ver, name]), _pred)
    if st not in ("done", "skipped"):
        return st
    return run_stage(L, f"evaluate_{name}", stable_hash([run["key"], a_cfg, ext_ver, name]), _eval)


def _evaluate_split(run_dir: Path, name: str, recs: list[dict], L: Ledger, by_site: bool = False):
    params = read_json(run_dir / "analysis.json")
    pack = load_pack(run_dir / f"pred_{name}.npz")
    out_path = run_dir / f"metrics_{name}.json"
    old = read_json(out_path)
    if old and old.get("analysis_hash") != params["hash"]:
        archived = run_dir / f"metrics_{name}.{old.get('analysis_hash')}.json"
        out_path.replace(archived)
        log(f"NOTE: {name} re-evaluated with a new frozen analysis ({old.get('analysis_hash')} -> {params['hash']}); "
            f"previous result kept at {archived.name} and must be reported")
    m = evaluate(pack, recs, params)
    if by_site:
        m["by_site"] = {}
        for site in sorted({r["site"] for r in recs}):
            ids = {r["id"] for r in recs if r["site"] == site}
            idx = [i for i, rid in enumerate(pack["ids"]) if str(rid) in ids]
            sub = _subpack(pack, idx)
            sm = evaluate(sub, recs, params)
            sm.pop("units_table", None)
            m["by_site"][site] = sm
    units = m.pop("units_table", [])
    atomic_write_json(run_dir / f"units_{name}.json", units)
    atomic_write_json(out_path, m)


def _subpack(pack: dict, idx: list[int]) -> dict:
    dets = [pack["det"][pack["ptr"][i] : pack["ptr"][i + 1]] for i in idx]
    ptr = np.zeros(len(idx) + 1, np.int64)
    ptr[1:] = np.cumsum([len(d) for d in dets])
    return {"ids": pack["ids"][idx], "ptr": ptr, "det": np.concatenate(dets) if ptr[-1] else np.zeros((0, 6), np.float32),
            "quality": pack["quality"][idx], "input_scale": pack["input_scale"]}


def _robustness(run: dict, run_dir: Path, ctx: Context, test_all: list[dict], get_pred):
    from plasmolite.eval.robustness import make_corruptor

    rcfg = ctx.cfg["eval"]["robustness"]
    params = read_json(run_dir / "analysis.json")
    rng = np.random.default_rng(0)
    sub = [test_all[i] for i in sorted(rng.permutation(len(test_all))[: int(rcfg.get("max_fields", 400))])]
    out_path = run_dir / "robustness.json"
    res = read_json(out_path, default={})
    base_key = "clean"
    jobs = [(base_key, None, None)] + [(f"{c}:{s}", c, s) for c, sev in rcfg["corruptions"].items() for s in sev]
    for name, c, s in jobs:
        if name in res:
            continue
        if ctx.deadline.expired(margin_s=float(ctx.cfg["runtime"].get("deadline_margin_min", 20)) * 60):
            return "partial", {"done": len(res)}
        corrupt = None if c is None else make_corruptor(c, float(s), seed=0)
        pack = get_pred()(ctx.reader(), sub, corrupt=corrupt)
        m = evaluate(pack, ctx.reader().records, params)
        res[name] = {"objects": {k: {kk: v.get(kk) for kk in ("AP", "F1", "precision", "recall")} for k, v in
                                 m["objects"].items()},
                     "gate_pass_rate": m["gate_pass_rate"],
                     "patients": {k: m["patients"].get(k) for k in ("referral_rate", "auroc")} if m["patients"] else {},
                     "fields": {k: m["fields"].get(k) for k in ("sensitivity", "specificity")} if m["fields"] else {}}
        atomic_write_json(out_path, res)
    return "done", {"n": len(res)}


def pool_class_support(pool: list[dict]) -> dict:
    """Class support of a commissioning pool: patient slide labels when available, else field labels.

    A pool with one class, or with a class below 5% of the pool, cannot support specificity recalibration
    (e.g. Ghana's pool has 2 negatives in 1,002 fields; Uganda's has none).
    """
    labels = [r.get("slide_label") for r in pool if r.get("slide_label") is not None]
    if not labels:
        labels = [r.get("field_label") for r in pool if r.get("field_label") is not None]
    counts = Counter(labels)
    n = sum(counts.values())
    frac = (min(counts.values()) / n) if n and len(counts) >= 2 else 0.0
    return {"n": n, "classes": sorted(counts), "counts": dict(counts), "min_frac": round(frac, 6)}


def _commission(run: dict, run_dir: Path, ctx: Context, sp: dict, get_pred):
    """Commissioning at an unseen site: re-estimate the detector's false-positive floor from K parasite-free local
    fields (negative control slides) and move only the slide threshold tau and the field rule k. The detector, its
    calibration and its object threshold stay frozen; no positive local labels and no training are needed.

    K = 0 is the frozen development threshold. The local fields come from the held-out site's commissioning pool,
    which is disjoint (by leakage group) from the fixed test part every K is evaluated on."""
    from plasmolite.eval.analyze import _calibrators
    from plasmolite.eval.slide import field_table, fit_field_rule, fit_noise_floor, is_negative_field
    from plasmolite.preprocess import gate

    ccfg = ctx.cfg["eval"]["commissioning"]
    ks = [int(k) for k in ccfg.get("k", [0, 15, 30, 60])]
    pool_neg = [r for r in _recs(ctx, sp["commission_pool"]) if is_negative_field(r)]
    sup = pool_class_support(_recs(ctx, sp["commission_pool"]))
    if run["train"].get("max_eval_fields"):  # mini mode: keep just enough fields for the largest K
        pool_neg = _subsample(pool_neg, max(int(run["train"]["max_eval_fields"]), max(ks)), run["seed"])
    if len(pool_neg) < max(ks):
        msg = f"commissioning pool has {len(pool_neg)} parasite-free fields; {max(ks)} are needed"
        log(f"commissioning: {run['run_id']} skipped: {msg}")
        return "done", {"skipped": msg, "support": sup}
    pool_path = run_dir / "pred_pool.npz"
    if not pool_path.exists():
        save_pack(pool_path, get_pred()(ctx.reader(), pool_neg))
    pool_pack = load_pack(pool_path)
    test_pack = load_pack(run_dir / "pred_test.npz")
    base = read_json(run_dir / "analysis.json")
    a = base["analysis"]
    recs = ctx.reader().records
    by_id = {r["id"]: r for r in recs}
    ok = gate(pool_pack["quality"], base["gate"]) if len(pool_pack["quality"]) else None
    neg_fields = field_table(pool_pack, by_id, _calibrators(base), base["thr"], ok)
    curve = []
    for k in ks:
        for draw in range(int(ccfg.get("draws", 5)) if k else 1):
            if k == 0:
                params = base
            else:
                rng = np.random.default_rng([int(run["seed"]), int(k), draw])
                sub = [neg_fields[i] for i in sorted(rng.choice(len(neg_fields), size=k, replace=False).tolist())]
                tau = fit_noise_floor(sub, float(a["spec_target"]), int(a["tau_fields"]), int(a["tau_boot"]),
                                      min_neg_fields=1, min_clusters=10**9, seed=int(a["seed"]), count=a["count"])
                params = {**base, "tau": {**tau, "source": f"commissioning K={k}"},
                          "field_rule": fit_field_rule(sub, float(a["spec_target"]), min_neg_fields=1, count=a["count"])}
                params["hash"] = stable_hash({kk: v for kk, v in params.items() if kk != "val_info"})
            m = evaluate(test_pack, recs, params)
            pat, fld = m["patients"] or {}, m["fields"] or {}
            curve.append({"k": k, "draw": draw, "tau": (params.get("tau") or {}).get("tau"),
                          "k_field": (params.get("field_rule") or {}).get("k"),
                          "field_sens": fld.get("sensitivity"), "field_spec": fld.get("specificity"),
                          "patient_sens": (pat.get("all") or {}).get("sensitivity"),
                          "patient_spec": (pat.get("all") or {}).get("specificity"),
                          "patient_auroc": pat.get("auroc"), "referral_rate": pat.get("referral_rate")})
    atomic_write_json(run_dir / "commissioning.json", {"mode": "noise_floor", "n_pool_negative_fields": len(pool_neg),
                                                       "support": sup, "curve": curve})
    return "done", {"points": len(curve), "n_pool_negative_fields": len(pool_neg)}


def _export(run: dict, run_dir: Path, ctx: Context, val_all: list[dict]):
    from plasmolite.pipeline.state import ensure_package

    ecfg = ctx.cfg.get("export", {})
    ort_version = ensure_package("onnxruntime", ecfg.get("onnxruntime", "onnxruntime==1.31.1"))
    if ort_version is None:
        raise RuntimeError("onnxruntime is not installed and could not be installed (internet off?); export skipped")
    if ensure_package("onnxconverter_common", ecfg.get("onnxconverter_common", "onnxconverter-common==1.16.0")) is None:
        raise RuntimeError("onnxconverter-common (fp16 export) could not be installed; export skipped")
    import json
    import os
    import subprocess
    import sys

    rng = np.random.default_rng(1)
    vs = [val_all[i] for i in rng.permutation(len(val_all))]
    out_dir = run_dir / "export"
    out_dir.mkdir(parents=True, exist_ok=True)
    spec = {"run_dir": str(run_dir), "out_dir": str(out_dir), "cache_dir": str(ctx.data_dir() / "cache"),
            "calib": vs[: int(ecfg.get("calib_fields", 64))], "parity": vs[-int(ecfg.get("parity_fields", 32)):],
            "hw": list(ecfg.get("input_hw", (1056, 1056))), "input_scale": _scale(run), "wb": _wb(run),
            "opset": int(ecfg.get("opset", 17)), "calibration": str(ecfg.get("calibration", "minmax"))}
    spec_path = out_dir / "export_spec.json"
    spec_path.write_text(json.dumps(spec), encoding="utf-8")
    # its own process, CPU only: a native crash or an out-of-memory kill then fails this stage, not the worker
    src_root = str(Path(__file__).resolve().parents[2])
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": "", "PYTHONPATH": src_root + os.pathsep + os.environ.get("PYTHONPATH", "")}
    log_path = out_dir / "export.log"
    with open(log_path, "ab") as fh:
        res = subprocess.run([sys.executable, "-m", "plasmolite.export", str(spec_path)], stdout=fh,
                             stderr=subprocess.STDOUT, env=env, timeout=float(ecfg.get("timeout_s", 2400)))
    spec_path.unlink(missing_ok=True)
    if res.returncode != 0 or not (out_dir / "export.json").exists():
        tail = log_path.read_text(encoding="utf-8", errors="replace")[-600:]
        raise RuntimeError(f"export child exited with code {res.returncode} (negative = killed by a signal, e.g. -9 "
                           f"out of memory); log tail: {tail}")
    rep = read_json(out_dir / "export.json")
    log(f"export: fp32 {rep['fp32']['bytes'] / 1e6:.2f} MB, int8 {rep['int8']['bytes'] / 1e6:.2f} MB "
        f"({rep['int8'].get('calibration')}), parity {rep['parity']}")


def read_all_metrics(state: Path) -> list[dict]:
    rows = []
    for rd in sorted((state / "runs").glob("*")):
        run = read_json(rd / "run.json")
        if not run:
            continue
        row = {"run": run, "ledger": read_json(rd / "ledger.json", {}), "dir": str(rd)}
        for name in ("metrics_test", "metrics_sudan", "train_summary", "robustness", "commissioning", "analysis"):
            row[name] = read_json(rd / f"{name}.json")
        row["export"] = read_json(rd / "export" / "export.json")
        rows.append(row)
    return rows


# ======================================================================
# GPU worker process: `python -m plasmolite.pipeline.runs spec.json` (one per GPU, CUDA_VISIBLE_DEVICES set).
#
# spec = {"cfg": {...}, "run_ids": [...], "deadline_ts": <epoch seconds>, "work": "...", "inputs": [...],
#         "external": None | "<name>"}   # external: only evaluate finished runs on that external set (runs.evaluate_external)
# ======================================================================

def main(argv: list[str]) -> int:
    spec = json.loads(Path(argv[1]).read_text(encoding="utf-8"))
    cfg = spec["cfg"]
    by_id = {r["run_id"]: r for r in expand_runs(cfg)}
    ctx = Context(cfg, Path(spec["work"]), [Path(p) for p in spec["inputs"]],
                  Deadline(spec["deadline_ts"] - time.time()), spec.get("device", "cuda:0"))
    margin = float(cfg["runtime"].get("deadline_margin_min", 20)) * 60
    marker = Path(argv[1]).with_suffix(".current")
    for rid in spec["run_ids"]:
        if ctx.deadline.expired(margin_s=margin):
            log(f"worker: deadline reached before {rid}; stopping")
            break
        run = by_id.get(rid)
        if run is None:
            log(f"worker: unknown run {rid}")
            continue
        log(f"worker: === {rid} ===")
        marker.write_text(rid, encoding="utf-8")  # read by the launcher if this process dies (e.g. OOM kill)
        try:
            st = evaluate_external(run, ctx, spec["external"]) if spec.get("external") else execute_run(run, ctx)
        except Exception as exc:  # noqa: BLE001
            log(f"worker: run {rid} crashed: {type(exc).__name__}: {exc}")
            st = "failed"
        marker.unlink(missing_ok=True)
        log(f"worker: {rid} -> {st}")
        # a "partial" run (smoke stop, or a child stopped near the deadline) does not end the queue by itself
        if ctx.deadline.expired(margin_s=margin):
            log("worker: session deadline reached; remaining runs continue in the next session")
            break
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
