"""Post-training int8 quantisation study for HeatNet on CPU (no Kaggle quota; FP32 -> INT8 PTQ).

    python tools/int8_study.py RUN=<run dir with best_ema.pt> CACHE=<data/v2/cache with some shards> [FIELDS=...]

Uses validation fields whose shards are present locally. For each calibration variant it quantises the same fp32 ONNX
graph and reports (a) int8-vs-fp32 detection agreement (F1 of matched detections at p >= 0.5, the parity metric)
and (b) parasite and WBC AP of fp32 and int8 against the labels on the parity fields. Writes `int8_study.json` into the
run directory. Variants differ only in the calibration method and in which nodes stay in float.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import torch

from plasmolite.data.cache import CLS_PARASITE, CLS_WBC, CacheReader
from plasmolite.eval.metrics import collect, summarize
from plasmolite.export import ExportWrapper, _fit, detection_agreement, export_onnx
from plasmolite.infer import decode
from plasmolite.train.loop import load_trained
from plasmolite.utils import atomic_write_json, read_json, read_jsonl

HEAD_NODES = ("/model/head/heat/Conv", "/model/head/off/Conv", "/model/head/size/Conv", "/model/head/species/Conv")


def _reader_class():
    class _R:
        def __init__(self, arrays):
            self.it = iter([{"image": a} for a in arrays])

        def get_next(self):
            return next(self.it, None)

        def rewind(self):  # pragma: no cover
            pass

    return _R


def quantise(fp32: Path, out: Path, calib: list[np.ndarray], method: str, exclude: tuple[str, ...]) -> float:
    from onnxruntime.quantization import CalibrationMethod, QuantFormat, QuantType, quantize_static
    from onnxruntime.quantization.shape_inference import quant_pre_process

    pre = out.with_suffix(".pre.onnx")
    quant_pre_process(str(fp32), str(pre))
    cm = {"minmax": CalibrationMethod.MinMax, "percentile": CalibrationMethod.Percentile,
          "entropy": CalibrationMethod.Entropy}[method]
    extra = {"CalibPercentile": 99.99} if method == "percentile" else {}
    t = time.time()
    quantize_static(str(pre), str(out), _reader_class()(calib), quant_format=QuantFormat.QDQ, per_channel=True,
                    activation_type=QuantType.QInt8, weight_type=QuantType.QInt8, calibrate_method=cm,
                    nodes_to_exclude=list(exclude), extra_options=extra)
    pre.unlink(missing_ok=True)
    return time.time() - t


def run_session(path: Path, xs: list[np.ndarray]) -> list[list[np.ndarray]]:
    import onnxruntime as ort

    s = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    return [s.run(None, {"image": x}) for x in xs]


def outputs_to_pack(outs: list[list[np.ndarray]], recs: list[dict], scale: float, stride: int = 4) -> dict:
    """Decode exported outputs exactly as the pipeline does, then map back to cache pixels."""
    dets = []
    for o in outs:
        d = decode({"heat": torch.from_numpy(o[0]), "off": torch.from_numpy(o[1]), "logd": torch.from_numpy(o[2]),
                    "species": torch.from_numpy(o[3])}, stride, -4.0)[0]
        d[:, 1:3] /= scale
        d[:, 4] /= scale
        dets.append(d)
    ptr = np.zeros(len(recs) + 1, np.int64)
    ptr[1:] = np.cumsum([len(d) for d in dets])
    return {"ids": np.asarray([r["id"] for r in recs]), "ptr": ptr, "det": np.concatenate(dets),
            "quality": np.zeros((0, 7), np.float32), "input_scale": np.float32(scale)}


def ap_by_class(pack: dict, recs: list[dict]) -> dict:
    out = {}
    for cls, name, rmin in ((CLS_PARASITE, "par", 8.0), (CLS_WBC, "wbc", 16.0)):
        c = collect(pack, recs, cls, rmin)
        if c["n_gt"]:
            out[name] = round(float(summarize(c, 0.0)["AP"]), 4)
    return out


def main(argv: list[str]) -> int:
    kv = dict(a.split("=", 1) for a in argv if "=" in a)
    run_dir, cache = Path(kv["RUN"]), Path(kv["CACHE"])
    run = read_json(run_dir / "run.json")
    scale, wb = float(run["train"].get("input_scale", 0.75)), bool(run["train"].get("wb", True))
    sp = read_json(cache.parent / "splits" / f"{run['split']}.json")
    have = {p.name for p in (cache / "shards").glob("shard_*.bin")}
    val = set(sp["val"])
    recs = [r for r in read_jsonl(cache / "index.jsonl") if r["id"] in val and r["cache"]["shard"] in have
            and r.get("annotated")]
    rng = np.random.default_rng(0)
    by_site: dict[str, list[dict]] = {}
    for r in recs:
        by_site.setdefault(r["site"], []).append(r)
    n_cal, n_par = int(kv.get("CALIB", 24)), int(kv.get("PARITY", 30))
    calib_recs, parity_recs = [], []
    for site in sorted(by_site):  # equal share per site, disjoint calibration / parity fields
        rs = [by_site[site][i] for i in rng.permutation(len(by_site[site]))]
        calib_recs += rs[: n_cal // len(by_site)]
        parity_recs += rs[n_cal // len(by_site): n_cal // len(by_site) + n_par // len(by_site)]
    print(f"sites {sorted(by_site)}: calibration {len(calib_recs)} fields, parity {len(parity_recs)} fields")
    reader = CacheReader(cache, records=calib_recs + parity_recs)
    hw = (1056, 1056)
    work = run_dir / "int8_study"
    work.mkdir(exist_ok=True)
    model = load_trained(run_dir, "cpu")
    fp32 = work / "fp32.onnx"
    export_onnx(model, fp32, hw)
    calib = [_fit(reader.image(r), hw, scale, wb) for r in calib_recs]
    xs = [_fit(reader.image(r), hw, scale, wb) for r in parity_recs]
    with torch.no_grad():
        ref = [[t.numpy() for t in ExportWrapper(model.eval())(torch.from_numpy(x))] for x in xs]
    o32 = run_session(fp32, xs)
    res = {"run": run["run_id"], "calib_fields": len(calib_recs), "parity_fields": len(parity_recs),
           "fp32_vs_torch_max_abs_logit": float(max(np.abs(a[0] - b[0]).max() for a, b in zip(ref, o32))),
           "AP_fp32": ap_by_class(outputs_to_pack(o32, parity_recs, scale), parity_recs), "variants": []}
    print("fp32 AP", res["AP_fp32"])
    variants = [("minmax", "minmax", ()), ("minmax, heads float", "minmax", HEAD_NODES),
                ("percentile 99.99 (8 fields)", "percentile", ()),
                ("percentile 99.99 (8 fields), heads float", "percentile", HEAD_NODES),
                ("entropy (8 fields)", "entropy", ()), ("entropy (8 fields), heads float", "entropy", HEAD_NODES)]
    for name, method, excl in variants:
        cal = calib if method == "minmax" else calib[:8]
        out = work / f"int8_{method}_{'heads' if excl else 'all'}.onnx"
        secs = quantise(fp32, out, cal, method, excl)
        o8 = run_session(out, xs)
        f1 = [detection_agreement(r, o) for r, o in zip(o32, o8)]
        v = {"name": name, "method": method, "heads_float": bool(excl), "calib_fields": len(cal),
             "bytes": out.stat().st_size, "quantise_s": round(secs, 1),
             "parity_F1_mean": round(float(np.mean(f1)), 4), "parity_F1_min": round(float(np.min(f1)), 4),
             "max_abs_logit_diff": round(float(max(np.abs(a[0] - b[0]).max() for a, b in zip(o32, o8))), 3),
             "AP_int8": ap_by_class(outputs_to_pack(o8, parity_recs, scale), parity_recs)}
        res["variants"].append(v)
        print(json.dumps(v))
    atomic_write_json(run_dir / "int8_study.json", res)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
