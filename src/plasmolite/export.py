"""Export: PyTorch -> ONNX fp32 (fixed input size) -> fp16 (the deployed model) and mixed-precision int8 + parity.

fp16 is the shipped precision. int8 is exported mixed-precision, with the input stem and the output heads kept in
float (quantising the stem destroys faint low-contrast parasites; `tools/int8_study.py` compares the variants), and
reported with its accuracy cost.
Host-CPU latency here is a proxy only; phone numbers come from the device benchmark.
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import torch

from plasmolite.model import count_macs, count_params
from plasmolite.preprocess import model_input
from plasmolite.utils import atomic_write_json, log, sha256_file

OUTPUT_NAMES = ("heat", "offset", "logd", "species")
# nodes kept in float in the int8 model: input normalisation + stem, and the 1x1 output convolutions
FLOAT_NODE_PREFIXES = ("/model/Sub", "/model/Div", "/model/stem/", "/model/head/heat/", "/model/head/off/",
                       "/model/head/size/", "/model/head/species/")


def float_nodes(onnx_path: Path) -> list[str]:
    import onnx

    return [n.name for n in onnx.load(str(onnx_path)).graph.node if n.name.startswith(FLOAT_NODE_PREFIXES)]


def to_fp16(fp32: Path, out: Path) -> dict:
    """fp16 weights and activations, float32 inputs/outputs (the app passes float32 tensors either way)."""
    import onnx
    from onnxconverter_common import float16

    onnx.save(float16.convert_float_to_float16(onnx.load(str(fp32)), keep_io_types=True), str(out))
    return {"path": str(out), "bytes": out.stat().st_size, "sha256": sha256_file(out)}


class ExportWrapper(torch.nn.Module):
    """Input: float32 [1,3,H,W] in [0,1] (already white-balanced). Outputs at stride 4: heat logits, offsets,
    log-diameters and species logits. Peak extraction (3x3 NMS with a deterministic tie-break) is done by the shared
    decoder on host and in the app, because quantised outputs contain plateaus that break in-graph equality masks."""

    def __init__(self, model: torch.nn.Module) -> None:
        super().__init__()
        self.model = model

    def forward(self, x: torch.Tensor):
        out = self.model(x)
        sp = out.get("species", torch.zeros_like(out["off"]))
        return out["heat"], out["off"], out["logd"], sp


def export_onnx(model: torch.nn.Module, path: Path, hw: tuple[int, int], opset: int = 17) -> dict:
    model = model.eval().cpu()
    wrap = ExportWrapper(model).eval()
    x = torch.rand(1, 3, *hw)
    path.parent.mkdir(parents=True, exist_ok=True)
    kw = dict(input_names=["image"], output_names=list(OUTPUT_NAMES), opset_version=opset)
    try:  # torch >= 2.9 defaults to the dynamo exporter; prefer the TorchScript path when available (stable QDQ)
        torch.onnx.export(wrap, (x,), str(path), dynamo=False, **kw)
        exporter = "torchscript"
    except TypeError:
        torch.onnx.export(wrap, (x,), str(path), **kw)
        exporter = "default"
    except Exception as exc:  # noqa: BLE001
        log(f"export: torchscript exporter failed ({exc}); trying dynamo")
        torch.onnx.export(wrap, (x,), str(path), dynamo=True, **kw)
        exporter = "dynamo"
    return {"path": str(path), "exporter": exporter, "bytes": path.stat().st_size, "sha256": sha256_file(path),
            "params": count_params(model), "macs": count_macs(model, hw)}


def detection_agreement(ref: list[np.ndarray], other: list[np.ndarray], thresh_logit: float = 0.0,
                        radius: float = 6.0) -> float:
    """F1 between detections decoded from two output sets (same decoder), matched within `radius` px."""
    from plasmolite.eval.metrics import match_image
    from plasmolite.infer import decode

    def dets(o):
        return decode({"heat": torch.from_numpy(o[0]), "off": torch.from_numpy(o[1]), "logd": torch.from_numpy(o[2])},
                      4, thresh_logit)[0]

    a, b = dets(ref), dets(other)
    if len(a) == 0 and len(b) == 0:
        return 1.0
    tp = 0
    for c in (0, 1):
        aa, bb = a[a[:, 0] == c], b[b[:, 0] == c]
        tp += int(match_image(bb[:, 1:3], bb[:, 3], aa[:, 1:3], np.full(len(aa), radius)).sum())
    return 2 * tp / max(len(a) + len(b), 1)


class _Reader:
    def __init__(self, arrays: list[np.ndarray]) -> None:
        self.it = iter([{"image": a} for a in arrays])

    def get_next(self):
        return next(self.it, None)

    def rewind(self):  # pragma: no cover - API compatibility
        pass


PERCENTILE_MAX_FIELDS = 8  # histogram calibration keeps every activation of every sample in RAM


def quantize_int8(fp32: Path, int8: Path, calib: list[np.ndarray], method: str = "minmax",
                  keep_float: list[str] | None = None) -> dict:
    """Static QDQ int8. `minmax` (default) adds ReduceMin/ReduceMax nodes, so calibration memory is constant;
    `percentile` stores all intermediate activations (about 0.3 GB per 1056x1056 field) and is therefore limited
    to PERCENTILE_MAX_FIELDS samples (60 fields exhausted the Kaggle VM). ReLU6 bounds the activations, which is what
    makes plain min/max ranges adequate here."""
    from onnxruntime.quantization import CalibrationMethod, QuantFormat, QuantType, quantize_static

    try:
        from onnxruntime.quantization.shape_inference import quant_pre_process

        pre = fp32.with_suffix(".pre.onnx")
        quant_pre_process(str(fp32), str(pre))
        src = pre
    except Exception as exc:  # noqa: BLE001
        log(f"export: quant_pre_process skipped ({exc})")
        src = fp32
    if method == "percentile":
        calib = calib[:PERCENTILE_MAX_FIELDS]
        kw = dict(calibrate_method=CalibrationMethod.Percentile, extra_options={"CalibPercentile": 99.99})
    else:
        kw = dict(calibrate_method=CalibrationMethod.MinMax)
    quantize_static(str(src), str(int8), _Reader(calib), quant_format=QuantFormat.QDQ, per_channel=True,
                    activation_type=QuantType.QInt8, weight_type=QuantType.QInt8,
                    nodes_to_exclude=list(keep_float or []), **kw)
    return {"path": str(int8), "bytes": int8.stat().st_size, "sha256": sha256_file(int8), "calibration": method,
            "calibration_fields": len(calib), "float_nodes": len(keep_float or [])}


def _fit(img: np.ndarray, hw: tuple[int, int], input_scale: float, wb: bool) -> np.ndarray:
    x, _ = model_input(img, input_scale, wb, "cpu")
    out = torch.zeros(1, 3, *hw)
    h, w = min(hw[0], x.shape[2]), min(hw[1], x.shape[3])
    out[:, :, :h, :w] = x[:, :, :h, :w]
    return out.numpy().astype(np.float32)


def host_latency(onnx_path: Path, x: np.ndarray, threads: int, runs: int = 30) -> dict:
    import onnxruntime as ort

    so = ort.SessionOptions()
    so.intra_op_num_threads = threads
    sess = ort.InferenceSession(str(onnx_path), so, providers=["CPUExecutionProvider"])
    for _ in range(3):
        sess.run(None, {"image": x})
    ts = []
    for _ in range(runs):
        t = time.perf_counter()
        sess.run(None, {"image": x})
        ts.append((time.perf_counter() - t) * 1000)
    return {"threads": threads, "p50_ms": float(np.percentile(ts, 50)), "p95_ms": float(np.percentile(ts, 95))}


def _parity_ap(outs: list[list[np.ndarray]], recs: list[dict], input_scale: float) -> dict:
    """Parasite and WBC AP of decoded outputs against the labels of the parity fields (cache pixels)."""
    from plasmolite.data.cache import CLS_PARASITE, CLS_WBC
    from plasmolite.eval.metrics import collect, summarize
    from plasmolite.infer import decode

    dets = []
    for o in outs:
        d = decode({"heat": torch.from_numpy(o[0]), "off": torch.from_numpy(o[1]), "logd": torch.from_numpy(o[2]),
                    "species": torch.from_numpy(o[3])}, 4, -4.0)[0]
        d[:, 1:3] /= input_scale
        d[:, 4] /= input_scale
        dets.append(d)
    ptr = np.zeros(len(recs) + 1, np.int64)
    ptr[1:] = np.cumsum([len(d) for d in dets])
    pack = {"ids": np.asarray([r["id"] for r in recs]), "ptr": ptr,
            "det": np.concatenate(dets) if ptr[-1] else np.zeros((0, 6), np.float32)}
    out = {}
    for cls, name, rmin in ((CLS_PARASITE, "par", 8.0), (CLS_WBC, "wbc", 16.0)):
        c = collect(pack, recs, cls, rmin)
        if c["n_gt"]:
            out[name] = float(summarize(c, 0.0)["AP"])
    return out


def export_all(model: torch.nn.Module, out_dir: Path, reader, calib_recs: list[dict], parity_recs: list[dict],
               hw: tuple[int, int], input_scale: float, wb: bool, opset: int = 17,
               calibration: str = "minmax") -> dict:
    """fp32 + fp16 (deployed) + mixed-precision int8; parity against PyTorch and AP on the (labelled) parity fields."""
    import onnxruntime as ort

    out_dir.mkdir(parents=True, exist_ok=True)
    fp32 = out_dir / "plasmolite_fp32.onnx"
    rep = {"fp32": export_onnx(model, fp32, hw, opset)}
    rep["fp16"] = to_fp16(fp32, out_dir / "plasmolite_fp16.onnx")
    calib = [_fit(reader.image(r), hw, input_scale, wb) for r in calib_recs]
    rep["int8"] = quantize_int8(fp32, out_dir / "plasmolite_int8.onnx", calib, calibration, float_nodes(fp32))
    sess = {k: ort.InferenceSession(str(out_dir / f"plasmolite_{k}.onnx"), providers=["CPUExecutionProvider"])
            for k in ("fp32", "fp16", "int8")}
    wrap = ExportWrapper(model.eval().cpu()).eval()
    outs: dict[str, list] = {k: [] for k in ("torch", "fp32", "fp16", "int8")}
    for r in parity_recs:
        x = _fit(reader.image(r), hw, input_scale, wb)
        with torch.no_grad():
            outs["torch"].append([t.numpy() for t in wrap(torch.from_numpy(x))])
        for k, s in sess.items():
            outs[k].append(s.run(None, {"image": x}))
    par = {"n_fields": len(parity_recs)}
    for k in ("fp32", "fp16", "int8"):
        agree = [detection_agreement(a, b) for a, b in zip(outs["torch"], outs[k])]
        par[f"{k}_max_abs_logit_diff"] = max(float(np.abs(a[0] - b[0]).max()) for a, b in zip(outs["torch"], outs[k])) \
            if parity_recs else None
        par[f"{k}_vs_torch_detection_F1_mean"] = float(np.mean(agree)) if agree else None
        par[f"{k}_vs_torch_detection_F1_min"] = float(np.min(agree)) if agree else None
    # backward-compatible keys used by the report (int8 vs fp32)
    par["int8_vs_fp32_detection_F1_mean"] = par["int8_vs_torch_detection_F1_mean"]
    par["int8_vs_fp32_detection_F1_min"] = par["int8_vs_torch_detection_F1_min"]
    rep["parity"] = par
    rep["parity_AP"] = {k: _parity_ap(outs[k], parity_recs, input_scale) for k in ("torch", "fp16", "int8")} \
        if parity_recs and parity_recs[0].get("objs_c") is not None else {}
    x = calib[0] if calib else np.random.default_rng(0).random((1, 3, *hw), dtype=np.float32)
    rep["host_latency_proxy"] = {k: [host_latency(out_dir / f"plasmolite_{k}.onnx", x, t) for t in (1, 4)]
                                 for k in ("fp32", "fp16", "int8")}
    rep["input_hw"], rep["input_scale"], rep["white_balance"] = list(hw), input_scale, wb
    rep["onnxruntime"] = ort.__version__
    rep["host_latency_note"] = ("proxy only; when export runs inside a GPU session the CPU is shared with data "
                                "loading, so repeat on an idle CPU kernel before quoting")
    atomic_write_json(out_dir / "export.json", rep)
    log(f"export: fp32 {rep['fp32']['bytes'] / 1e6:.2f} MB, fp16 {rep['fp16']['bytes'] / 1e6:.2f} MB, int8 "
        f"{rep['int8']['bytes'] / 1e6:.2f} MB; parity AP {rep.get('parity_AP')}")
    return rep


def main(argv: list[str]) -> int:
    """Child-process entry point: `python -m plasmolite.export spec.json`.

    Export runs in its own process so that a native crash or an out-of-memory kill in the exporter or the quantiser
    fails only this stage; the GPU worker and the runs queued behind it survive."""
    import json

    from plasmolite.data.cache import CacheReader
    from plasmolite.train.loop import load_trained

    spec = json.loads(Path(argv[1]).read_text(encoding="utf-8"))
    recs = spec["calib"] + spec["parity"]
    reader = CacheReader(spec["cache_dir"], records=recs)  # only the needed records, not the 96 MB index
    model = load_trained(Path(spec["run_dir"]), "cpu")
    export_all(model, Path(spec["out_dir"]), reader, spec["calib"], spec["parity"], tuple(spec["hw"]),
               float(spec["input_scale"]), bool(spec["wb"]), int(spec.get("opset", 17)),
               str(spec.get("calibration", "minmax")))
    return 0


if __name__ == "__main__":
    import sys

    sys.exit(main(sys.argv))
