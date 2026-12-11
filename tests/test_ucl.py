"""The UCL external set: ingest, evaluation and its analysis."""

from __future__ import annotations

import hashlib
import io
import json
import tarfile
import zipfile

import numpy as np
import pytest
from PIL import Image

import plasmolite.data.sources as rz
import ucl_analysis as U
from plasmolite.data import ucl
from plasmolite.eval.analyze import evaluate, fit_analysis
from plasmolite.eval.slide import unit_table
from plasmolite.pipeline import runs as R
from plasmolite.pipeline.state import Ledger, restore
from plasmolite.utils import read_json, read_jsonl

# ------------------------------ ucl

W, H = 64, 54
SCALE = 0.5736
CSV = "Sample-Id,Parasite Count,WBC Count\n011117-01,0,0\n011117-02,243,216\n011117-02r1,7,510\n"


def _tiff(shade: int) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (W, H), (shade, 180, 200)).save(buf, format="TIFF")
    return buf.getvalue()


def _tar(folder: str) -> bytes:
    """Samples 011117-01 (negative) and 011117-02 (positive) with FieldPos100-109, a folder without a count row,
    and the authors' prediction file (to be ignored)."""
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tf:
        def add(name: str, data: bytes) -> None:
            ti = tarfile.TarInfo(name)
            ti.size = len(data)
            tf.addfile(ti, io.BytesIO(data))
        for s, shade in (("011117-01", 90), ("011117-02", 120), ("999999-01", 150)):
            add(f"{folder}/{s}/predicted_simple_{s}.json", b"{}")
            for n in range(100, 110):
                add(f"{folder}/{s}/FieldPos{n}_EDOF_RGB.tiff", _tiff(shade + n - 100))
    return buf.getvalue()


def _zip() -> tuple[bytes, float]:
    rois = [{"height": 12.0, "width": 10.0, "x": 5.0, "y": 6.0, "shape": "rectangle", "type": "FASTMAL:WHITE_CELL"},
            {"height": 14.0, "width": 14.0, "x": 30.0, "y": 20.0, "shape": "rectangle", "type": "FASTMAL:WHITE_CELL"},
            {"height": 4.0, "width": 4.0, "x": 40.0, "y": 40.0, "shape": "rectangle", "type": "FASTMAL:PARASITE"},
            {"height": 6.0, "width": 8.0, "x": 50.0, "y": 2.0, "shape": "rectangle", "type": "FASTMAL:IGNORE"},
            {"height": 9.0, "width": 9.0, "x": 1.0, "y": 40.0, "shape": "rectangle", "type": "FASTMAL:PARASITE_CROWD"},
            {"height": 30.0, "width": 30.0, "x": 0.0, "y": 0.0, "shape": "rectangle", "type": "FASTMAL:BACKGROUND"}]
    ann = {"dataset_id": 465, "rois": [{"image_id": 1, "image_name": "FieldPos000_EDOF_RGB.tiff", "roi": rois},
                                       {"image_id": 2, "image_name": "FieldPos001_EDOF_RGB.tiff", "roi": rois[:3]}]}
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("FASTMAL_THICK_FILMS/465/465.json", json.dumps(ann), compress_type=zipfile.ZIP_DEFLATED)
        z.writestr("FASTMAL_THICK_FILMS/465/FieldPos000_EDOF_RGB.tiff", _tiff(60), compress_type=zipfile.ZIP_STORED)
        z.writestr("FASTMAL_THICK_FILMS/465/FieldPos001_EDOF_RGB.tiff", _tiff(70), compress_type=zipfile.ZIP_DEFLATED)
    return buf.getvalue(), float(np.median([11.0, 14.0, 11.0, 14.0]))


@pytest.fixture()
def remote(monkeypatch):
    """In-memory 'repository': url -> bytes, served through range fetches (the real ZIP and CRC code runs)."""
    blobs = {"csv": CSV.encode(), "t1": _tar("samples_part1")}
    # archive 2 holds a different sample than archive 1 (no duplicates): the repeat 011117-02r1, FieldPos100-105
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tf:
        for n in range(100, 106):
            data = _tiff(200)
            ti = tarfile.TarInfo(f"samples_part2/011117-02r1/FieldPos{n}_EDOF_RGB.tiff")
            ti.size = len(data)
            tf.addfile(ti, io.BytesIO(data))
    blobs["t2"] = buf.getvalue()
    blobs["zip"], wbc_med = _zip()

    def fetch(url, start, end):
        return blobs[url][start : end + 1]

    monkeypatch.setattr(rz, "http_range", fetch)  # read_member (real) fetches through this
    md5 = {k: hashlib.md5(v).hexdigest() for k, v in blobs.items()}
    ucfg = {"enabled": True, "version": "v1", "keep_every": 5, "scale": SCALE, "wbc_median_px": wbc_med,
            "max_samples": 0,
            "csv": {"url": "csv", "size": len(blobs["csv"]), "md5": md5["csv"]},
            "archives": [{"name": "samples_part.tar.gz", "url": "t1", "size": len(blobs["t1"]), "md5": md5["t1"]},
                         {"name": "samples_part2.tar.gz", "url": "t2", "size": len(blobs["t2"]), "md5": md5["t2"]}],
            "annotated": {"url": "zip", "size": len(blobs["zip"]), "md5": md5["zip"]}}
    cfg = {"data": {"target_fov_px": 1400, "jpeg_quality": 90, "version": "v2", "external": {"ucl": ucfg}}}
    openers = {0: lambda pos: io.BytesIO(blobs["t1"][pos:]), 1: lambda pos: io.BytesIO(blobs["t2"][pos:])}
    return {"blobs": blobs, "cfg": cfg, "fetch": fetch, "openers": openers}


# ------------------------------------------------------------------------------------------------ labels and rules
def test_count_file_labels_bases_and_duplicates():
    s = ucl.parse_counts_csv(CSV)
    assert s["011117-01"] == {"label": 0, "parasite": 0, "wbc": 0, "base": "011117-01"}
    assert s["011117-02"]["label"] == 1 and s["011117-02r1"]["base"] == "011117-02"
    with pytest.raises(ValueError):
        ucl.parse_counts_csv(CSV + "011117-01,1,200\n")


def test_field_selection_is_fixed_by_the_field_number():
    kept = [n for n in range(100, 200) if ucl.keep_field(f"FieldPos{n}_EDOF_RGB.tiff", 5) is not None]
    assert len(kept) == 20 and kept[:3] == [100, 105, 110]
    assert ucl.keep_field("predicted_simple_x.json", 5) is None and ucl.keep_field("FieldPos101_EDOF_RGB.tiff", 5) is None


def test_boxes_are_read_as_top_left_corners_and_regions_are_kept_apart():
    objs, ignore, seen = ucl.annotated_objects([
        {"x": 10, "y": 20, "width": 8, "height": 6, "type": "FASTMAL:PARASITE", "shape": "rectangle"},
        {"x": 0, "y": 0, "width": 100, "height": 100, "type": "FASTMAL:BACKGROUND", "shape": "rectangle"},
        {"x": 5, "y": 5, "width": 4, "height": 4, "type": "FASTMAL:WHITE_CELL_CROWD", "shape": "rectangle"},
        {"x": 1, "y": 1, "width": 2, "height": 2, "type": "SOMETHING_NEW", "shape": "rectangle"}])
    assert objs == [[0, 14.0, 23.0, 7.0, 2, -1]]               # centre = corner + half size; d = (w + h)/2
    assert [i[4] for i in ignore] == ["FASTMAL:WHITE_CELL_CROWD", "SOMETHING_NEW"]   # unknown types: ignore regions
    assert seen["FASTMAL:BACKGROUND"] == 1


# ------------------------------------------------------------------------------------------------ stream
def test_prefetch_stream_reconnects_from_the_current_byte_and_hashes_everything():
    data = bytes(range(256)) * 4000
    calls = []

    class Drop(io.BytesIO):
        def read(self, n=-1):
            b = super().read(min(n, 1000) if n and n > 0 else 1000)
            if self.tell() > 5000:
                raise OSError("connection reset")
            return b

    def opener(pos):
        calls.append(pos)
        return Drop(data[pos:]) if len(calls) == 1 else io.BytesIO(data[pos:])

    s = ucl.PrefetchStream(opener, len(data), chunk=777, backoff_s=0.01)
    out = b""
    while True:
        b = s.read(1234)
        if not b:
            break
        out += b
    assert out == data and s.md5.hexdigest() == hashlib.md5(data).hexdigest() and s.reconnects == 1
    assert calls[0] == 0 and 0 < calls[1] <= 5000


def test_prefetch_stream_gives_up_after_its_retries():
    def opener(pos):
        raise OSError("down")

    s = ucl.PrefetchStream(opener, 10, retries=2, backoff_s=0.01)
    with pytest.raises(OSError):
        s.read(10)


# ------------------------------------------------------------------------------------------------ ingest
def test_ingest_builds_an_evaluation_cache_with_sample_references(remote, tmp_path):
    st, info = ucl.ingest(tmp_path / "ucl_v1", remote["cfg"], tmp_path / "scratch", None, fetch=remote["fetch"],
                          openers=remote["openers"])
    assert st == "done"
    rows = list(read_jsonl(tmp_path / "ucl_v1" / "cache" / "index.jsonl"))
    by = {r["id"]: r for r in rows}
    # 2 kept fields (FieldPos100, 105) for each labelled sample; the unlabelled folder is skipped and logged
    assert sorted(i for i in by if i.startswith("ucl/")) == [
        "ucl/011117-01/FieldPos100", "ucl/011117-01/FieldPos105", "ucl/011117-02/FieldPos100",
        "ucl/011117-02/FieldPos105", "ucl/011117-02r1/FieldPos100", "ucl/011117-02r1/FieldPos105"]
    pos = by["ucl/011117-02/FieldPos100"]
    assert pos["slide_label"] == 1 and pos["unit_counts"] == {"parasite": 243, "wbc": 216}
    assert pos["patient"] == "ucl:011117-02" and pos["group"] == "ucl:011117-02"
    assert by["ucl/011117-02r1/FieldPos100"]["group"] == "ucl:011117-02"       # repeat resamples with its base
    assert pos["counts"] is None and pos["field_label"] is None and not pos["annotated"]
    assert pos["cache"]["w"] == round(W * SCALE) and pos["cache"]["h"] == round(H * SCALE)
    assert pos["scale_method"] == "wbc_size_rule" and pos["fov_c"] is None
    ann = by["ucl_ann/465/FieldPos000"]
    assert ann["annotated"] and ann["slide_label"] is None and ann["site"] == "UCL-ANN"
    assert len(ann["objs_c"]) == 3 and len(ann["ignore_c"]) == 2                # background is not a region
    assert ann["ignore_c"][0][:4] == pytest.approx([50 * ann["cache"]["sx"], 2 * ann["cache"]["sy"],
                                                     58 * ann["cache"]["sx"], 8 * ann["cache"]["sy"]])
    man = read_json(tmp_path / "ucl_v1" / "cache" / "manifest.json")
    assert man["n_samples"] == 3 and man["n_positive"] == 2 and man["n_negative"] == 1 and man["n_clusters"] == 2
    assert all(a["md5_ok"] for a in man["archives"].values()) and man["samples_without_fields"] == []
    assert man["archives"]["samples_part.tar.gz"]["counts"]["authors_predictions_ignored"] == 3
    issues = read_json(tmp_path / "ucl_v1" / "issues.json")
    assert issues["by_reason"] == {"sample folder without a row in the count file": 1}
    # resume: nothing is encoded twice and the index is identical
    st2, _ = ucl.ingest(tmp_path / "ucl_v1", remote["cfg"], tmp_path / "scratch", None, fetch=remote["fetch"],
                        openers=remote["openers"])
    assert st2 == "done" and [r["id"] for r in read_jsonl(tmp_path / "ucl_v1" / "cache" / "index.jsonl")] == \
        [r["id"] for r in rows]
    assert read_json(tmp_path / "ucl_v1" / "cache" / "manifest.json")["index_hash"] == man["index_hash"]


def test_ingest_fails_on_an_archive_checksum_mismatch(remote, tmp_path):
    remote["cfg"]["data"]["external"]["ucl"]["archives"][1]["md5"] = "0" * 32
    with pytest.raises(ValueError, match="MD5 mismatch"):
        ucl.ingest(tmp_path / "u", remote["cfg"], tmp_path / "s", None, fetch=remote["fetch"], openers=remote["openers"])


def test_ingest_stops_when_the_scale_rule_does_not_reproduce(remote, tmp_path):
    remote["cfg"]["data"]["external"]["ucl"]["wbc_median_px"] = 125.0
    with pytest.raises(ValueError, match="WBC box median"):
        ucl.ingest(tmp_path / "u", remote["cfg"], tmp_path / "s", None, fetch=remote["fetch"], openers=remote["openers"])


# ------------------------------------------------------------------------------------------------ sample reference
def _f(unit, par, wbc, **kw):
    return {"unit": unit, "gate_ok": True, "par_hard": par, "wbc_hard": wbc, "p_pv": float("nan"), "max_p": 0.5,
            "site": "X", "source": "ucl", "slide_label": 1, "species": None, **kw}


def test_unit_level_reference_is_compared_with_the_estimate_over_all_fields():
    ref = {"parasite": 100, "wbc": 200}
    u = unit_table([_f("a", 3, 40, unit_ref=ref), _f("a", 1, 60, unit_ref=ref)], n_boot=10)[0]
    assert u["ref_density"] == 4000.0 and u["ref_level"] == "unit"
    assert u["est_density_ref_fields"] == u["est_density"] == 8000.0 * 4 / 100
    with pytest.raises(ValueError):
        unit_table([_f("a", 3, 40, unit_ref=ref), _f("a", 1, 60, unit_ref={"parasite": 1, "wbc": 2})], n_boot=10)
    # without a unit reference: field references, estimate on the same fields (unchanged behaviour)
    v = unit_table([_f("b", 3, 40, ref_par=5, ref_wbc=50), _f("b", 9, 60, ref_par=None, ref_wbc=None)], n_boot=10)[0]
    assert v["ref_density"] == 800.0 and v["est_density_ref_fields"] == 8000.0 * 3 / 40 and "ref_level" not in v


def _toy_val():
    """Validation-like fields (patients with boxes) to fit a frozen analysis; detections sit on objects."""
    recs, dets, ptr, ids = [], [], [0], []
    for p in range(12):
        for f in range(4):
            rid = f"bd/{p}/{f}"
            n_par = 5 if p >= 6 else 0
            objs = [[0, 50.0 + 40 * i, 60.0, 20.0, 0, 0] for i in range(n_par)]
            objs += [[1, 50.0 + 60 * i, 200.0, 48.0, 0, -1] for i in range(5)]
            recs.append({"id": rid, "site": "BD", "source": "nlm_pf", "group": f"g{p}", "patient": f"P{p}",
                         "slide_label": int(p >= 6), "field_label": None, "species": None, "annotated": True,
                         "ann_classes": ["parasite", "wbc"], "objs_c": objs})
            dets.extend([[o[0], o[1], o[2], 3.0, o[3], 0.1] for o in objs])
            ptr.append(len(dets))
            ids.append(rid)
    pack = {"ids": np.asarray(ids), "ptr": np.asarray(ptr, np.int64), "det": np.asarray(dets, np.float32),
            "quality": np.zeros((0, 7), np.float32), "input_scale": np.float32(1.0)}
    return recs, pack


def _ucl_like():
    """Sample fields without boxes or field labels: 4 negative and 4 positive samples, 3 fields each."""
    recs, dets, ptr, ids = [], [], [0], []
    for s in range(8):
        pos = s >= 4
        for f in range(3):
            rid = f"ucl/s{s}/FieldPos{100 + 5 * f}"
            recs.append({"id": rid, "site": "UCL", "source": "ucl", "group": f"ucl:s{s}", "patient": f"ucl:s{s}",
                         "slide_label": int(pos), "field_label": None, "species": None, "annotated": False,
                         "ann_classes": [], "objs_c": [], "counts": None,
                         "unit_counts": {"parasite": 300 if pos else 0, "wbc": 200 if pos else 0}})
            d = [[1, 30.0 + 50 * i, 100.0, 3.0, 48.0, 0.1] for i in range(40)]
            d += [[0, 30.0 + 30 * i, 300.0, 3.0, 20.0, 0.1] for i in range(60 if pos else 0)]
            dets.extend(d)
            ptr.append(len(dets))
            ids.append(rid)
    # real predictors write one quality row per field (the per-site split indexes them)
    pack = {"ids": np.asarray(ids), "ptr": np.asarray(ptr, np.int64), "det": np.asarray(dets, np.float32),
            "quality": np.zeros((len(ids), 7), np.float32), "input_scale": np.float32(1.0)}
    return recs, pack


def test_frozen_evaluation_of_sample_level_references():
    vrecs, vpack = _toy_val()
    params = fit_analysis(vpack, vrecs, {"n_boot": 50, "tau_boot": 200})
    recs, pack = _ucl_like()
    m = evaluate(pack, recs, params)
    pat = m["patients"]
    assert pat["n_pos"] == 4 and pat["n_neg"] == 4 and pat["auroc"] == 1.0
    assert pat["density"]["n"] == 4                         # positives: microscope reference vs estimate
    assert m["fields"] == {} and m["counts"] == {} and m["objects"] == {}   # no field labels, no boxes


# ------------------------------------------------------------------------------------------------ external-only eval
class _Ext:
    def __init__(self, records):
        self.records = records


def _finished_run(tmp_path, key="k1", done=True):
    vrecs, vpack = _toy_val()
    params = fit_analysis(vpack, vrecs, {"n_boot": 50, "tau_boot": 200})
    run = {"run_id": "E1_heatnet_s__pooled__s0", "key": key, "kind": "heatnet", "train": {}, "split": "pooled",
           "seed": 0}
    rd = tmp_path / "plasmolite_state" / "runs" / run["run_id"]
    rd.mkdir(parents=True)
    (rd / "analysis.json").write_text(json.dumps(params), encoding="utf-8")
    (rd / "metrics_sudan.json").write_text(json.dumps({"analysis_hash": params["hash"]}), encoding="utf-8")
    if done:
        (rd / "RUN_DONE.json").write_text("{}", encoding="utf-8")
    L = Ledger(rd)
    L.finish("train", "k1", "done")
    L.finish("evaluate_test", "test-key", "done")
    return run, rd


def _ctx(tmp_path, monkeypatch):
    recs, pack = _ucl_like()
    cfg = {"data": {"version": "v2", "external": {"ucl": {"enabled": True, "version": "v1"}}},
           "eval": {"analysis": {"n_boot": 50}}, "runtime": {"workers": 0}}
    ctx = R.Context(cfg, tmp_path, [], R.Deadline(None), "cpu")
    monkeypatch.setattr(R.Context, "external_reader", lambda self, name="sudan": _Ext(recs))
    monkeypatch.setattr(R, "_predict_fn", lambda run, run_dir, ctx: (lambda reader, rs, corrupt=None: pack))
    return ctx


def test_external_evaluation_adds_two_stages_and_touches_nothing_else(tmp_path, monkeypatch):
    run, rd = _finished_run(tmp_path)
    ctx = _ctx(tmp_path, monkeypatch)
    before = {k: v for k, v in Ledger(rd).data["stages"].items()}
    assert R.evaluate_external(run, ctx, "ucl") == "done"
    stages = Ledger(rd).data["stages"]
    assert stages["predict_ucl"]["status"] == "done" and stages["evaluate_ucl"]["status"] == "done"
    assert {k: stages[k] for k in before} == before
    m = read_json(rd / "metrics_ucl.json")
    assert m["analysis_hash"] == m["analysis_hash_sudan"] and m["patients"]["n_units"] == 8
    assert len(read_json(rd / "units_ucl.json")) == 8 and (rd / "pred_ucl.npz").exists()
    assert R.evaluate_external(run, ctx, "ucl") == "skipped"            # done stages are not redone


def test_external_evaluation_refuses_unfinished_or_mismatched_runs(tmp_path, monkeypatch):
    run, rd = _finished_run(tmp_path, done=False)
    ctx = _ctx(tmp_path, monkeypatch)
    assert R.evaluate_external(run, ctx, "ucl") == "refused" and not (rd / "pred_ucl.npz").exists()
    run2, rd2 = _finished_run(tmp_path / "b", key="other-key")
    ctx2 = _ctx(tmp_path / "b", monkeypatch)
    assert R.evaluate_external(run2, ctx2, "ucl") == "refused" and "predict_ucl" not in Ledger(rd2).data["stages"]


def test_restore_can_be_limited_to_listed_runs(tmp_path):
    src = tmp_path / "input" / "plasmolite_state"
    for scope in ("runs/r1", "runs/r2", "external/ucl_v1"):
        Ledger(src / scope).finish("x", "k", "done")
    out = restore(tmp_path / "work", [tmp_path / "input"], link_only=("external",), run_ids={"r1"})
    assert "runs/r1" in out and "runs/r2" not in out and out["external/ucl_v1"].startswith("linked")


def test_restore_finds_runs_in_a_dataset_that_nests_the_state_folder_twice(tmp_path):
    nested = tmp_path / "input" / "plasmolite-b1-runs" / "plasmolite_state" / "plasmolite_state" / "runs" / "r9"
    Ledger(nested).finish("train", "k", "done")
    (nested / "w.pt").write_text("weights")
    out = restore(tmp_path / "work", [tmp_path / "input"], run_ids={"r9"})
    assert "runs/r9" in out and (tmp_path / "work" / "runs" / "r9" / "w.pt").read_text() == "weights"


# ------------------------------ ucl analysis

def _units(site, n, sep, rng, groups=None):
    """n units, half positive; `sep` separates the classes' log densities (0 = noise)."""
    out = []
    for i in range(n):
        pos = i % 2 == 1
        dens = 10 ** (2 + sep * pos + rng.normal(0, 0.5))
        out.append({"unit": f"{site}:{i}", "site": site, "group": (groups or {}).get(i, f"{site}:{i}"),
                    "slide_label": int(pos), "est_density": float(dens), "pred": int(dens > 300),
                    "wbc": 200.0, "n_fields_ok": 20, "n_fields": 20, "p_pv": 0.1, "ref_density": 5000.0 if pos else
                    float("nan"), "species": None})
    return out


def _write(d, name, obj):
    (d / name).write_text(json.dumps(obj))


def _write_run(root, exp, split, seed, sep_ucl, sep_sudan, hash_ucl="h", kernel="k", slim=False, ucl=True):
    """One run copy. `slim`: no Sudan files (like the checkpoint-only copies); `ucl`: holds a UCL evaluation."""
    rid = f"{exp}__{split}__s{seed}"
    d = root / "results" / "kaggle" / kernel / "v1" / "plasmolite_state" / "runs" / rid
    d.mkdir(parents=True)
    rng = np.random.default_rng(seed)
    _write(d, "run.json", {"run_id": rid, "exp": exp, "split": split, "seed": seed})
    _write(d, "ledger.json", {"stages": {"train": {"status": "done", "key": f"key-{rid}"}}})
    if not slim:
        _write(d, "units_sudan.json", _units("SD-GS", 40, sep_sudan, rng) + _units("SD-SOR", 40, sep_sudan, rng))
        _write(d, "metrics_sudan.json", {"analysis_hash": "h"})
    if ucl:
        _write(d, "units_ucl.json", _units("UCL", 60, sep_ucl, rng, {1: "UCL:rep", 3: "UCL:rep"}))
        _write(d, "metrics_ucl.json", {"analysis_hash": hash_ucl, "n_fields": 1200, "patients": {"auroc": 0.8}})
    return rid


def _keys(root):
    return {p.name: f"key-{p.name}" for p in (root / "results").rglob("runs/*") if p.is_dir()}


def test_discovery_integrity_and_a_replicated_comparison(tmp_path):
    for s in (0, 1, 2):
        # the evaluated copies are slim (no Sudan files); the reference copies live in another kernel output
        _write_run(tmp_path, "E1_heatnet_s", "loso_GH", s, 2.5, 2.5, kernel="eval", slim=True)
        _write_run(tmp_path, "E1_heatnet_s", "loso_GH", s, 2.5, 2.5, kernel="old", ucl=False)
        _write_run(tmp_path, "E1_heatnet_s", "pooled", s, 0.0, 0.0)
    runs = U.find_runs(tmp_path)
    assert sorted(runs) == [("E1_heatnet_s", "loso_GH"), ("E1_heatnet_s", "pooled")]
    chk = U.integrity(runs, tmp_path, _keys(tmp_path))
    assert chk["ok"], chk["problems"]
    assert chk["n_runs"] == 6 and chk["n_samples"] == [60]
    ref, problems = U.sudan_reference(tmp_path, _keys(tmp_path))
    assert not problems and len(ref) == 6
    r = U.compare(runs, ("E1_heatnet_s", "loso_GH"), ("E1_heatnet_s", "pooled"), 200, ref)
    assert r["ucl"]["diff"] > 0.3 and r["ucl"]["verdict"] == "higher" and r["ucl"]["n_groups"] == 59
    assert {h: v["verdict"] for h, v in r["sudan"].items()} == {"SD-GS": "higher", "SD-SOR": "higher"}
    assert r["replication"] == "replicated"
    d = U.describe(runs, ("E1_heatnet_s", "loso_GH"), None)
    assert d["seeds"] == [0, 1, 2] and d["n_samples"] == 60 and d["auroc_ensemble"] > 0.9
    assert d["wbc_per_field"]["mean"] == 10.0


def test_integrity_flags_another_frozen_analysis_missing_seeds_and_disagreeing_copies(tmp_path):
    _write_run(tmp_path, "B1_yolo26n", "pooled", 0, 1.0, 1.0, hash_ucl="other")
    _write_run(tmp_path, "B1_yolo26n", "pooled", 1, 1.0, 1.0)
    _write_run(tmp_path, "B1_yolo26n", "pooled", 1, 1.0, 3.0, kernel="k2", ucl=False)   # same key, other Sudan units
    chk = U.integrity(U.find_runs(tmp_path), tmp_path, _keys(tmp_path))
    assert not chk["ok"]
    assert any("UCL analysis hash other" in p for p in chk["problems"])
    assert any("seeds [0, 1]" in p for p in chk["problems"])
    assert any("Sudan copies disagree" in p for p in chk["problems"])


def test_a_copy_trained_under_another_key_is_never_the_reference(tmp_path):
    rid = _write_run(tmp_path, "B1_yolo26n", "pooled", 0, 1.0, 1.0)
    keys = {rid: "a-newer-key"}
    ref, _ = U.sudan_reference(tmp_path, keys)
    assert rid not in ref
    chk = U.integrity(U.find_runs(tmp_path), tmp_path, keys)
    assert any("configuration key a-newer-key" in p for p in chk["problems"])


def test_replication_needs_the_same_direction_at_both_hospitals():
    hi, no = {"ci95": [0.02, 0.1]}, {"ci95": [-0.02, 0.1]}
    assert U.replication({"SD-GS": hi, "SD-SOR": hi}, {"ci95": [-0.1, 0.2]}) == "not replicated"
    assert U.replication({"SD-GS": hi, "SD-SOR": no}, {"ci95": [0.1, 0.2]}).startswith("Sudan: higher / no difference")


def test_ap_drops_detections_and_labels_inside_ignore_regions():
    rec = {"id": "f1", "annotated": True, "ann_classes": ["parasite", "wbc"],
           "objs_c": [[0, 10.0, 10.0, 20.0, 2, -1], [0, 100.0, 100.0, 20.0, 2, -1]],
           "ignore_c": [[90.0, 90.0, 110.0, 110.0, "FASTMAL:PARASITE_CROWD"]]}
    det = np.array([[0, 10, 10, 2.0, 20, np.nan], [0, 101, 99, 3.0, 20, np.nan], [0, 50, 50, 1.0, 20, np.nan]],
                   np.float32)
    pack = {"ids": np.array(["f1", "other"]), "ptr": np.array([0, 3, 3]), "det": det}
    r = U.ap_with_ignore(pack, [rec, {"id": "other", "annotated": False}], 0, 8.0, 0.5)
    assert r["n_gt"] == 1 and r["n_fields"] == 1          # the label in the crowd region is dropped, and so is (101, 99)
    assert r["AP"] == 1.0                                  # the true positive (score 2.0) ranks above the false alarm


def test_the_scale_check_is_discovered_but_kept_out_of_the_fourteen(tmp_path):
    """The input-scale-0.5 runs are found and compared with the same rule, outside the 14 comparisons."""
    for s in (0, 1, 2):
        _write_run(tmp_path, "ABL_scale050", "pooled", s, 2.5, 2.5)
        _write_run(tmp_path, "E1_heatnet_s", "pooled", s, 0.0, 0.0)
    runs = U.find_runs(tmp_path)
    assert U.SCALE_CFG in runs and U.SCALE_CFG not in U.CONFIGS
    assert len(U.PAIRS) == 14 and all(U.SCALE_CFG not in (a, b) for _, a, b in U.PAIRS)
    assert U.integrity(runs, tmp_path, _keys(tmp_path))["ok"]
    ref, _ = U.sudan_reference(tmp_path, _keys(tmp_path))
    r = U.compare(runs, U.SCALE_CHECK[1], U.SCALE_CHECK[2], 200, ref)
    assert r["ucl"]["verdict"] == "higher" and r["replication"] == "replicated"
