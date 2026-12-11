"""Configuration, resumable state, the notebook builder and baseline environments."""

from __future__ import annotations

import ast
import json
import os
import subprocess
import threading
import time
from pathlib import Path

import pytest

import build_notebook as bn
from plasmolite.baselines import common
from plasmolite.baselines.rfdetr_baseline import train_script
from plasmolite.pipeline.config import expand_runs
from plasmolite.pipeline.state import Ledger, find_scopes, locate, restore, run_stage

ROOT = Path(__file__).resolve().parents[1]


# ------------------------------ config runs

def _cfg(exp: dict) -> dict:
    return {"data": {"version": "v1", "sources": ["x"], "target_fov_px": 1400, "jpeg_quality": 90,
                     "group_mode": "device_day", "splits": {}}, "experiments": [exp], "runtime": {}}


def test_seeds_by_split_overrides_the_global_seed_list():
    runs = expand_runs(_cfg({"id": "E", "splits": ["pooled", "loso_BD"], "seeds": [0],
                             "seeds_by_split": {"pooled": [0, 1, 2]}}))
    ids = [r["run_id"] for r in runs]
    assert "E__pooled__s0" in ids and "E__pooled__s2" in ids
    assert [i for i in ids if i.startswith("E__loso_BD")] == ["E__loso_BD__s0"]


def test_only_matches_the_base_id_in_smoke_mode():
    runs = expand_runs(_cfg({"id": "E_SMOKE", "_base_id": "E", "splits": ["pooled"]}), only=["E"])
    assert [r["run_id"] for r in runs] == ["E_SMOKE__pooled__s0"]


def test_run_id_filter_keeps_smoke_suffix_compatible():
    from plasmolite.pipeline.notebook import _filter_run_ids

    runs = [{"run_id": "E1__pooled__s0"}, {"run_id": "B1__pooled__s0"}, {"run_id": "E2_SMOKE__pooled__s0"}]
    assert [r["run_id"] for r in _filter_run_ids(runs, None)] == [r["run_id"] for r in runs]
    assert [r["run_id"] for r in _filter_run_ids(runs, ["E1__pooled__s0"])] == ["E1__pooled__s0"]
    assert [r["run_id"] for r in _filter_run_ids(runs, ["E2__pooled__s0"])] == ["E2_SMOKE__pooled__s0"]


def test_run_load_scales_with_fields_epochs_and_backbone():
    from plasmolite.pipeline.notebook import _run_load

    r = {"kind": "heatnet", "model": {"name": "heatnet_s"}, "train": {"epochs": 30}, "split": "pooled"}
    assert _run_load(r, {"pooled": 8000}) == 30 * 8000
    timm = {**r, "model": {"name": "timm"}}
    assert _run_load(timm, {"pooled": 8000}) < _run_load(r, {"pooled": 8000})


def test_export_only_for_first_seed_of_pooled():
    runs = expand_runs(_cfg({"id": "E", "splits": ["pooled"], "seeds": [0, 1], "export": True}))
    assert {r["run_id"]: r["export"] for r in runs} == {"E__pooled__s0": True, "E__pooled__s1": False}


# ------------------------------ state resume

def test_run_stage_skips_done_and_resumes_partial(tmp_path):
    L = Ledger(tmp_path / "s")
    calls = []
    assert run_stage(L, "a", "k1", lambda: calls.append(1) or "partial") == "partial"
    assert run_stage(L, "a", "k1", lambda: calls.append(2) or "done") == "done"
    assert run_stage(L, "a", "k1", lambda: calls.append(3) or "done") == "skipped"
    assert calls == [1, 2]
    assert run_stage(L, "a", "k2", lambda: calls.append(4)) == "done"  # config change re-runs
    assert Ledger(tmp_path / "s").is_done("a", "k2")  # persisted


def test_failure_is_recorded_not_raised(tmp_path):
    L = Ledger(tmp_path / "s")

    def boom():
        raise ValueError("nope")

    assert run_stage(L, "b", "k", boom) == "failed"
    assert "nope" in L.get("b")["info"]["error"]


def test_restore_copies_newest_previous_state(tmp_path):
    old = tmp_path / "input" / "v1" / "plasmolite_state" / "runs" / "r1"
    new = tmp_path / "input" / "v2" / "nested" / "plasmolite_state" / "runs" / "r1"
    for d, tag in ((old, "old"), (new, "new")):
        L = Ledger(d)
        L.finish("train", "k", "partial")
        (d / "ckpt_last.pt").write_text(tag)
        time.sleep(0.01)
    scopes = find_scopes([tmp_path / "input"])
    assert scopes["runs/r1"][0] == new
    work = tmp_path / "work" / "plasmolite_state"
    out = restore(work, [tmp_path / "input"])
    assert out["runs/r1"].startswith("copied")
    assert (work / "runs" / "r1" / "ckpt_last.pt").read_text() == "new"
    assert restore(work, [tmp_path / "input"])["runs/r1"] == "local"  # second call: nothing newer
    assert locate("runs/r1", work, [tmp_path / "input"]) == work / "runs" / "r1"


# ------------------------------ build notebook

def test_notebook_cells_are_ipython_valid(tmp_path):
    path = bn.build("full", tmp_path, "plasmolite-test", "someone", "cpu", [], True, 2.0, "data,sudan", None)
    nb = json.loads(path.read_text(encoding="utf-8"))
    ids = [c.get("id") for c in nb["cells"]]
    assert all(ids) and len(set(ids)) == len(ids)  # nbformat >= 4.5 needs unique cell ids
    n_write = 0
    for c in nb["cells"]:
        src = c["source"] if isinstance(c["source"], str) else "".join(c["source"])
        if src.startswith("%%writefile"):
            n_write += 1
            first, _, body = src.partition("\n")
            assert body.strip(), f"empty %%writefile body: {first}"  # IPython UsageError on Kaggle
    assert n_write == len([p for p in (ROOT / "src" / "plasmolite").rglob("*.py") if "__pycache__" not in p.parts])
    settings = next(c["source"] for c in nb["cells"] if c["cell_type"] == "code")
    assert "RUN_DATA, RUN_SUDAN, RUN_TRAIN, RUN_REPORT = True, True, False, False" in settings
    meta = json.loads((tmp_path / "kernel-metadata.json").read_text(encoding="utf-8"))
    assert meta["is_private"] is True and meta["enable_gpu"] is False and meta["id"] == "someone/plasmolite-test"
    bn.notebook_to_script(path)  # raises on any empty %%writefile body


def test_ucl_ingest_and_external_stages_are_flagged_and_checked(tmp_path):
    import pytest

    path = bn.build("full", tmp_path, "plasmolite-ucl", "someone", "cpu", [], True, 11.0, "ucl", None)
    settings = next(c["source"] for c in json.loads(path.read_text(encoding="utf-8"))["cells"]
                    if c["cell_type"] == "code")
    assert "RUN_DATA, RUN_SUDAN, RUN_TRAIN, RUN_REPORT = False, False, False, False" in settings
    assert "RUN_UCL, RUN_EXTERNAL = True, False" in settings
    path = bn.build("full", tmp_path / "e", "plasmolite-uev", "someone", "gpu", ["someone/plasmolite-ucl"], True, 3.0,
                    "external", None, ["E1_heatnet_s__pooled__s0"])
    src = "".join(c["source"] for c in json.loads(path.read_text(encoding="utf-8"))["cells"])
    assert "RUN_UCL, RUN_EXTERNAL = False, True" in src and 'nb.external_evaluate("ucl"' in src
    assert 'CFG["runtime"]["restore_listed_runs_only"] = True' in src
    with pytest.raises(ValueError, match="run-ids"):
        bn.build("full", tmp_path / "x", "s", "u", "gpu", [], True, 1.0, "external", None, None)
    with pytest.raises(ValueError, match="unknown stages"):
        bn.build("full", tmp_path / "y", "s", "u", "gpu", [], True, 1.0, "data,typo", None, None)


# ------------------------------ venv lock

def test_ensure_venv_installs_once_and_then_reuses_the_marker(tmp_path, monkeypatch):
    calls = []

    def fake_run(cmd, check=True):
        calls.append(cmd)
        if "venv" in cmd:  # create the interpreter that `python -m venv` would
            py = Path(cmd[-1]) / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
            py.parent.mkdir(parents=True, exist_ok=True)
            py.write_text("")
        return subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr(common.subprocess, "run", fake_run)
    a = common.ensure_venv("x", ["pkg==1"], tmp_path)
    assert len(calls) == 2                                   # venv + pip install
    assert common.ensure_venv("x", ["pkg==1"], tmp_path) == a and len(calls) == 2
    assert json.loads((tmp_path / "venv_x" / ".installed.json").read_text()) == ["pkg==1"]


@pytest.mark.skipif(os.name == "nt", reason="POSIX flock; the lock is a no-op on Windows")
def test_file_lock_serialises_two_holders(tmp_path):
    order = []

    def hold(tag):
        with common.file_lock(tmp_path / "l.lock"):
            order.append(tag + "+")
            time.sleep(0.2)
            order.append(tag + "-")

    ts = [threading.Thread(target=hold, args=(t,)) for t in "ab"]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    assert order in (["a+", "a-", "b+", "b-"], ["b+", "b-", "a+", "a-"])


def test_rfdetr_child_script_still_parses():
    ast.parse(train_script())
