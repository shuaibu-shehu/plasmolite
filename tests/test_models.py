"""Models, targets and decoding, export, the second stage and the baselines."""

from __future__ import annotations

import json
import sys

import numpy as np
import pytest
import torch

from plasmolite import second_stage as C
from plasmolite.baselines.common import _tail_text, export_tiles, progress_parser, run_killable
from plasmolite.baselines.rfdetr_baseline import _csv_step, pick_resume, train_script
from plasmolite.infer import decode
from plasmolite.model import build_model, count_macs, count_params
from plasmolite.pipeline.config import check_config, expand_runs
from plasmolite.pipeline.notebook import assign_queues
from plasmolite.preprocess import white_balance, white_balance_np
from plasmolite.train.data import detection_losses, focal_heatmap_loss, geometric, render_targets

# ------------------------------ models export

@pytest.mark.parametrize("name,max_params", [("heatnet_xs", 250_000), ("heatnet_s", 600_000), ("heatnet_m", 1_500_000)])
def test_presets_fit_the_size_budget(name, max_params):
    m = build_model({"name": name})
    assert count_params(m) < max_params  # int8 bytes ~ params: far below the 10 MB target
    out = m(torch.rand(2, 3, 96, 128))
    assert out["heat"].shape == (2, 2, 24, 32) and out["species"].shape == (2, 2, 24, 32)


def test_macs_counter_positive():
    assert count_macs(build_model({"name": "heatnet_xs"}), (64, 64)) > 0


def test_custom_heatnet_refuses_pretrained():
    with pytest.raises(ValueError):
        build_model({"name": "heatnet_s", "pretrained": True})


def test_white_balance_torch_matches_numpy_reference():
    rng = np.random.default_rng(0)
    img = (rng.random((64, 80, 3)) * 200 + 30).astype(np.uint8)
    ref = white_balance_np(img)
    x = torch.from_numpy(img).permute(2, 0, 1)[None].float() / 255
    got = white_balance(x)[0].permute(1, 2, 0).numpy()
    assert np.abs(got - ref).max() < 2e-3


def test_onnx_export_int8_and_parity(tmp_path):
    pytest.importorskip("onnxruntime")
    from plasmolite.export import ExportWrapper, export_onnx, quantize_int8

    model = build_model({"name": "heatnet_xs"}).eval()
    info = export_onnx(model, tmp_path / "m.onnx", (128, 128))
    assert info["bytes"] > 0
    import onnxruntime as ort

    x = np.random.default_rng(0).random((1, 3, 128, 128), dtype=np.float32)
    sess = ort.InferenceSession(str(tmp_path / "m.onnx"), providers=["CPUExecutionProvider"])
    out = sess.run(None, {"image": x})
    with torch.no_grad():
        ref = ExportWrapper(model)(torch.from_numpy(x))
    assert np.abs(out[0] - ref[0].numpy()).max() < 1e-3
    from plasmolite.export import detection_agreement

    assert detection_agreement([t.numpy() for t in ref], out, thresh_logit=-3.0) > 0.99
    q = quantize_int8(tmp_path / "m.onnx", tmp_path / "m8.onnx", [x])
    assert q["bytes"] < info["bytes"]


# ------------------------------ targets decode

def _objs():
    # (cls, x, y, d, species, valid) in input pixels; stride 4
    return torch.tensor([[[0, 41.0, 17.0, 20.0, 1, 1], [1, 90.0, 70.0, 48.0, -1, 1], [0, 0, 0, 0, 0, 0]]])


def test_render_targets_peaks_at_integer_cells():
    t = render_targets(_objs(), (32, 32), 4)
    heat = t["heat"][0]
    assert heat.shape == (2, 32, 32)
    assert heat[0, 4, 10] == 1.0  # floor(17/4)=4, floor(41/4)=10
    assert heat[1, 17, 22] == 1.0
    assert t["mask"][0].tolist() == [1.0, 1.0, 0.0]
    assert np.allclose(t["off"][0, 0].numpy(), [41 / 4 - 10, 17 / 4 - 4])


def test_decode_roundtrip_from_perfect_outputs():
    t = render_targets(_objs(), (32, 32), 4)
    logits = torch.logit(t["heat"].clamp(1e-4, 1 - 1e-4))
    off = torch.zeros(1, 2, 32, 32)
    logd = torch.zeros(1, 1, 32, 32)
    for k in range(2):
        idx = t["ind"][0, k]
        off.view(1, 2, -1)[0, :, idx] = t["off"][0, k]
        logd.view(1, 1, -1)[0, 0, idx] = t["logd"][0, k]
    det = decode({"heat": logits, "off": off, "logd": logd}, 4, thresh_logit=2.0)[0]
    det = det[np.argsort(det[:, 0])]
    assert det.shape[0] == 2
    assert np.allclose(det[:, 1:3], [[41, 17], [90, 70]], atol=1e-4)
    assert np.allclose(det[:, 4], [20, 48], rtol=1e-4)


def test_focal_loss_masks_unannotated_classes():
    gt = render_targets(_objs(), (32, 32), 4)["heat"]
    logits = torch.zeros(1, 2, 32, 32)
    full = focal_heatmap_loss(logits, gt, torch.tensor([[1.0, 1.0]]))
    par_only = focal_heatmap_loss(logits, gt, torch.tensor([[1.0, 0.0]]))
    none = focal_heatmap_loss(logits, gt, torch.tensor([[0.0, 0.0]]))
    assert none == 0 and 0 < par_only < full * 1.01 + 1e3


def test_losses_are_finite_and_backprop():
    from plasmolite.model import build_model

    m = build_model({"name": "heatnet_xs"})
    x = torch.rand(1, 3, 128, 128)
    out = m(x)
    t = render_targets(_objs(), out["heat"].shape[-2:], 4)
    losses = detection_losses(out, t, torch.tensor([[1.0, 1.0]]), {})
    assert torch.isfinite(losses["total"])
    losses["total"].backward()


def test_geometric_aug_moves_pixels_and_points_together():
    gen = torch.Generator().manual_seed(3)
    for _ in range(8):
        x = torch.zeros(1, 3, 16, 16)
        x[0, :, 3, 11] = 1.0  # pixel centre (11.5, 3.5)
        objs = torch.tensor([[[0, 11.5, 3.5, 4, 0, 1]]])
        xo, oo = geometric(x, objs, gen)
        yy, xx = torch.nonzero(xo[0, 0] == 1.0)[0].tolist()
        assert (xx, yy) == (int(oo[0, 0, 1]), int(oo[0, 0, 2]))


# ------------------------------ second stage

def _recs(n_groups: dict[str, int], per_group: int = 3) -> list[dict]:
    return [{"id": f"{site}/{g}/{i}", "site": site, "group": f"{site}:g{g}"}
            for site, n in n_groups.items() for g in range(n) for i in range(per_group)]


def test_split_dev_holds_out_whole_groups_of_every_site():
    recs = _recs({"BD": 40, "UG": 6, "GH": 2, "XX": 1})
    fit, dev = C.split_dev(recs, 0.1, seed=0)
    assert len(fit) + len(dev) == len(recs)
    assert not ({r["group"] for r in fit} & {r["group"] for r in dev})           # the leakage rule: groups, never images
    by_site = {s: len({r["group"] for r in dev if r["site"] == s}) for s in ("BD", "UG", "GH", "XX")}
    assert by_site == {"BD": 4, "UG": 1, "GH": 1, "XX": 0}                         # a single-group site stays in fit
    assert {r["id"] for r in C.split_dev(recs, 0.1, seed=0)[1]} == {r["id"] for r in dev}   # deterministic
    assert C.split_dev(recs, 0.0, seed=0)[1] == []


def test_extract_crops_geometry_and_zero_padding():
    x = torch.arange(20 * 30, dtype=torch.float32).reshape(1, 1, 20, 30).repeat(1, 3, 1, 1)
    c = C.extract_crops(x, [10.2, 0.0, 29.0], [8.6, 0.0, 19.0], 8)
    assert c.shape == (3, 3, 8, 8)
    assert torch.equal(c[0, 0], x[0, 0, 5:13, 6:14])                              # centre (10, 9): rows 5..12, cols 6..13
    assert torch.equal(c[1, 0, 4:, 4:], x[0, 0, 0:4, 0:4]) and float(c[1, 0, :4].abs().sum()) == 0.0
    assert torch.equal(c[2, 0, :4, :4], x[0, 0, 15:19, 25:29]) and float(c[2, 0, 5:].abs().sum()) == 0.0
    assert C.extract_crops(x, [], [], 8).shape == (0, 3, 8, 8)


def test_fit_fusion_recovers_a_known_rule_and_degenerates_safely():
    rng = np.random.default_rng(0)
    s, v = rng.normal(size=20000), rng.normal(size=20000)
    p = 1 / (1 + np.exp(-(0.4 * s + 1.5 * v - 0.3)))
    y = rng.random(20000) < p
    f = C.fit_fusion(s, v, y, l2=0.0)
    assert f["w_s"] == pytest.approx(0.4, abs=0.08) and f["w_v"] == pytest.approx(1.5, abs=0.1)
    assert f["b"] == pytest.approx(-0.3, abs=0.08) and "degenerate" not in f
    z = C.fuse(s, v, f)
    assert z.shape == (20000,) and np.corrcoef(z, 0.4 * s + 1.5 * v)[0, 1] > 0.999
    assert C.fit_fusion(s[:50], v[:50], np.ones(50, bool))["degenerate"]            # one class only
    assert C.fuse(s[:3], v[:3], C.IDENTITY).tolist() == s[:3].tolist()               # identity keeps the stage-1 score


def test_site_mean_ap_counts_missed_objects_through_n_gt():
    scores, y, site = np.array([0.9, 0.8, 0.7, 0.6]), np.array([True, False, True, True]), np.array([0, 0, 1, 1])
    assert C.site_mean_ap(scores, y, site, ["A", "B"], {"A": 1, "B": 2}) == pytest.approx(1.0)
    assert C.site_mean_ap(scores, y, site, ["A", "B"], {"A": 2, "B": 2}) == pytest.approx(0.75)   # A found 1 of 2
    assert np.isnan(C.site_mean_ap(scores, y, site, ["A", "B"], {"A": 0, "B": 0}))


def test_settings_take_the_matching_rule_from_the_analysis_plan():
    cfg = C.settings({"epochs": 3, "floor": 0.2, "seed": 5, "unknown": 1, "aug": {"blur": 0.0}},
                     {"radius_min": {"par": 6.0, "wbc": 16.0}, "radius_frac": 0.4})
    assert (cfg["epochs"], cfg["floor"], cfg["seed"], cfg["radius_min"], cfg["radius_frac"]) == (3, 0.2, 5, 6.0, 0.4)
    assert "unknown" not in cfg and cfg["aug"]["blur"] == 0.0 and cfg["aug"]["color"] is True
    assert C.settings({})["floor"] == C.DEFAULTS["floor"]


def _cfg(parent_seeds=(0, 1), cascade_seeds=(0, 1)):
    return {"data": {"version": "v2", "prep_rev": 2, "sources": [], "splits": {}}, "runtime": {},
            "experiments": [
                {"id": "E1_heatnet_s", "kind": "heatnet", "model": {"name": "heatnet_s"},
                 "train": {"epochs": 30, "input_scale": 0.75}, "splits": ["pooled"], "seeds": list(parent_seeds)},
                {"id": "C1_cascade_s", "kind": "cascade", "parent": "E1_heatnet_s", "model": {"name": "verifier"},
                 "train": {"epochs": 12}, "splits": ["pooled"], "seeds": list(cascade_seeds)}]}


def test_cascade_runs_point_at_their_parent_and_inherit_its_preprocessing():
    cfg = _cfg()
    runs = {r["run_id"]: r for r in expand_runs(cfg)}
    c1 = runs["C1_cascade_s__pooled__s1"]
    assert c1["parent"] == "E1_heatnet_s__pooled__s1" and c1["train"]["input_scale"] == 0.75 and c1["kind"] == "cascade"
    assert "parent" not in runs["E1_heatnet_s__pooled__s1"]
    # the parent's key is part of the cascade's: retraining stage 1 invalidates stage 2, and nothing else moves
    before = {k: v["key"] for k, v in runs.items()}
    cfg["experiments"][0]["train"]["epochs"] = 31
    after = {r["run_id"]: r["key"] for r in expand_runs(cfg)}
    assert all(before[k] != after[k] for k in before)
    cfg2 = _cfg()
    cfg2["experiments"][1]["train"]["epochs"] = 13
    after2 = {r["run_id"]: r["key"] for r in expand_runs(cfg2)}
    assert after2["E1_heatnet_s__pooled__s0"] == before["E1_heatnet_s__pooled__s0"]
    assert after2["C1_cascade_s__pooled__s0"] != before["C1_cascade_s__pooled__s0"]
    # a mode that suffixes experiment ids still resolves the parent
    for e in cfg2["experiments"]:
        e["_base_id"], e["id"] = e["id"], e["id"] + "_MINI"
    assert {r["run_id"]: r for r in expand_runs(cfg2)}["C1_cascade_s_MINI__pooled__s0"]["parent"] == \
        "E1_heatnet_s_MINI__pooled__s0"


def test_check_config_rejects_a_cascade_without_a_matching_parent_run():
    assert check_config(_cfg()) == []
    assert any("no run for pooled seeds [2]" in p for p in check_config(_cfg(cascade_seeds=(0, 2))))
    bad = _cfg()
    bad["experiments"][1]["parent"] = "nope"
    assert any("cascade needs a HeatNet parent" in p for p in check_config(bad))
    with pytest.raises(ValueError):
        expand_runs(bad)


def test_a_cascade_is_queued_behind_its_pending_parent():
    runs = [{"run_id": "E1__pooled__s0"}, {"run_id": "E1__pooled__s1"},
            {"run_id": "C1__pooled__s0", "parent": "E1__pooled__s0"}, {"run_id": "C1__pooled__s1", "parent": "E1__pooled__s1"}]
    est = {"E1__pooled__s0": 30.0, "E1__pooled__s1": 30.0, "C1__pooled__s0": 9.0, "C1__pooled__s1": 9.0}
    queues, loads = assign_queues(runs, est, 2)
    assert sorted(map(sorted, queues)) == [["C1__pooled__s0", "E1__pooled__s0"], ["C1__pooled__s1", "E1__pooled__s1"]]
    assert all(q.index(p) < q.index(c) for q in queues for p, c in (("E1__pooled__s0", "C1__pooled__s0"),
                                                                     ("E1__pooled__s1", "C1__pooled__s1")) if p in q)
    assert loads == [39.0, 39.0]
    # parents already done (not pending): the cascades are simply balanced
    only = [r for r in runs if "parent" in r]
    queues, _ = assign_queues(only, est, 2)
    assert sorted(map(len, queues)) == [1, 1]
    # a cascade listed before its parent in the config still runs after it
    queues, _ = assign_queues([runs[2], runs[0]], est, 1)
    assert queues == [["E1__pooled__s0", "C1__pooled__s0"]]


class _Reader:
    """Synthetic fields: grey background with bright square 'parasites'; every second 'candidate' is an artefact."""

    def __init__(self, n: int, seed: int = 0) -> None:
        rng = np.random.default_rng(seed)
        self.records, self.images = [], {}
        for i in range(n):
            img = np.full((128, 128, 3), 120, np.uint8)
            objs = []
            for _ in range(4):
                x, y = (int(v) for v in rng.integers(16, 112, 2))
                img[y - 3:y + 4, x - 3:x + 4] = (230, 60, 200)
                objs.append([0, float(x), float(y), 8.0, -1, -1])
            rid = f"syn/{i}"
            self.images[rid] = img
            self.records.append({"id": rid, "site": "SYNA" if i % 2 else "SYNB", "group": f"g{i % 6}", "annotated": True,
                                 "ann_classes": ["parasite", "wbc"], "objs_c": objs, "fov_c": [64.0, 64.0, 90.0]})

    def image(self, rec: dict) -> np.ndarray:
        return self.images[rec["id"]]


class _Stage1(torch.nn.Module):
    """A fixed 'detector': fires on magenta squares and, weakly, on a grid of background points."""

    stride = 4

    def forward(self, x: torch.Tensor) -> dict:
        mag = (x[:, 0:1] - x[:, 1:2]).clamp(min=0)                                  # high on the squares
        heat = torch.nn.functional.avg_pool2d(mag, 4) * 12.0 - 2.0
        grid = torch.zeros_like(heat)
        grid[:, :, ::5, ::5] = 1.0                                                   # artefact candidates
        heat = torch.maximum(heat, grid * 0.5 - 1.0)
        b, _, h, w = heat.shape
        z = torch.zeros(b, 1, h, w)
        return {"heat": torch.cat([heat, z - 9.0], 1), "off": torch.zeros(b, 2, h, w) + 0.5, "logd": z + 0.7,
                "species": torch.zeros(b, 2, h, w)}


def test_verifier_learns_to_separate_candidates_and_predict_keeps_the_pack_contract():
    reader = _Reader(36)
    model = _Stage1().eval()
    cfg = C.settings({"epochs": 6, "epoch_crops": 1024, "batch": 64, "floor": 0.1, "crop": 16, "workers": 0, "min_fit": 8,
                      "warmup_steps": 2, "fp16": False, "aug": {"blur": 0.0, "noise": 0.0}, "seed": 0})
    fit_recs, dev_recs = C.split_dev(reader.records, 0.34, seed=0)
    fit = C.mine(model, reader, fit_recs, cfg, wb=False, input_scale=1.0, device="cpu", cap=40, tag="fit")
    dev = C.mine(model, reader, dev_recs, cfg, wb=False, input_scale=1.0, device="cpu", cap=None, tag="dev")
    assert fit["crops"].dtype == torch.uint8 and fit["crops"].shape[1:] == (3, 16, 16)
    assert 0 < fit["y"].sum() < len(fit["y"]) and sum(fit["n_gt"].values()) == 4 * len(fit_recs)
    res = C.train_verifier({"name": "verifier", "species": False}, cfg, fit, dev, "cpu")
    assert res["dev_AP"]["fused"] >= res["dev_AP"]["stage1"] - 1e-6 and res["dev_AP"]["verifier"] > 0.9
    blob = {"fusion": res["fusion"], "floor": cfg["floor"], "crop": cfg["crop"]}
    pack = C.predict(model, res["verifier"], blob, reader, dev_recs, 1.0, False, "cpu", workers=0, fp16=False)
    assert set(pack) >= {"ids", "ptr", "det", "quality", "input_scale", "s1", "v"}
    assert pack["det"].shape[1] == 6 and len(pack["s1"]) == len(pack["det"]) == int(pack["ptr"][-1])
    par = pack["det"][:, 0] == 0
    assert par.any() and np.isfinite(pack["s1"][par]).all() and np.isnan(pack["s1"][~par]).all()
    assert (pack["s1"][par] >= C.logit(cfg["floor"]) - 1e-5).all()                 # sub-floor candidates are dropped
    assert np.allclose(pack["det"][par, 3], C.fuse(pack["s1"][par], pack["v"][par], res["fusion"]), atol=1e-4)
    # without a verifier (degenerate case) the stage-1 scores come through unchanged
    same = C.predict(model, None, {"fusion": C.IDENTITY, "floor": cfg["floor"], "crop": cfg["crop"]}, reader, dev_recs,
                     1.0, False, "cpu", workers=0, fp16=False)
    p2 = same["det"][:, 0] == 0
    assert np.allclose(same["det"][p2, 3], same["s1"][p2], atol=1e-6)


# ------------------------------ baselines common

class FakeReader:
    """Duck-typed CacheReader: deterministic synthetic fields (picklable, module level for worker processes)."""

    def __init__(self, n: int = 12) -> None:
        self.records = []
        for i in range(n):
            objs = [[0, 100 + 40 * k, 120 + 30 * k, 20.0, 1, 0] for k in range(i % 5)] + [[1, 600.0, 500.0, 56.0, 4, -1]]
            self.records.append({"id": f"src/f{i}", "objs_c": objs})

    def image(self, rec):
        i = int(rec["id"].split("f")[-1])
        rng = np.random.default_rng(i)
        return (rng.random((900, 1100, 3)) * 80 + 120).astype(np.uint8)


def test_progress_parser_both_formats():
    p = progress_parser(epochs_total=10)
    assert p("noise\nPLASMO_PROGRESS 2 30 50 100\n") == (2 + 0.5) / 30
    assert abs(p("Epoch: [3]  [ 20/200]  eta: 0:01:00") - (3 + 0.1) / 10) < 1e-12
    assert p("nothing here") is None


def test_run_killable_smoke_stop_projects_hours(tmp_path):
    child = ("import time,sys\n"
             "for i in range(10000):\n"
             "    print(f'PLASMO_PROGRESS 0 100 {i+1} 1000', flush=True)\n"
             "    time.sleep(0.05)\n")
    st = run_killable([sys.executable, "-c", child], tmp_path / "child.log", None, smoke_s=12,
                      progress=progress_parser(100))
    assert st == "partial"
    sm = json.loads((tmp_path / "smoke.json").read_text())
    assert sm["stopped_by"] == "smoke" and sm["n_progress_samples"] >= 2
    # ~20 batches/s of 100k total -> ~1.4 h; allow a wide band for slow CI machines
    assert 0.5 < sm["projected_total_hours"] < 20


def test_export_tiles_parallel_matches_serial(tmp_path):
    reader = FakeReader()
    recs = {"train": reader.records[:8], "val": reader.records[8:]}
    s1 = export_tiles(reader, recs, tmp_path / "a", 0.75, tile=320, coco=True, workers=1)
    s2 = export_tiles(reader, recs, tmp_path / "b", 0.75, tile=320, coco=True, workers=2)
    assert s1 == s2 and s1["train"]["tiles"] > 0
    for split in ("train", "val"):
        la = sorted(p.name for p in (tmp_path / "a" / "labels" / split).glob("*.txt"))
        lb = sorted(p.name for p in (tmp_path / "b" / "labels" / split).glob("*.txt"))
        assert la == lb
        ca = json.loads((tmp_path / "a" / "images" / split / "_annotations.coco.json").read_text())
        cb = json.loads((tmp_path / "b" / "images" / split / "_annotations.coco.json").read_text())
        assert ca == cb
    # resumable: a second call returns the stored stats without re-tiling
    assert export_tiles(reader, recs, tmp_path / "a", 0.75, tile=320, coco=True, workers=1) == s1


def test_stop_when_the_current_epoch_cannot_finish():
    from plasmolite.baselines.common import cannot_finish_epoch

    epochs = 30
    # 30 epochs at 1 h each: the whole run advances 1/30 per hour. Six samples, 10 min apart, starting in epoch 4.
    samples = [(600.0 * i, (4.0 + i / 6.0) / epochs) for i in range(6)]  # last sample: 5/6 through epoch 4
    assert not cannot_finish_epoch(samples, epochs, remaining_s=3600)       # 10 min + pad to go: fits
    assert cannot_finish_epoch(samples, epochs, remaining_s=800)            # 600 s + 300 s pad > 800 s
    assert not cannot_finish_epoch(samples[:3], epochs, remaining_s=10)     # too few samples for a stable rate
    done = [(600.0 * i, min(1.0, (29.0 + i / 4.0) / epochs)) for i in range(6)]
    assert done[-1][1] == 1.0 and not cannot_finish_epoch(done, epochs, remaining_s=10)  # final evaluation running
    assert not cannot_finish_epoch(samples, 0, remaining_s=10)


# ------------------------------ rfdetr resume

def test_pick_resume_prefers_last_then_highest_epoch():
    d = "/k/out"
    assert pick_resume([f"{d}/checkpoint_9.ckpt", f"{d}/last.ckpt", f"{d}/checkpoint_best_ema.pth"]) == f"{d}/last.ckpt"
    # numeric, not lexicographic ("checkpoint_9" > "checkpoint_19" as text)
    assert pick_resume([f"{d}/checkpoint_9.ckpt", f"{d}/checkpoint_19.ckpt"]) == f"{d}/checkpoint_19.ckpt"
    assert pick_resume([f"{d}/checkpoint.pth"]) == f"{d}/checkpoint.pth"
    assert pick_resume([f"{d}/checkpoint_best_ema.pth"]) is None and pick_resume([]) is None


def test_child_script_inlines_the_picker():
    s = train_script()
    compile(s, "rfdetr_train.py", "exec")
    assert "def pick_resume(" in s and "resume = pick_resume(" in s and "getmtime" not in s


def test_csv_step_reads_the_last_row(tmp_path):
    p = tmp_path / "metrics.csv"
    p.write_text("epoch,step,train/lr\n0,49,1e-4\n0,99,1e-4\n", encoding="utf-8")
    assert _csv_step(p) == (0, 99)


def test_csv_step_ignores_rows_from_earlier_sessions(tmp_path):
    p = tmp_path / "metrics.csv"
    p.write_text("epoch,step,train/lr\n16,23000,1e-5\n17,24500,1e-5\n", encoding="utf-8")
    assert _csv_step(p, skip_lines=3) is None  # nothing written yet in this session
    with open(p, "a", encoding="utf-8") as fh:
        fh.write("17,24550,1e-5\n")
    assert _csv_step(p, skip_lines=3) == (17, 24550)


def test_csv_step_missing_file(tmp_path):
    assert _csv_step(tmp_path / "nope.csv") is None


def test_tail_text_never_reads_an_earlier_session(tmp_path):
    p = tmp_path / "rfdetr_train.log"
    p.write_text("Val (ema) (Epoch 17/30)\n", encoding="utf-8")
    start = p.stat().st_size
    assert _tail_text(p, since=start) == ""
    with open(p, "a", encoding="utf-8") as fh:
        fh.write("Val (ema) (Epoch 18/30)\n")
    assert "Epoch 18/30" in _tail_text(p, since=start) and "17/30" not in _tail_text(p, since=start)
