"""Dataset readers, label harmonisation and site exclusion."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import yaml
from PIL import Image

from plasmolite.data import harmonize as hz
from plasmolite.data.cache import CLS_PARASITE, CLS_WBC, SHAPE_CIRCLE, SHAPE_POINT
from plasmolite.data.sources import nlm_rows_to_objs, parse_nlm_txt, scan_lacuna_gh, scan_lacuna_ug, scan_nlm_pv
from plasmolite.data.sudan import _index_members, _resolve_member
from plasmolite.data.synthetic import render_field
from plasmolite.pipeline.config import expand_runs
from plasmolite.pipeline.runs import excluded_sites, keep_sites, tiles_name

ROOT = Path(__file__).resolve().parents[1]


# ------------------------------ harmonize

@pytest.mark.parametrize("o", range(1, 9))
def test_exif_point_mapping_roundtrip_and_pixels(o):
    w, h = 40, 30
    img = np.zeros((h, w), np.uint8)
    x, y = 7, 21
    img[y, x] = 255
    pil = Image.fromarray(img)
    # PIL's own display transform for this orientation
    method = {2: Image.Transpose.FLIP_LEFT_RIGHT, 3: Image.Transpose.ROTATE_180, 4: Image.Transpose.FLIP_TOP_BOTTOM,
              5: Image.Transpose.TRANSPOSE, 6: Image.Transpose.ROTATE_270, 7: Image.Transpose.TRANSVERSE,
              8: Image.Transpose.ROTATE_90}.get(o)
    disp = np.asarray(pil.transpose(method) if method is not None else pil)
    yd, xd = np.argwhere(disp == 255)[0]
    px, py = hz.raw_to_display(x + 0.5, y + 0.5, w, h, o)
    assert (int(np.floor(px)), int(np.floor(py))) == (xd, yd)
    rx, ry = hz.display_to_raw(px, py, w, h, o)
    assert np.allclose([rx, ry], [x + 0.5, y + 0.5])
    assert hz.display_dims(w, h, o) == (disp.shape[1], disp.shape[0])


def test_fov_fit_recovers_circle():
    rng = np.random.default_rng(0)
    rgb, _ = render_field(rng, 800, 600, n_par=5, n_wbc=3)
    fov = hz.estimate_fov(rgb)
    assert fov["ok"]
    expected_r = 0.46 * 600 * 1.25
    assert abs(fov["r"] - expected_r) / expected_r < 0.03
    assert abs(fov["cx"] - 400) < 15 and abs(fov["cy"] - 300) < 15


def test_fov_absent_is_flagged():
    flat = np.full((300, 400, 3), 220, np.uint8)
    assert not hz.estimate_fov(flat)["ok"]


def test_frame_decision_finds_display_frame(tmp_path):
    rng = np.random.default_rng(1)
    rgb, objs = render_field(rng, 640, 480, n_par=30, n_wbc=4)
    path = tmp_path / "rot.jpg"
    ex = Image.Exif()
    ex[hz.TAG_ORIENTATION] = 6
    Image.fromarray(rgb).save(path, exif=ex, quality=95)
    w, h = 640, 480
    disp_objs = []
    for c, x, y, d, s, sp in objs:  # labels drawn in the EXIF display frame (browser annotation tools)
        xd, yd = hz.raw_to_display(x, y, w, h, 6)
        disp_objs.append([c, float(xd), float(yd), d, s, sp])
    rec = {"id": "t", "path": str(path), "objs": disp_objs, "label_frame": "auto", "coord_mode": "abs"}
    a = hz.analyse_image(rec)
    assert a["orientation"] == 6
    assert a["frame"] == "display", a["frame_info"]
    rec.update(a)
    hz.finalize_objects(rec)
    got = np.array([[o[1], o[2]] for o in rec["objs_raw"]])
    want = np.array([[o[1], o[2]] for o in objs])
    assert np.abs(got - want).max() < 1e-6


def _zoomed_field(w, h, d, cx=None, cy=None, gradient=True):
    """Bright smear field inside a circle of diameter d, near-black outside; optional strong illumination gradient."""
    rng = np.random.default_rng(0)
    cx = w / 2 if cx is None else cx
    cy = h / 2 if cy is None else cy
    yy, xx = np.mgrid[0:h, 0:w]
    inside = np.hypot(xx + 0.5 - cx, yy + 0.5 - cy) <= d / 2
    field = np.full((h, w), 205.0)
    if gradient:  # vignetting / uneven lamp: right side much dimmer (defeats a global Otsu split)
        field *= 1.0 - 0.55 * (xx / w)
    field += rng.normal(0, 4, (h, w))
    img = np.where(inside, field, 8.0)
    return np.clip(np.stack([img * 0.95, img * 0.85, img], -1), 0, 255).astype(np.uint8)


@pytest.mark.parametrize("d_rel,cx_rel", [(0.97, 0.5), (0.92, 0.55), (0.85, 0.5)])
def test_fov_zoomed_capture_recovers_diameter(d_rel, cx_rel):
    w, h = 800, 600
    d = d_rel * np.hypot(w, h)  # circle about as large as the frame: only corners are dark
    fov = hz.estimate_fov(_zoomed_field(w, h, d, cx=cx_rel * w))
    est = 2 * fov["r"] if fov["ok"] else fov.get("corner_d")
    assert est is not None, fov
    assert abs(est - d) / d < 0.06, (est, d, fov.get("method"), fov.get("reason"))


def test_fov_no_dark_pixels_gives_diagonal_lower_bound():
    w, h = 800, 600
    fov = hz.estimate_fov(_zoomed_field(w, h, 2.0 * np.hypot(w, h), gradient=False))
    assert not fov["ok"] and abs(fov["corner_d"] - np.hypot(w, h)) < 1e-6
    rec = {"fov": {**fov, "corner_d": fov["corner_d"]}, "raw_w": w, "raw_h": h}
    s, method = hz.scale_for(rec, 1400.0, None)
    assert method == "fov_corner" and abs(s - 1400.0 / np.hypot(w, h)) < 1e-9


def _rotated_labelled_image(tmp_path, orientation=6, cx_rel=0.62, cy_rel=0.45, n=60):
    """Off-centre field of view with faint objects, saved with an EXIF orientation; labels given in BOTH frames."""
    w, h = 640, 480
    d = 0.8 * h
    rgb = _zoomed_field(w, h, d, cx=cx_rel * w, cy=cy_rel * h, gradient=False)
    rng = np.random.default_rng(5)
    ang, rad = rng.uniform(0, 2 * np.pi, n), 0.45 * d * np.sqrt(rng.uniform(0, 1, n))
    xs, ys = cx_rel * w + rad * np.cos(ang), cy_rel * h + rad * np.sin(ang)
    path = tmp_path / f"rot{orientation}.jpg"
    ex = Image.Exif()
    ex[hz.TAG_ORIENTATION] = orientation
    Image.fromarray(rgb).save(path, exif=ex, quality=95)
    raw = [[0, float(x), float(y), 12.0, 0, -1] for x, y in zip(xs, ys)]
    disp = []
    for c, x, y, dd, s, sp in raw:
        xd, yd = hz.raw_to_display(x, y, w, h, orientation)
        disp.append([c, float(xd), float(yd), dd, s, sp])
    return path, raw, disp


@pytest.mark.parametrize("orientation", [3, 6, 8])
def test_frame_from_fov_containment_with_offcentre_field_and_faint_objects(tmp_path, orientation):
    """With an off-centre field and faint objects, geometry (not the stain score) must decide the label frame."""
    path, raw, disp = _rotated_labelled_image(tmp_path, orientation)
    for objs, want in ((disp, "display"), (raw, "raw")):
        rec = {"id": "t", "path": str(path), "objs": objs, "label_frame": "auto", "coord_mode": "abs"}
        a = hz.analyse_image(rec)
        assert a["frame"] == want, a["frame_info"]
        assert a["frame_info"]["reason"] == "fov_containment", a["frame_info"]
        assert a["frame_info"]["inside_fov"][want] > 0.99


def test_documented_frame_is_kept_and_identity_orientation_is_raw(tmp_path):
    path, raw, disp = _rotated_labelled_image(tmp_path, 6)
    rec = {"id": "t", "path": str(path), "objs": disp, "label_frame": "display", "coord_mode": "abs"}
    a = hz.analyse_image(rec)
    assert a["frame"] == "display" and a["frame_info"]["reason"] == "documented"
    assert a["frame_info"]["inside_fov"]["display"] > 0.99 > a["frame_info"]["inside_fov"]["raw"]
    p1, raw1, _ = _rotated_labelled_image(tmp_path, 1)
    a1 = hz.analyse_image({"id": "t", "path": str(p1), "objs": raw1, "label_frame": "display", "coord_mode": "abs"})
    assert a1["frame"] == "raw" and a1["frame_info"]["reason"] == "identity_orientation"


def _qc_rec(i, frame, inside, source="src", model="phone", orientation=6, n=100):
    """Record with n labels of which a share `inside` lies within a field of view centred at (500, 500), r = 400."""
    k = int(round(n * inside))
    objs = [[0, 500.0, 500.0, 10.0, 0, -1]] * k + [[0, 990.0, 990.0, 10.0, 0, -1]] * (n - k)
    return {"id": f"{source}/{i}", "source": source, "group": f"g{i % 2}", "model": model, "orientation": orientation,
            "frame": frame, "fov": {"ok": True, "cx": 500.0, "cy": 500.0, "r": 400.0}, "objs_raw": objs}


def test_frame_qc_passes_clean_data_and_flags_misframed_or_mixed_cells():
    clean = [_qc_rec(i, "display", 1.0) for i in range(6)]
    qc = hz.frame_qc(clean, min_inside=0.95, min_labels=200)
    assert qc["violations"] == [] and qc["sources"]["src"]["inside"] == 1.0
    assert qc["cells"]["src|phone|6"]["frames"] == {"display": 6}
    mixed = [_qc_rec(i, "display" if i % 2 else "raw", 1.0 if i % 2 else 0.6) for i in range(6)]
    bad = hz.frame_qc(mixed, min_inside=0.95, min_labels=200)["violations"]
    assert any("mixed label frames" in v for v in bad)
    assert any(v.startswith("source src") and "inside the field of view" in v for v in bad)
    # identity-orientation images never count as a frame mix, and tiny cells are not enforced
    few = [_qc_rec(0, "raw", 0.5, orientation=1, n=20)]
    assert hz.frame_qc(few, min_inside=0.95, min_labels=200)["violations"] == []


# ------------------------------ sources

def test_parse_nlm_circle_and_point():
    text = "2,4032,3024\n0-1,Parasite,No_Comment,Circle,2,100,200,100,210\n0-2,White_Blood_Cell,No_Comment,Point,1,5.5,6\n"
    header, rows = parse_nlm_txt(text)
    issues = []
    objs = nlm_rows_to_objs(rows, 0, issues, "t", "x")
    assert header == [2, 4032, 3024] and not issues
    assert objs[0][:5] == [CLS_PARASITE, 100.0, 200.0, 20.0, SHAPE_CIRCLE]
    assert objs[1][0] == CLS_WBC and objs[1][3] == -1.0 and objs[1][4] == SHAPE_POINT


def test_pv_annotation_names_without_underscore_are_matched(tmp_path):
    base = tmp_path / "pv"
    (base / "All_PvTk" / "PvTk21").mkdir(parents=True)
    (base / "All_annotations" / "PvTk21").mkdir(parents=True)
    (base / "All_PvTk" / "PvTk21" / "20190502_110341.jpg").write_bytes(b"x")
    (base / "All_annotations" / "PvTk21" / "20190502110341.txt").write_text(
        "1,4032,3024\n9-1,Parasitized,No_Comment,Circle,2,10,10,20,10\n")
    issues = []
    recs = scan_nlm_pv(base, issues)
    assert len(recs) == 1 and recs[0]["annotated"] and recs[0]["ann_classes"] == ["parasite"]
    assert recs[0]["objs"][0][5] == 1  # species index of Pv


def test_lacuna_ug_neg_rows_and_wbc_mask(tmp_path):
    (tmp_path / "images").mkdir()
    for n in ("a.jpg", "b.jpg"):
        (tmp_path / "images" / n).write_bytes(b"x")
    (tmp_path / "Train.csv").write_text(
        "Image_ID,class,confidence,ymin,xmin,ymax,xmax\n"
        "a.jpg,Trophozoite,1.0,10,20,30,40\n"
        "b.jpg,NEG,1.0,0,0,0,0\n")
    recs = {r["id"]: r for r in scan_lacuna_ug(tmp_path, [])}
    a, b = recs["lacuna_ug/a"], recs["lacuna_ug/b"]
    assert a["field_label"] == 1 and a["ann_classes"] == ["parasite"]  # no WBC boxes -> WBC unknown
    assert b["field_label"] == 0 and b["objs"] == []
    assert a["objs"][0][1:4] == [30.0, 20.0, 20.0]


def test_lacuna_gh_yolo(tmp_path):
    (tmp_path / "images").mkdir()
    (tmp_path / "labels_yolo").mkdir()
    (tmp_path / "images" / "3.jpg").write_bytes(b"x")
    (tmp_path / "labels_yolo" / "3.txt").write_text("0 0.5 0.5 0.01 0.02\n1 0.2 0.2 0.05 0.05\n")
    recs = scan_lacuna_gh(tmp_path, [])
    assert recs[0]["coord_mode"] == "norm" and recs[0]["ann_classes"] == ["parasite", "wbc"]
    assert recs[0]["norm_wh"][0] == [0.01, 0.02]


def test_nlm_folders_sharing_a_sample_code_form_one_leakage_group():
    from plasmolite.data.sources import nlm_group

    assert nlm_group("TF98_CT12") == nlm_group("TF141_CT12") == nlm_group("TF146_CT12") == "nlm:CT12"
    assert nlm_group("TF123_1542") == nlm_group("TF4N_1542")
    assert nlm_group("TF26_15_33") == "nlm:15_33" != nlm_group("TF209_15_39")
    assert nlm_group("PvTk17") == "nlm:PvTk17"


def test_duplicate_annotation_rows_are_dropped_per_class():
    from plasmolite.data.sources import dedupe_objects

    objs = [[0, 100.0, 100.0, 20.0, 2, -1], [0, 101.0, 99.0, 21.0, 2, -1], [1, 100.5, 100.0, 50.0, 2, -1],
            [0, 110.0, 100.0, 20.0, 2, -1]]
    kept, dropped = dedupe_objects(objs, tol=2.0)
    assert dropped == 1 and [o[1] for o in kept] == [100.0, 100.5, 110.0]


# ------------------------------ sudan resolver

def _m(name: str):
    return SimpleNamespace(name=name)


def test_exact_path_wins():
    members = [_m("GS/thick/images/Negative Samples/0171a1_1/x.png"),
               _m("GS/thick/images/Negative Samples/other/x.png")]
    by_name, by_stem = _index_members(members)
    issues = []
    got = _resolve_member(by_name, by_stem, "GS", "Negative Samples", "0171a1_1", "x", issues)
    assert got.name.endswith("0171a1_1/x.png") and not issues


def test_unique_stem_fallback_recovers_a_renamed_folder():
    members = [_m("GS/thick/images/Negative Samples/0171a_1/x.png"),
               _m("GS/thick/images/Negative Samples/other/y.png")]
    by_name, by_stem = _index_members(members)
    issues = []
    got = _resolve_member(by_name, by_stem, "GS", "Negative Samples", "0171a1_1", "x", issues)
    assert got.name.endswith("0171a_1/x.png")
    assert issues and "resolved by unique image stem" in issues[0]["reason"]


def test_ambiguous_stem_is_rejected():
    members = [_m("GS/thick/images/Negative Samples/a/x.png"),
               _m("GS/thick/images/Negative Samples/b/x.png")]
    by_name, by_stem = _index_members(members)
    issues = []
    assert _resolve_member(by_name, by_stem, "GS", "Negative Samples", "c", "x", issues) is None
    assert "ambiguous" in issues[0]["reason"]


def test_truly_missing_image_is_logged():
    by_name, by_stem = _index_members([])
    issues = []
    assert _resolve_member(by_name, by_stem, "GS", "Negative Samples", "f", "x", issues) is None
    assert issues[0]["reason"] == "GT row without image member"


# ------------------------------ exclude sites

def _run(kind="yolo", exclude=None, split="loso_BD"):
    train = {"input_scale": 0.75, **({"exclude_sites": exclude} if exclude is not None else {})}
    return {"run_id": "r", "kind": kind, "split": split, "train": train}


def test_keep_sites_filters_only_the_listed_sites():
    recs = [{"id": i, "site": s} for i, s in enumerate(["UG", "GH", "UG", "BD", "GH"])]
    assert [r["id"] for r in keep_sites(_run(exclude=["GH"]), recs)] == [0, 2, 3]
    assert keep_sites(_run(), recs) is recs and keep_sites(_run(exclude=[]), recs) is recs
    assert excluded_sites(_run(exclude=["GH", "UG"])) == {"GH", "UG"}


def test_tiles_of_a_run_without_a_site_are_never_shared_and_old_names_are_unchanged():
    assert tiles_name(_run()) == "tiles_loso_BD_0.75_yolo_wb1"                   # what earlier runs stored on disk
    assert tiles_name(_run(kind="rfdetr", split="pooled")) == "tiles_pooled_0.75_coco_wb1"
    assert tiles_name(_run(exclude=["GH"])) == "tiles_loso_BD_0.75_yolo_wb1_noGH"
    assert tiles_name(_run(exclude=["UG", "GH"])) == "tiles_loso_BD_0.75_yolo_wb1_noGH-UG"


def test_the_uganda_only_runs_differ_from_their_counterparts_only_by_the_excluded_site():
    cfg = yaml.safe_load((ROOT / "configs" / "pipeline.yaml").read_text(encoding="utf-8"))
    runs = {r["run_id"]: r for r in expand_runs(cfg)}
    for base, noGH in (("E1_heatnet_s", "E1_heatnet_s_noGH"), ("B1_yolo26n", "B1_yolo26n_noGH")):
        for s in (0, 1, 2):
            a, b = runs[f"{base}__loso_BD__s{s}"], runs[f"{noGH}__loso_BD__s{s}"]
            assert a["key"] != b["key"] and b["train"]["exclude_sites"] == ["GH"]
            assert {k: v for k, v in b["train"].items() if k != "exclude_sites"} == a["train"]
            assert (a["model"], a["kind"], a.get("weights"), a.get("package")) == (b["model"], b["kind"], b.get("weights"),
                                                                                    b.get("package"))


def test_seeds_other_than_zero_get_their_own_tile_folder():
    assert tiles_name({**_run(), "seed": 0}) == "tiles_loso_BD_0.75_yolo_wb1"            # unchanged for seed 0
    assert tiles_name({**_run(kind="rfdetr", split="pooled"), "seed": 1}) == "tiles_pooled_0.75_coco_wb1_s1"
    assert tiles_name({**_run(exclude=["GH"]), "seed": 2}) == "tiles_loso_BD_0.75_yolo_wb1_noGH_s2"


def test_the_second_stage_on_the_uganda_only_parent_inherits_its_excluded_site():
    cfg = yaml.safe_load((ROOT / "configs" / "pipeline.yaml").read_text(encoding="utf-8"))
    runs = {r["run_id"]: r for r in expand_runs(cfg)}
    for s in (0, 1, 2):
        c = runs[f"C1_cascade_s_noGH__loso_BD__s{s}"]
        assert c["parent"] == f"E1_heatnet_s_noGH__loso_BD__s{s}" and c["train"]["exclude_sites"] == ["GH"]
        assert c["kind"] == "cascade" and c["seed"] == s
        assert "exclude_sites" not in runs[f"C1_cascade_s__loso_GH__s{s}"]["train"]       # parents without it: unchanged
