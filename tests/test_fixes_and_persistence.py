"""Regression tests for Issue 1 (unique Streamlit keys), Issue 2 (dense H&E nuclear recall &
QC zoom / resolution guardrail), and Issue 3 (SQLite + per-run folder local persistence)."""

from __future__ import annotations

import ast
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest
from scipy.spatial import cKDTree

from weaver_histo import Params, analyze, charts, demo, viz
from weaver_histo.report import Sample
from weaver_histo.storage import LocalStore

REPO_ROOT = Path(__file__).resolve().parents[1]
APP_DIR = REPO_ROOT / "app"


# ------------------------------------------------------------------------------
# Issue 1: Unique Element Keys & Multi-Sample Rendering
# ------------------------------------------------------------------------------


def test_every_plotly_chart_in_app_has_explicit_key():
    """Static AST audit: every st.plotly_chart(...) call across app/ must pass an explicit key=."""
    missing: list[str] = []
    for py_file in sorted(APP_DIR.glob("*.py")):
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "plotly_chart":
                kw_names = {kw.arg for kw in node.keywords}
                if "key" not in kw_names:
                    missing.append(f"{py_file.name}:{node.lineno}")
    assert not missing, f"st.plotly_chart calls missing explicit key=: {missing}"


def test_multi_sample_rendering_has_zero_duplicate_element_ids():
    """Rendering 2+ samples simultaneously (including two H&E samples with empty capsule charts)
    must not raise StreamlitDuplicateElementId."""
    from streamlit.testing.v1 import AppTest

    _, res_he = demo.run_demo_image("he")
    _, res_tri = demo.run_demo_image("trichrome")

    # Two H&E samples (identical empty capsule figures) + one Trichrome sample = hardest duplicate test
    s1 = Sample(
        "Slide A · Section 1",
        dict(res_he.summary),
        res_he.cells.copy(),
        res_he.notes,
        res_he.profile,
        True,
        "slide_a.tif",
        1,
    )
    s2 = Sample(
        "Slide A · Section 2",
        dict(res_he.summary),
        res_he.cells.copy(),
        res_he.notes,
        res_he.profile,
        True,
        "slide_a.tif",
        2,
    )
    s3 = Sample(
        "Slide B · Section 1",
        dict(res_tri.summary),
        res_tri.cells.copy(),
        res_tri.notes,
        res_tri.profile,
        True,
        "slide_b.tif",
        1,
    )

    at = AppTest.from_file(str(APP_DIR / "streamlit_app.py"), default_timeout=45)
    at.session_state["img_samples"] = [s1, s2, s3]
    at.session_state["img_views"] = {s1.name: res_he, s2.name: res_he, s3.name: res_tri}
    at.session_state["img_is_demo"] = False
    at.run()

    assert not at.exception, f"Multi-sample rendering raised exception: {[str(e.value) for e in at.exception]}"


# ------------------------------------------------------------------------------
# Issue 2: Dense-Cellularity H&E Recall (> 85% incl. touching pairs) & Guardrails
# ------------------------------------------------------------------------------


def _build_dense_dim_he_tile(seed: int = 123) -> tuple[np.ndarray, list[tuple[float, float]]]:
    """Build a challenging 640x640 (0.5 µm/px) H&E tile with dim/warm background illumination
    and 150 planted nuclei including 25 tightly touching/clustered nuclear pairs (50 clustered nuclei)."""
    rng = np.random.default_rng(seed)
    H = W = 640
    # Warm, slightly dim brightfield illumination (not pure 255 white!)
    img = np.empty((H, W, 3), dtype=np.float32)
    img[:] = (218.0, 208.0, 198.0)  # dim warm glass background
    # Stained eosinophilic tissue covering central 540x540 area
    img[50:590, 50:590] = (198.0, 148.0, 174.0)
    img += rng.normal(0, 2.5, (H, W, 1))

    canvas = np.clip(img, 0, 255).astype(np.uint8)
    centers: list[tuple[float, float]] = []
    occupied = np.zeros((H, W), dtype=bool)

    def draw_nucleus(cx: int, cy: int, rad_x: int, rad_y: int):
        # Moderate realistic Hematoxylin purple-blue under dim warm illumination
        col = (
            int(rng.integers(72, 102)),
            int(rng.integers(48, 76)),
            int(rng.integers(112, 142)),
        )
        ang = float(rng.uniform(0, 180))
        cv2.ellipse(canvas, (cx, cy), (rad_x, rad_y), ang, 0, 360, col, -1, cv2.LINE_AA)
        centers.append((float(cx), float(cy)))

    # 1. Plant 25 touching/clustered pairs (50 nuclei separated by ~10-12 px = 5-6 µm, overlapping edges)
    pairs_placed = 0
    tries = 0
    while pairs_placed < 25 and tries < 8000:
        tries += 1
        x1 = int(rng.integers(80, 550))
        y1 = int(rng.integers(80, 550))
        ang = float(rng.uniform(0, 2 * np.pi))
        sep = float(rng.uniform(11.0, 13.0))
        x2 = int(round(x1 + sep * np.cos(ang)))
        y2 = int(round(y1 + sep * np.sin(ang)))
        if not (75 <= x2 <= 565 and 75 <= y2 <= 565):
            continue
        if occupied[y1 - 14 : y1 + 15, x1 - 14 : x1 + 15].any() or occupied[y2 - 14 : y2 + 15, x2 - 14 : x2 + 15].any():
            continue
        occupied[y1 - 12 : y1 + 13, x1 - 12 : x1 + 13] = True
        occupied[y2 - 12 : y2 + 13, x2 - 12 : x2 + 13] = True
        draw_nucleus(x1, y1, 7, 6)
        draw_nucleus(x2, y2, 7, 6)
        pairs_placed += 1

    # 2. Plant 100 individual nuclei across the tissue
    singles = 0
    tries = 0
    while singles < 100 and tries < 10000:
        tries += 1
        x = int(rng.integers(75, 565))
        y = int(rng.integers(75, 565))
        if occupied[y - 12 : y + 13, x - 12 : x + 13].any():
            continue
        occupied[y - 11 : y + 12, x - 11 : x + 12] = True
        draw_nucleus(x, y, int(rng.integers(6, 9)), int(rng.integers(5, 7)))
        singles += 1

    canvas = cv2.GaussianBlur(canvas, (0, 0), 0.7)
    return canvas, centers


def test_dense_he_nuclear_recall_exceeds_85_percent():
    """Upgraded Ruifrok-Johnston + white-ref + peak_local_max detector achieves >85% recall on dense dim H&E."""
    tile, truth_px = _build_dense_dim_he_tile()
    assert len(truth_px) == 150

    um_per_px = 0.5
    res = analyze(tile, Params(stain="he", um_per_px=um_per_px))
    det_xy = np.column_stack([res.cells["x_um"].to_numpy() / um_per_px, res.cells["y_um"].to_numpy() / um_per_px])
    truth_xy = np.asarray(truth_px, dtype=float)

    assert len(det_xy) >= 125, f"Severe under-detection: only {len(det_xy)} detected out of 150"

    # Match each ground-truth nucleus to nearest detected centroid within 7 px (3.5 µm)
    tree = cKDTree(det_xy)
    dists, matched_idx = tree.query(truth_xy)
    # Count distinct matched detections so one merged blob cannot match both halves of a touching pair
    matched_unique = set()
    for d, idx in zip(dists, matched_idx, strict=True):
        if d <= 7.5:
            matched_unique.add(int(idx))
    recall = len(matched_unique) / len(truth_xy)
    assert recall > 0.85, f"Expected >85% recall on dense dim H&E (incl. touching pairs), got {recall:.1%}"
    # and no inflated count: most detections must sit on a real nucleus
    d_det, _ = cKDTree(truth_xy).query(det_xy)
    precision = float((d_det <= 7.5).mean())
    assert precision > 0.85, f"Expected >85% precision (few false detections), got {precision:.1%}"


def test_dense_he_recall_uncalibrated():
    """Same tile without a pixel size: lengths are pixels, and nuclei must still be found."""
    tile, truth_px = _build_dense_dim_he_tile()
    res = analyze(tile, Params(stain="he"))
    det = np.column_stack([res.cells["x_px"].to_numpy(), res.cells["y_px"].to_numpy()])
    d, idx = cKDTree(det).query(np.asarray(truth_px, float))
    recall = len({int(i) for dd, i in zip(d, idx, strict=True) if dd <= 7.5}) / len(truth_px)
    assert recall > 0.85, f"uncalibrated recall {recall:.1%}"


def test_auto_line_width_qc_zoom_and_resolution_guardrail():
    assert viz.auto_line_width((400, 400, 3)) == 1
    assert viz.auto_line_width((920, 920, 3)) == 1
    assert viz.auto_line_width((1200, 1200, 3)) == 2
    assert viz.auto_line_width((2400, 2400, 3)) == 4

    _, res = demo.run_demo_image("trichrome")
    qc_img, n_crop, fov = viz.qc_zoom_crop(res, palette="colorblind")
    assert qc_img.ndim == 3 and qc_img.shape[2] == 3
    assert n_crop > 0 and fov is not None and fov > 0

    if str(APP_DIR) not in sys.path:
        sys.path.insert(0, str(APP_DIR))
    import ui_common as ui

    hi_res = Sample("hi", res.summary, res.cells, res.notes, res.profile, calibrated=True)
    assert not ui.is_low_resolution_overview(hi_res, res.rgb.shape)

    low_cal = Sample("lo_cal", {**res.summary, "um_per_px": 4.5}, res.cells, [], None, calibrated=True)
    assert ui.is_low_resolution_overview(low_cal, (400, 991, 3))

    macro_uncal = Sample(
        "macro",
        {"n_objects": 12, "ref_nucleus_area_px2": 6.0},
        res.cells.head(12),
        ["This looks like a slide overview (macro) image"],
        None,
        calibrated=False,
    )
    assert ui.is_low_resolution_overview(macro_uncal, (375, 991, 3))


# ------------------------------------------------------------------------------
# Issue 3: Local Persistence Save -> Reload -> Rename -> Compare -> Delete
# ------------------------------------------------------------------------------


def test_local_store_persistence_round_trip(tmp_path):
    store = LocalStore(base_dir=tmp_path / ".weaver_histo_data")
    assert store.list_runs().empty

    name_tri, res_tri = demo.run_demo_image("trichrome")
    name_he, res_he = demo.run_demo_image("he")
    smp_tri = Sample(name_tri, res_tri.summary, res_tri.cells, res_tri.notes, res_tri.profile, True, name_tri, 1)
    smp_he = Sample(name_he, res_he.summary, res_he.cells, res_he.notes, res_he.profile, True, name_he, 1)

    rid1 = store.save_run(
        [smp_tri], {smp_tri.name: res_tri}, label="Mouse 4 — Day 28 Trichrome", notes="Alginate hydrogel", mode="image"
    )
    rid2 = store.save_run(
        [smp_he], {smp_he.name: res_he}, label="Mouse 2 — Day 14 H&E", notes="Control implant", mode="image"
    )

    runs = store.list_runs()
    assert len(runs) == 2
    assert set(runs["run_id"]) == {rid1, rid2}
    assert store.get_overlay_bytes(rid1) is not None

    # Verify reload restores full KPIs, nuclei, spatial profile, masks, and capsule thickness
    meta, loaded_samples, loaded_views = store.load_run(rid1)
    assert meta["label"] == "Mouse 4 — Day 28 Trichrome"
    assert meta["notes"] == "Alginate hydrogel"
    assert len(loaded_samples) == 1
    lsmp = loaded_samples[0]
    lres = loaded_views[lsmp.name]
    assert lsmp.summary["n_whole_nuclei"] == smp_tri.summary["n_whole_nuclei"]
    assert len(lsmp.cells) == len(smp_tri.cells)
    assert lsmp.profile is not None and len(lsmp.profile) == len(smp_tri.profile)
    assert lres.capsule_thickness is not None and len(lres.capsule_thickness) > 0

    # Verify restored object renders overlays, QC zoom, and capsule chart seamlessly
    ov = viz.make_overlay(lres, line_width=1, palette="colorblind", add_scale_bar=True)
    assert ov.shape == res_tri.rgb.shape
    qc, n_c, _ = viz.qc_zoom_crop(lres)
    assert n_c > 0 and qc.ndim == 3
    fig_cap = charts.capsule_thickness_chart(lres.capsule_thickness, stain="trichrome", calibrated=True)
    assert len(fig_cap.data) >= 1

    # Verify Rename & Multi-Run Comparison chart
    store.rename_run(rid1, "Mouse 4 — Day 28 Trichrome (Verified)", "Updated notes")
    runs_after = store.list_runs()
    assert "Mouse 4 — Day 28 Trichrome (Verified)" in set(runs_after["label"])
    cmp_fig = charts.multi_run_comparison_chart(runs_after, "n_whole_nuclei", "Whole Nuclei Detected", "nuclei")
    assert len(cmp_fig.data) == 1

    # Verify manual annotation persistence round-trip
    pts = [(1, 120.5, 240.0, 2), (1, 150.0, 180.0, 3)]
    store.save_region_corrections("demo_slide.tif", pts, ["background", "host_tissue", "matrix"])
    loaded_pts = store.load_region_corrections("demo_slide.tif")
    assert loaded_pts == pts

    corr = [{"section_id": 1, "x_um": 50.0, "y_um": 60.0, "original_state": "pale", "verified_state": "intact"}]
    store.save_state_corrections("demo_slide.tif", corr)
    assert store.load_state_corrections("demo_slide.tif") == corr

    # Verify Delete removes both SQLite row and run directory
    store.delete_run(rid1)
    assert len(store.list_runs()) == 1
    with pytest.raises(KeyError):
        store.load_run(rid1)


# ------------------------------------------------------------------------------
# Review follow-ups: detector edge cases, white reference, storage robustness
# ------------------------------------------------------------------------------


def _ellipse_signal(size, items, seed=0):
    """Synthetic nuclear-signal image: background ~0.05 OD, nuclei 0.6 OD. items = (cy, cx, ry, rx, angle)."""
    from skimage.draw import ellipse

    rng = np.random.default_rng(seed)
    sig = rng.normal(0.05, 0.01, (size, size)).astype(np.float32)
    for cy, cx, ry, rx, ang in items:
        rr, cc = ellipse(cy, cx, ry, rx, (size, size), rotation=ang)
        sig[rr, cc] = 0.6
    return sig, np.ones((size, size), bool)


def test_uncalibrated_large_nuclei_are_not_size_filtered():
    """Uncalibrated 'um' are pixels: a 40x-scan nucleus of ~1000 px^2 must not be dropped as too big."""
    from weaver_histo import segment

    items = [(60 + 120 * (k // 5), 60 + 120 * (k % 5), 14, 22, 0.3 * k) for k in range(25)]
    sig, tissue = _ellipse_signal(620, items)
    labels, _ = segment.segment_nuclei(sig, tissue, s=1.0)
    assert labels.max() == 25


def test_touching_pairs_split_at_any_angle_and_elongated_nuclei_stay_whole():
    from weaver_histo import segment

    for ang in (0, 20, 45, 70, 90, 135):
        a = np.deg2rad(ang)
        items = [(40, 40, 6, 6, 0), (40 + 10 * np.sin(a), 40 + 10 * np.cos(a), 6, 6, 0)]
        sig, tissue = _ellipse_signal(80, items)
        n = segment.segment_nuclei(sig, tissue, s=0.5)[0].max()
        assert n == 2, f"touching pair at {ang} deg gave {n} objects"

    # elongated (fibroblast-like) nuclei, uncalibrated: one object each, not a chain of fragments
    items = [(50 + 100 * (k // 5), 50 + 100 * (k % 5), 3, 12, 0.4 * k) for k in range(25)]
    sig, tissue = _ellipse_signal(520, items)
    n = segment.segment_nuclei(sig, tissue, s=1.0)[0].max()
    assert 25 <= n <= 26, f"25 elongated nuclei gave {n} objects"


def test_white_reference_uses_glass_not_tissue():
    """A crop that is all tissue must not treat the tissue colour as 'white' (stroma would vanish)."""
    from weaver_histo import stains

    rng = np.random.default_rng(0)
    tissue = np.clip(np.full((200, 200, 3), (205, 150, 180), np.float32) + rng.normal(0, 3, (200, 200, 3)), 0, 255)
    tissue = tissue.astype(np.uint8)
    with_glass = np.concatenate([np.full((200, 200, 3), 242, np.uint8), tissue], axis=1)

    ref_t, src_t = stains.white_reference_info(tissue)
    ref_g, src_g = stains.white_reference_info(with_glass)
    assert src_t == "default" and np.allclose(ref_t, 255)
    assert src_g == "glass" and np.allclose(ref_g, 242, atol=2)

    e_tissue = stains.separate(tissue, "he")[1][20:80, 20:80].mean()
    e_glass = stains.separate(with_glass, "he")[1][20:80, 220:280].mean()
    assert e_tissue > 0.15 and abs(e_tissue - e_glass) / e_glass < 0.15

    # one slide-wide reference makes tiles directly comparable
    shared = stains.separate(tissue, "he", white_ref=ref_g)[1][20:80, 20:80].mean()
    assert shared == pytest.approx(e_glass, rel=1e-3)


def test_resolution_levels():
    if str(APP_DIR) not in sys.path:
        sys.path.insert(0, str(APP_DIR))
    import ui_common as ui

    def smp(um=None, ref_px=None, n=100, notes=()):
        summ = {"um_per_px": um if um is not None else float("nan"), "n_objects": n}
        if ref_px is not None:
            summ["ref_nucleus_area_px2"] = ref_px
        return Sample("s", summ, None, list(notes), None, calibrated=um is not None)

    assert ui.resolution_level(smp(um=0.5)) is None
    assert ui.resolution_level(smp(um=1.6)) == "reduced"
    assert ui.resolution_level(smp(um=3.0)) == "low"
    assert ui.resolution_level(smp(ref_px=5.0)) == "low"
    assert ui.resolution_level(smp(ref_px=15.0)) == "reduced"
    assert ui.resolution_level(smp(ref_px=150.0)) is None
    assert ui.resolution_level(smp(ref_px=150.0, notes=["This looks like a slide overview (macro) image"])) == "low"


def test_failed_save_leaves_no_partial_run(tmp_path, monkeypatch):
    store = LocalStore(base_dir=tmp_path / "data")
    name, res = demo.run_demo_image("trichrome")
    s = Sample(name, res.summary, res.cells, res.notes, res.profile, True, name, 1)

    def boom(*_a, **_k):
        raise OSError("disk full")

    monkeypatch.setattr("weaver_histo.exports.annotations_geojson", boom)
    with pytest.raises(OSError):
        store.save_run([s], {s.name: res}, label="will fail")
    assert store.list_runs().empty
    assert not any(store.runs_dir.iterdir()), "a failed save left files behind"


def test_correction_files_do_not_collide(tmp_path):
    store = LocalStore(base_dir=tmp_path / "data")
    store.save_region_corrections("mouse 4.svs", [(1, 1.0, 2.0, 1)], ["background"])
    store.save_region_corrections("mouse_4.svs", [(1, 9.0, 9.0, 1)], ["background"])
    assert store.load_region_corrections("mouse 4.svs") == [(1, 1.0, 2.0, 1)]
    assert store.load_region_corrections("mouse_4.svs") == [(1, 9.0, 9.0, 1)]


def test_default_data_dir_respects_env(tmp_path, monkeypatch):
    monkeypatch.setenv("WEAVER_HISTO_DATA", str(tmp_path / "custom"))
    assert LocalStore().base_dir == tmp_path / "custom"


@pytest.mark.slow
def test_whole_slide_run_reloads_with_section_coordinates(tmp_path):
    """A saved whole-slide run reloads into the image dashboard with nuclei on the section crop."""
    from streamlit.testing.v1 import AppTest

    _, _, res = demo.run_demo_whole_slide("trichrome")
    store = LocalStore(base_dir=tmp_path / "data")
    samples = [
        Sample(f"Section {sr.id}", sr.summary, sr.cells, sr.notes, sr.profile, calibrated=True, region_id=sr.id)
        for sr in res.sections
    ]
    views = {f"Section {sr.id}": sr for sr in res.sections}
    rid = store.save_run(samples, views, label="demo slide", mode="slide")

    _, lsamples, lviews = store.load_run(rid)
    for sr, ls in zip(res.sections, lsamples, strict=True):
        lres = lviews[ls.name]
        h_um = lres.rgb.shape[0] * sr.region_um_per_px
        w_um = lres.rgb.shape[1] * sr.region_um_per_px
        c = lres.cells
        assert len(c) == len(sr.cells)
        assert c["x_um"].between(0, w_um).all() and c["y_um"].between(0, h_um).all()
        assert np.allclose(c["slide_x_um"], sr.cells["x_um"])
        assert lres.signed is not None

    at = AppTest.from_file(str(APP_DIR / "streamlit_app.py"), default_timeout=90)
    at.session_state["img_samples"] = lsamples
    at.session_state["img_views"] = lviews
    at.session_state["img_is_demo"] = False
    at.run()
    assert not at.exception, [str(e.value) for e in at.exception]
