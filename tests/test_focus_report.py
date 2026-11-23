"""Focus (tissue localisation and zoom), local density, distance profile and the readable report."""

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from synthetic import build_scene
from weaver_histo import Params, analyze, focus, metrics, report, segment, viz
from weaver_histo.cli import main


def macro_slide(img: np.ndarray, n_sections: int = 2):
    """A slide photo: black frame, label panel with a pink smudge, glass with tissue sections."""
    h, w = img.shape[:2]
    gap = 120
    W = 340 + n_sections * w + (n_sections - 1) * gap + 60
    canvas = np.full((h + 100, W, 3), 10, np.uint8)
    canvas[20 : h + 80, 20:300] = (200, 198, 205)  # label paper
    canvas[60:160, 50:220] = (234, 195, 213)  # eosin-coloured smudge on the label
    canvas[20 : h + 80, 330 : W - 20] = 240  # glass
    xs = []
    for k in range(n_sections):
        x = 360 + k * (w + gap)
        canvas[50 : 50 + h, x : x + w] = img
        xs.append(x)
    return canvas, xs


@pytest.fixture(scope="module")
def scene():
    return build_scene("he")


def test_focus_ignores_label_and_finds_each_section(scene):
    img, _ = scene
    canvas, xs = macro_slide(img)
    plan = focus.plan_focus(canvas, "he", "sections")
    assert len(plan.regions) == 2
    for reg, x in zip(plan.regions, xs, strict=True):
        x0, _, x1, _ = reg.bbox
        assert x0 >= 300, "a region starts on the label"
        w = img.shape[1]
        assert x - 40 <= x0 < x + w / 2 < x1 <= x + w + 40  # its own section, centred, not the neighbour
    assert plan.has_frame and plan.is_overview
    assert any("without glass" in n for n in plan.notes)


def test_focus_tissue_mode_gives_one_region(scene):
    canvas, _ = macro_slide(scene[0])
    assert len(focus.plan_focus(canvas, "he", "tissue").regions) == 1
    assert focus.plan_focus(canvas, "he", "none").regions[0].bbox == (0, 0, canvas.shape[1], canvas.shape[0])


def test_crop_isolates_its_section(scene):
    img, _ = scene
    canvas, _ = macro_slide(img)
    plan = focus.plan_focus(canvas, "he", "sections", pad_frac=0.25)
    crop, down = focus.crop_region(canvas, plan, plan.regions[0], max_side=10_000)
    assert down == 1.0
    x0, y0, x1, y1 = plan.regions[0].bbox
    assert crop.shape[:2] == (y1 - y0, x1 - x0)
    # the wide margin reaches into the frame/neighbour, which must be painted white, not left in
    assert (crop.max(axis=2) < 40).mean() < 0.001


def test_focused_analysis_matches_truth(scene):
    img, truth = scene
    canvas, _ = macro_slide(img, 1)
    plan = focus.plan_focus(canvas, "he", "sections")
    crop, down = focus.crop_region(canvas, plan, plan.regions[0], max_side=10_000)
    r = analyze(crop, Params(stain="he", um_per_px=1.0 * down))
    planted = truth["n_intact"] + truth["n_pyknotic"] + truth["n_pale"]
    assert abs(r.summary["n_whole_nuclei"] - planted) <= 5
    assert abs(r.summary["n_whole_inside_matrix"] - truth["n_inside"]) <= 3


def test_plain_micrograph_is_not_cropped_away(scene):
    img, _ = scene
    plan = focus.plan_focus(img, "he", "sections")
    assert len(plan.regions) == 1 and not plan.has_frame and not plan.is_overview


def test_tissue_mask_ignores_black_frame():
    rgb = np.full((200, 200, 3), 240, np.uint8)
    rgb[:, :30] = 8  # frame
    rgb[80:140, 80:140] = (200, 120, 180)  # tissue
    m, _ = segment.tissue_mask(rgb)
    assert not m[:, :30].any() and m[100, 100]


def test_local_density_is_per_tissue_area():
    tissue = np.zeros((400, 400), bool)
    tissue[50:350, 50:350] = True
    yy, xx = np.mgrid[55:350:10, 55:350:10]  # one nucleus per 10x10 px = 100 px^2
    d = metrics.local_density(yy.ravel(), xx.ravel(), tissue, s=1.0, sigma_um=15)
    expected = 1 / 100 * 1e6  # per Mpx^2
    assert abs(np.nanmedian(d) / expected - 1) < 0.05
    assert abs(d[60, 200] / expected - 1) < 0.15  # near the edge: glass does not dilute it
    assert np.isnan(d[10, 10])


def test_density_overlay_leaves_sparse_tissue_grey():
    rgb = np.full((100, 100, 3), 200, np.uint8)
    tissue = np.ones((100, 100), bool)
    dens = np.tile(np.linspace(0, 100, 100), (100, 1))
    out, (lo, _) = viz.density_overlay(rgb, dens, tissue, show_from_pct=50, hotspot_outline=False)
    grey = viz._grey_base(rgb, tissue).astype(np.uint8)
    assert np.array_equal(out[:, :40], grey[:, :40])  # below the median: untouched
    assert not np.array_equal(out[:, 90:], grey[:, 90:])
    assert lo == pytest.approx(50, abs=1)


@pytest.fixture(scope="module")
def he_result(scene):
    return analyze(scene[0], Params(stain="he", um_per_px=1.0))


def test_distance_profile_counts_whole_nuclei(he_result):
    r = he_result
    prof = r.profile
    assert prof is not None and len(prof)
    assert set(prof["zone"]) <= {"inside hydrogel", "outside hydrogel"}
    c = r.cells
    d = c["dist_to_matrix_edge_um"]
    in_range = (c["state"] != "fragment") & (d >= prof["from"].min()) & (d < prof["to"].max())
    assert prof["n_nuclei"].sum() == int(in_range.sum())
    assert (prof["density_per_mm2"] >= 0).all()
    assert "local_density_median_per_mm2" in r.summary and "hotspot_area_pct_of_tissue" in r.summary


def test_report_labels_are_unique_and_readable(he_result):
    S = he_result.summary
    labels = [report.label_with_unit(k) for k in S]
    assert len(labels) == len(set(labels)), [x for x in labels if labels.count(x) > 1]
    for k in S:
        d = report.describe(k)
        assert d["group"] in report.GROUPS
        assert "_" not in d["label"], k
    assert report.describe("capsule_thickness_median_um")["unit"] == "µm"
    assert report.describe("um_per_px")["unit"] == "µm/px"
    assert report.describe("inside_pyknosis_index_pct")["label"].endswith("inside hydrogel")
    assert report.fmt_value(12345.678, 1) == "12,345.7" and report.fmt_value(float("nan")) == ""


def test_report_tables_and_excel(he_result, tmp_path):
    r = he_result
    smp = report.Sample("scene", r.summary, r.cells, r.notes, r.profile)
    long = report.tidy([smp])
    assert {"sample", "group", "metric", "value", "unit", "definition"} <= set(long.columns)
    assert len(long) == len(r.summary)
    assert len(report.wide([smp])) == 1
    sbr = report.state_by_region([smp])
    whole_all = sbr[(sbr["where"] == "all tissue") & (sbr["state"] != "fragment")]
    assert whole_all["share"].sum() == pytest.approx(100)
    path = tmp_path / "r.xlsx"
    report.write_excel([smp], path)
    book = pd.read_excel(path, sheet_name=None)
    assert {"Read me", "Key results", "Quality checks", "All metrics (long)", "Nuclei", "Distance profile"} <= set(book)
    assert len(book["Nuclei"]) == len(r.cells)


def test_quality_checks_flag_overview_and_low_resolution(he_result):
    r = he_result
    ok = report.qc_checks(report.Sample("a", r.summary, r.cells))
    assert not any(lv == "bad" for lv, _ in ok)
    coarse = dict(r.summary, um_per_px=25.0)
    assert any(lv == "bad" and "Resolution" in m for lv, m in report.qc_checks(report.Sample("b", coarse, r.cells)))
    note = "This looks like a slide overview (macro) image"
    assert report.qc_checks(report.Sample("c", r.summary, r.cells, [note]))[0][0] == "bad"


def test_cli_focus_writes_report(scene, tmp_path):
    canvas, _ = macro_slide(scene[0])
    Image.fromarray(canvas).save(tmp_path / "slide.png")
    out = tmp_path / "out"
    assert main(["analyze", str(tmp_path / "slide.png"), "--stain", "he", "--um-per-px", "1", "--out", str(out)]) == 0
    assert (out / "report.xlsx").exists() and (out / "metrics_long.csv").exists()
    assert (out / "slide_S1_overlay.png").exists() and (out / "slide_S2_density.png").exists()
    assert len(pd.read_csv(out / "summary.csv")) == 2
