"""Tests for display_schema, spatial FBR metrics, Plotly charts, overlays, demo mode, and exports."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from weaver_histo import charts, demo, exports, metrics, ml, report, viz
from weaver_histo import display_schema as ds
from weaver_histo.report import Sample

RAW_SNAKE_LEAKS = (
    "host_tissue",
    "area_um2",
    "od_mean",
    "mean_signal",
    "inside_matrix",
    "pyknosis_index_pct",
    "dist_to_matrix_edge",
)


@pytest.fixture(scope="module")
def demo_tri():
    name, res = demo.run_demo_image("trichrome")
    smp = Sample(name, res.summary, res.cells, res.notes, res.profile, calibrated=True, image_name=f"{name}.tif")
    return name, res, smp


@pytest.fixture(scope="module")
def demo_he():
    name, res = demo.run_demo_image("he")
    smp = Sample(name, res.summary, res.cells, res.notes, res.profile, calibrated=True, image_name=f"{name}.tif")
    return name, res, smp


# ------------------------------------------------------------------------------
# Phase 1: Display Schema, Palettes & Strict Formatting
# ------------------------------------------------------------------------------


def test_canonical_labels_and_definitions():
    assert ds.region_label("background") == "Slide Background"
    assert ds.region_label("host_tissue") == "Native Host Tissue"
    assert ds.region_label("matrix") == "Hydrogel Matrix"
    assert ds.region_label("capsule") == "Fibrotic Capsule"

    assert ds.state_label("intact") == "Intact Nuclei"
    assert ds.state_label("pyknotic") == "Pyknotic Nuclei"
    assert ds.state_label("pale") == "Karyolytic (Pale) Nuclei"
    assert ds.state_label("fragment") == "Nuclear Fragments"

    for key in ds.TISSUE_REGION_ORDER:
        assert ds.region_definition(key), f"Missing biological definition for {key}"
    for key in ds.NUCLEAR_STATE_ORDER:
        assert ds.state_definition(key), f"Missing biological definition for {key}"
        assert ds.state_marker(key) in ("circle", "diamond", "triangle-up", "x")


def test_palettes_colorblind_and_qupath():
    for pal in ("colorblind", "qupath"):
        state_hexes = [ds.state_hex(k, pal) for k in ds.NUCLEAR_STATE_ORDER]
        reg_hexes = [ds.region_hex(k, pal) for k in ds.TISSUE_REGION_ORDER]
        assert len(set(state_hexes)) == 4
        assert len(set(reg_hexes)) == 4
        for k in ds.NUCLEAR_STATE_ORDER:
            rgb = ds.state_rgb(k, pal)
            assert len(rgb) == 3 and all(0 <= c <= 255 for c in rgb)
    # Default colorblind palette avoids pure red-green collision on nuclear states
    assert ds.state_hex("intact", "colorblind") != "#00C800"
    assert ds.state_hex("pyknotic", "colorblind") != "#FF0000"


def test_strict_unit_and_missing_formatting():
    assert ds.format_distance(42.54) == "42.5 µm"
    assert ds.format_distance(float("nan")) == "—"
    assert ds.format_distance(None) == "—"

    assert ds.format_area_mm2(1_240_000.0) == "1.24 mm²"
    assert ds.format_area_um2(34.26) == "34.3 µm²"
    assert ds.format_density(1840.4) == "1,840 nuclei/mm²"
    assert ds.format_pct(78.44, n=142) == "78.4% (n = 142)"
    assert ds.format_pct(float("nan")) == "—"

    assert ds.format_median_iqr(38.4, 26.0, 51.0) == "38.4 µm (IQR: 26.0–51.0 µm)"
    assert "N/A" in ds.format_median_iqr(0.0, 0.0, 0.0)
    assert "N/A" in ds.format_median_iqr(float("nan"))

    assert ds.format_value(float("nan")) == "—"
    assert ds.format_value(None) == "—"
    assert ds.format_value("he") == "H&E"
    assert ds.format_value("trichrome") == "Masson's Trichrome"
    assert ds.format_value("rules") == "Rule-Based"


def test_cell_table_formatting_has_no_raw_snake_case(demo_tri):
    _, res, _ = demo_tri
    disp, specs = ds.format_cell_table(res.cells, calibrated=True, stain="trichrome")
    assert len(disp) == len(res.cells)
    for col in disp.columns:
        assert "_" not in col, f"Raw snake_case column leaked: {col}"
        assert col in specs
    assert set(disp["Nuclear State"].unique()) <= {ds.state_label(k) for k in ds.NUCLEAR_STATE_ORDER}
    assert "Anatomical Zone" in disp.columns
    assert set(disp["Anatomical Zone"].unique()) <= {
        "Hydrogel Matrix",
        "Fibrotic Capsule",
        "Native Host Tissue",
        "Unsegmented Tissue",
    }


# ------------------------------------------------------------------------------
# Phase 2 & 3: Spatial Metrics, Overlays, Scale Bar & Interactive Plotly Charts
# ------------------------------------------------------------------------------


def test_spatial_metrics_and_capsule_iqr(demo_tri):
    _, res, _ = demo_tri
    S = res.summary
    assert res.capsule is not None and res.capsule.any()
    assert res.capsule_thickness is not None and len(res.capsule_thickness) > 20
    assert S["capsule_thickness_q25_um"] <= S["capsule_thickness_median_um"] <= S["capsule_thickness_q75_um"]
    assert S["capsule_thickness_median_um"] > 5.0
    assert "matrix_nuclei_per_mm2" in S and "host_nuclei_per_mm2" in S
    assert "intact_nuclei_pct" in S

    comp = metrics.tissue_composition(res.tissue, res.matrix, res.capsule, res.params.um_per_px, "um")
    assert comp["pct_of_tissue"].sum() == pytest.approx(100.0, abs=0.2)
    assert set(comp["key"]) == {"host_tissue", "matrix", "capsule"}

    assert res.profile is not None and len(res.profile) > 0
    assert {"intact_pct", "pyknosis_index_pct", "pale_pct", "n_intact", "n_pale", "n_fragment"} <= set(
        res.profile.columns
    )
    # Report schema uniqueness check passes with all new summary keys
    labels = [report.label_with_unit(k) for k in S]
    assert len(labels) == len(set(labels))
    for k in S:
        assert "_" not in report.describe(k)["label"], k


def test_overlay_layers_palettes_and_scale_bar(demo_tri):
    _, res, _ = demo_tri
    raw = res.rgb
    with_bar = viz.draw_scale_bar(raw, res.params.um_per_px)
    assert with_bar.shape == raw.shape
    assert not np.array_equal(with_bar, raw), "Scale bar should modify corner pixels"

    for mode in ("raw", "regions", "nuclei", "combined"):
        for pal in ("colorblind", "qupath"):
            img = viz.make_overlay(res, line_width=2, palette=pal, layer_mode=mode, opacity=0.5, add_scale_bar=True)
            assert img.shape == raw.shape and img.dtype == np.uint8


def _fig_visible_text(fig) -> str:
    """Collect all user-visible text strings in a Plotly figure."""
    d = fig.to_dict()
    chunks = []
    layout = d.get("layout", {})
    if "title" in layout and isinstance(layout["title"], dict):
        chunks.append(str(layout["title"].get("text", "")))
    for k, v in layout.items():
        if k.startswith(("xaxis", "yaxis")) and isinstance(v, dict):
            t = v.get("title", {})
            if isinstance(t, dict):
                chunks.append(str(t.get("text", "")))
    for ann in layout.get("annotations", []):
        chunks.append(str(ann.get("text", "")))
    for tr in d.get("data", []):
        if tr.get("name"):
            chunks.append(str(tr["name"]))
        if tr.get("hovertemplate"):
            chunks.append(str(tr["hovertemplate"]))
        for axis_k in ("x", "y"):
            vals = tr.get(axis_k)
            if isinstance(vals, (list, tuple)):
                chunks.extend(str(v) for v in vals if isinstance(v, str))
    return " ".join(chunks)


def test_all_plotly_charts_clean_and_labeled(demo_tri, demo_he):
    _, res_tri, _ = demo_tri
    _, res_he, _ = demo_he

    comp = metrics.tissue_composition(res_tri.tissue, res_tri.matrix, res_tri.capsule, res_tri.params.um_per_px, "um")
    figs = [
        charts.tissue_composition_chart(comp, stain="trichrome", calibrated=True, palette="colorblind"),
        charts.nuclear_state_by_zone_chart(res_tri.cells, stain="trichrome", mode="stacked_pct", palette="colorblind"),
        charts.nuclear_state_by_zone_chart(res_tri.cells, stain="trichrome", mode="grouped", palette="qupath"),
        charts.spatial_fbr_profile_chart(res_tri.profile, stain="trichrome", calibrated=True, palette="colorblind"),
        charts.capsule_thickness_chart(
            res_tri.capsule_thickness,
            stain="trichrome",
            calibrated=True,
            palette="colorblind",
            coverage_pct=res_tri.summary.get("capsule_coverage_pct"),
        ),
        charts.capsule_thickness_chart(None, stain="he", calibrated=True, palette="colorblind"),
        charts.nuclear_morphology_scatter(
            res_he.cells, stain="he", calibrated=True, y_metric="mean_signal", palette="colorblind"
        ),
    ]

    for fig in figs:
        txt = _fig_visible_text(fig)
        assert len(txt) > 20
        for leak in RAW_SNAKE_LEAKS:
            assert leak not in txt, f"Raw snake_case '{leak}' leaked into chart text: {txt[:200]}"


def test_state_classifier_evaluation_metrics_and_confusion_chart(demo_he):
    _, res_he, _ = demo_he
    cells = res_he.cells
    sc = ml.StateClassifier().fit(cells, cells["state"].to_numpy())
    ev = sc.evaluation_metrics()
    assert ev is not None
    assert ev["confusion_matrix"] is not None
    assert len(ev["per_class"]) >= 2
    assert 0.0 <= ev["overall_accuracy"] <= 1.0

    cm_fig = charts.confusion_matrix_chart(ev, model_title="Nuclear State Classifier", palette="colorblind")
    txt = _fig_visible_text(cm_fig)
    assert "Intact Nuclei" in txt
    for leak in RAW_SNAKE_LEAKS:
        assert leak not in txt


# ------------------------------------------------------------------------------
# Phase 4: Exports (CSV, QuPath TSV, QuPath GeoJSON, Self-Contained HTML)
# ------------------------------------------------------------------------------


def test_exports_bundle(demo_tri):
    _, res, smp = demo_tri

    # 1. Summary CSV
    csv_bytes = exports.summary_metrics_csv([smp])
    df_sum = pd.read_csv(pd.io.common.BytesIO(csv_bytes))
    assert len(df_sum) == 1
    for col in df_sum.columns:
        assert "_" not in col, f"Snake case header in summary_metrics.csv: {col}"

    # 2. QuPath TSV
    tsv_bytes = exports.detections_tsv([smp])
    df_tsv = pd.read_csv(pd.io.common.BytesIO(tsv_bytes), sep="\t")
    assert len(df_tsv) == len(res.cells)
    assert "Nuclear State" in df_tsv.columns

    # 3. QuPath GeoJSON
    geo_bytes = exports.annotations_geojson(res, palette="colorblind")
    geo = json.loads(geo_bytes.decode("utf-8"))
    assert geo["type"] == "FeatureCollection"
    obj_types = {f["properties"]["objectType"] for f in geo["features"]}
    assert "annotation" in obj_types and "detection" in obj_types
    class_names = {f["properties"]["classification"]["name"] for f in geo["features"]}
    assert "Hydrogel Matrix" in class_names

    # 4. Self-Contained HTML Report
    overlay_png = viz.make_overlay(res, palette="colorblind", add_scale_bar=True)
    import io

    from PIL import Image

    buf = io.BytesIO()
    Image.fromarray(overlay_png).save(buf, format="PNG")
    comp = metrics.tissue_composition(res.tissue, res.matrix, res.capsule, res.params.um_per_px, "um")
    fig_comp = charts.tissue_composition_chart(comp, stain="trichrome", calibrated=True)
    html_bytes = exports.build_html_report(
        sample=smp,
        kpi_items=[{"label": "Total Tissue Area", "value": "0.18 mm²", "sub": "Hydrogel Matrix: 25.0%"}],
        key_findings=["<b>Fibrotic Encapsulation:</b> Median capsule thickness 18.0 µm."],
        overlay_png=buf.getvalue(),
        figures=[("Tissue Composition Breakdown", fig_comp)],
        palette="colorblind",
        context_meta={"Stain": "Masson's Trichrome", "Calibration": "0.500 µm/px"},
    )
    html_text = html_bytes.decode("utf-8")
    assert "<!DOCTYPE html>" in html_text
    assert "data:image/png;base64," in html_text
    assert "Weaver Lab Histology Report" in html_text
    assert "Fibrotic Encapsulation" in html_text
