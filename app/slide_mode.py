"""Whole-slide analysis mode (.vsi or pyramidal scans) with interactive ML teaching & Persistence."""

from __future__ import annotations

import base64
import io
import logging
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import ui_common as ui
from PIL import Image

from weaver_histo import charts, demo, exports, metrics, ml, viz
from weaver_histo import display_schema as ds
from weaver_histo.pipeline import Params
from weaver_histo.readers import open_slide
from weaver_histo.report import Sample
from weaver_histo.sections import draw_sections, find_sections
from weaver_histo.slide import SlideParams, analyze_slide
from weaver_histo.storage import default_store

logger = logging.getLogger(__name__)

MODELS = Path(__file__).resolve().parents[1] / "models"
SPEED = {
    "Quick Preview (up to 8 tiles / section)": 8,
    "Standard (up to 24 tiles / section)": 24,
    "Complete (every tile)": None,
}


def _png(arr) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG")
    return buf.getvalue()


def _data_uri(arr) -> str:
    return "data:image/png;base64," + base64.b64encode(_png(arr)).decode()


def _close_reader() -> None:
    r = st.session_state.pop("slide_reader", None)
    if r is not None:
        r.close()


@st.cache_resource(show_spinner=False, max_entries=2)
def _cached_demo_slide(stain: str):
    return demo.run_demo_whole_slide(stain=stain)


def _load_demo_slide(stain: str) -> None:
    with st.spinner(f"Building & analyzing multi-section {ds.stain_label(stain)} demo whole slide..."):
        reader, sp, res = _cached_demo_slide(stain)
    store = default_store()
    st.session_state["slide_reader"] = reader
    st.session_state["slide_sp"] = sp
    st.session_state["slide_res"] = res
    st.session_state["slide_path"] = reader.scene_name
    st.session_state["slide_is_demo"] = True
    st.session_state["slide_demo_stain"] = stain
    st.session_state["region_points"] = store.load_region_corrections(reader.scene_name)
    st.session_state.pop("review_df", None)


def render() -> None:
    ss = st.session_state
    ss.setdefault("region_points", [])
    ss.setdefault("slide_res", None)
    palette = ui.active_palette()
    store = default_store()

    if ss.pop("trigger_demo", None) is not None:
        _load_demo_slide(ss.get("demo_preset_select", "trichrome"))

    MODELS.mkdir(exist_ok=True)
    reg_model_map = dict(store.list_models("region", extra_dirs=[MODELS]))
    state_model_map = dict(store.list_models("state", extra_dirs=[MODELS]))

    with st.sidebar:
        st.subheader("Slide Settings")
        stain = "he" if st.radio("Stain Type", ["H&E", "Masson's Trichrome"], key="sl_stain") == "H&E" else "trichrome"
        sensitivity = st.slider(
            "Detection Sensitivity",
            min_value=0.4,
            max_value=1.4,
            value=1.0,
            step=0.05,
            key="sl_nuc_sensitivity",
            help="Balanced default (1.0). Increase to catch fainter nuclei; decrease if background is noisy.",
        )
        nuc_scale = round(max(0.4, 1.8 - sensitivity), 3)

        speed_label = st.selectbox(
            "Tile Sampling Mode",
            list(SPEED),
            index=1,
            key="sl_speed",
            help=(
                "Cell-resolution analysis runs tile by tile; sampling accelerates previews "
                "while preserving unbiased densities."
            ),
        )
        region_file = st.selectbox(
            "Tissue Region Classifier", ["Rule-Based (Default)", *reg_model_map.keys()], key="sl_reg_model"
        )
        state_file = st.selectbox(
            "Nuclear State Classifier", ["Rule-Based (Default)", *state_model_map.keys()], key="sl_st_model"
        )

        with st.expander("Advanced Settings"):
            um_override = st.number_input(
                "Pixel Size Override (µm/px; 0 = use file metadata)",
                min_value=0.0,
                value=0.0,
                step=0.01,
                format="%.4f",
                key="sl_um_ovr",
            )
            an_um = st.select_slider(
                "Nuclei Resolution (µm/px)", options=[0.25, 0.35, 0.5, 0.75, 1.0], value=0.5, key="sl_an_um"
            )
            tile_um = st.select_slider(
                "Tile Edge Length (µm)", options=[500, 750, 1000, 1500, 2000], value=1000, key="sl_tile_um"
            )
            merge = st.slider("Section Merge Gap (fraction of slide width)", 0.005, 0.08, 0.025, 0.005, key="sl_merge")
            pyk_dark = st.slider("Pyknotic Min Relative Darkness", 1.0, 2.0, 1.15, 0.05, key="sl_pyk_d")
            pyk_area = st.slider("Pyknotic Max Relative Area", 0.2, 0.9, 0.60, 0.05, key="sl_pyk_a")
            frag_area = st.slider("Fragment Max Relative Area", 0.05, 0.4, 0.25, 0.01, key="sl_frag_a")
            pale_dark = st.slider("Karyolytic (Pale) Max Darkness", 0.2, 0.9, 0.60, 0.05, key="sl_pale_d")
            capsule_um = st.number_input(
                "Fibrotic Capsule Search Distance (µm)", min_value=10.0, value=150.0, step=10.0, key="sl_cap_um"
            )
            refine = st.checkbox(
                "Snap Hydrogel Edge to Stain Boundary",
                True,
                key="sl_refine",
                help="Refines pixel-classifier or rule-based boundaries to the local half-maximum stain gradient.",
            )

    tab_run, tab_region, tab_state, tab_help = st.tabs(
        ["Slide Analysis", "Teach: Tissue Regions", "Teach: Nuclear States", "Methods & Guide"]
    )

    with tab_run:
        if ss.get("slide_res") is None and ss.get("slide_reader") is None:
            st.markdown(
                """
                <div class="wh-hero-card">
                    <h3>Whole-Slide Biomaterial Analysis</h3>
                    <p>
                        Open a local whole-slide scan (<code>.vsi</code>, <code>.svs</code>,
                        pyramidal <code>.tif</code>) or load the <b>2-Section Demo Whole Slide</b>
                        to test multi-section analytics, click-to-zoom cell inspection, and
                        interactive machine-learning model training.
                    </p>
                </div>
                """,
                unsafe_allow_html=True,
            )
            d1, d2, _ = st.columns([1.8, 1.25, 1.5])
            if d1.button(
                "Load Demo Whole Slide (Masson's Trichrome)",
                type="primary",
                icon=":material/science:",
                key="ws_hero_tri",
                width="stretch",
            ):
                _load_demo_slide("trichrome")
                st.rerun()
            if d2.button(
                "Load Demo Whole Slide (H&E)",
                icon=":material/biotech:",
                key="ws_hero_he",
                width="stretch",
            ):
                _load_demo_slide("he")
                st.rerun()

        with st.expander(
            "Open Local Whole-Slide File (.vsi, .svs, pyramidal .tif)",
            expanded=ss.get("slide_res") is None,
            icon=":material/folder_open:",
        ):
            st.caption(
                "Provide the local path to your whole-slide file. For Olympus `.vsi` scans, ensure the companion "
                "`_<name>_` folder containing `.ets` image frames sits alongside the `.vsi` file."
            )
            path = st.text_input(
                "Slide File Path",
                value=ss.get("slide_path", ""),
                placeholder="/path/to/your/slide.vsi or pyramidal_scan.tif",
                key="sl_path_input",
            )
            if st.button("Open Slide", type="primary", disabled=not path.strip(), key="sl_open_btn"):
                _close_reader()
                ss["slide_res"] = None
                ss["slide_is_demo"] = False
                try:
                    p = path.strip().strip('"')
                    ss["slide_reader"] = open_slide(p, um_per_px=um_override or None)
                    ss["slide_path"] = p
                    ss["region_points"] = store.load_region_corrections(Path(p).name)
                except FileNotFoundError:
                    st.error(f"Slide file not found: `{path.strip()}`. Double-check the path and try again.")
                except (OSError, ValueError, RuntimeError, ImportError) as e:
                    st.error(
                        f"Could not open slide file ({type(e).__name__}: {e}). "
                        "If this is an Olympus `.vsi` file with missing or incomplete companion `.ets` data, "
                        "export the main scan from QuPath or Fiji as a pyramidal TIFF and open that instead."
                    )

        reader = ss.get("slide_reader")
        if reader is not None and not ss.get("slide_is_demo"):
            infos = reader.scenes()
            if len(infos) > 1 and hasattr(reader, "select_scene"):
                labels = [str(i) for i in infos]
                cur = reader.scene_index
                pick = st.selectbox(
                    "Scan Scene (largest resolution selected by default)",
                    range(len(infos)),
                    index=cur,
                    format_func=lambda i: labels[i],
                    key="sl_scene_pick",
                )
                if pick != cur:
                    reader.select_scene(pick, um_override or None)
                    ss["slide_res"] = None
            if um_override > 0:
                reader.um_per_px = um_override
            if not reader.um_per_px:
                st.warning(
                    "This file has no stored pixel calibration. Enter µm/px under Advanced Settings in the sidebar."
                )
            else:
                st.success(
                    f"Opened **{getattr(reader, 'scene_name', '') or reader.path.name}** — "
                    f"{reader.width_px:,} × {reader.height_px:,} px at {reader.um_per_px:.3f} µm/px "
                    f"({reader.width_um / 1000:.1f} × {reader.height_um / 1000:.1f} mm)"
                )
                with st.spinner("Reading slide overview..."):
                    ov, ov_um = reader.overview(1600)
                    secs = find_sections(ov, ov_um, merge_frac=merge, stain=stain)
                st.image(
                    viz.draw_scale_bar(draw_sections(ov, secs, 2), ov_um),
                    caption=f"{len(secs)} tissue section(s) detected on slide overview",
                    width="stretch",
                )
                if not secs:
                    st.warning("No tissue sections found. Verify the Stain Type selection in the sidebar.")
                else:
                    _section_previews(reader, secs, ov_um)

                if st.button("Run Whole-Slide Analysis", type="primary", disabled=not secs, key="sl_run_btn"):
                    p = Params(
                        stain=stain,
                        nuclei_thresh_scale=nuc_scale,
                        pyknotic_rel_dark=pyk_dark,
                        pyknotic_rel_area=pyk_area,
                        fragment_rel_area=frag_area,
                        pale_rel_dark=pale_dark,
                        capsule_search_um=capsule_um,
                    )
                    sp = SlideParams(
                        stain=stain,
                        analysis_um_per_px=an_um,
                        tile_um=float(tile_um),
                        max_tiles_per_section=SPEED[speed_label],
                        section_merge_frac=merge,
                        refine_matrix_edge=refine,
                        params=p,
                    )
                    rm = (
                        ml.PixelClassifier.load(reg_model_map[region_file])
                        if region_file != "Rule-Based (Default)"
                        else None
                    )
                    sm = (
                        ml.StateClassifier.load(state_model_map[state_file])
                        if state_file != "Rule-Based (Default)"
                        else None
                    )
                    bar = st.progress(0.0, text="Starting whole-slide analysis...")
                    try:
                        res_out = analyze_slide(
                            reader, sp, region_model=rm, state_model=sm, progress=lambda f, m: bar.progress(f, text=m)
                        )
                        ss["slide_res"] = res_out
                        ss["slide_sp"] = sp
                        ss.pop("review_df", None)
                        bar.progress(1.0, text="Analysis complete")
                    except Exception as e:
                        logger.exception("Slide analysis failed for %s", reader.path)
                        bar.empty()
                        st.error(f"Slide analysis failed: {type(e).__name__}: {e}")
                    else:
                        if ss.get("auto_save_runs"):  # outside the try: a save failure is not an analysis failure
                            ui.auto_save_run(
                                _samples(res_out),
                                {f"Section {sr.id}": sr for sr in res_out.sections},
                                getattr(reader, "scene_name", "") or reader.path.name,
                                mode="slide",
                                palette=palette,
                            )

        res = ss.get("slide_res")
        if res is not None:
            _show_results(res, reader, palette)

    with tab_region:
        _teach_regions(stain, region_file, reg_model_map, palette)

    with tab_state:
        _teach_states(state_file, state_model_map, palette)

    with tab_help:
        st.markdown(HELP)


def _section_previews(reader, secs, ov_um) -> None:
    key = (str(reader.path), getattr(reader, "scene_index", 0), tuple(s.bbox for s in secs))
    cache = st.session_state.setdefault("sec_previews", {})
    if key not in cache:
        thumbs = []
        for s in secs:
            x0, y0, x1, y1 = (v * ov_um for v in s.bbox)
            long_um = max(x1 - x0, y1 - y0)
            target = max(reader.um_per_px, long_um / 600)
            thumbs.append((reader.read_um(x0, y0, x1 - x0, y1 - y0, target), target))
        cache.clear()
        cache[key] = thumbs
    thumbs = cache[key]
    st.caption("Detected Tissue Sections (zoomed preview with calibrated scale bars):")
    cols = st.columns(min(4, len(secs)))
    for i, (s, (th, t_um)) in enumerate(zip(secs, thumbs, strict=True)):
        w_mm = (s.bbox[2] - s.bbox[0]) * ov_um / 1000
        h_mm = (s.bbox[3] - s.bbox[1]) * ov_um / 1000
        cols[i % len(cols)].image(
            viz.draw_scale_bar(th, t_um),
            caption=f"Section {s.id}: {w_mm:.2f} × {h_mm:.2f} mm",
            width="stretch",
        )


def _samples(res) -> list[Sample]:
    return [
        Sample(f"Section {sr.id}", sr.summary, sr.cells, sr.notes, sr.profile, calibrated=True, region_id=sr.id)
        for sr in res.sections
    ]


def _show_results(res, reader, palette: str) -> None:
    ui.show_save_notice()
    if st.session_state.get("slide_is_demo"):
        d_stain = st.session_state.get("slide_demo_stain", "trichrome")
        st.info(
            f"**Whole-Slide Demo Mode Active:** 2-section {ds.stain_label(d_stain)} synthetic hydrogel implant slide.",
            icon=":material/science:",
        )

    samples = _samples(res)
    first_s = samples[0]
    slide_label = getattr(reader, "scene_name", "") or (reader.path.name if reader else "Whole Slide")
    ctx_meta = ui.context_banner(
        slide_name=slide_label,
        stain=res.params.stain,
        width_px=reader.width_px if reader else res.overview_rgb.shape[1],
        height_px=reader.height_px if reader else res.overview_rgb.shape[0],
        um_per_px=reader.um_per_px if reader else res.overview_um_per_px,
        analysis_mode=str(first_s.summary.get("state_source", "rules")),
        n_sections=len(samples),
    )

    sec_views = {f"Section {sr.id}": sr for sr in res.sections}
    ui.render_save_run_bar(samples, sec_views, mode="slide", palette=palette, scope=f"slide_root_{slide_label}")
    ui.overview(samples, scope=f"slide_overview_{slide_label}")

    tabs = st.tabs([s.name for s in samples])
    for sec_idx, (tab, sr, smp) in enumerate(zip(tabs, res.sections, samples, strict=True)):
        with tab:
            _section_tab(sr, smp, sec_idx, res, samples, palette, ctx_meta)


def _section_tab(
    sr,
    smp: Sample,
    sec_idx: int,
    slide_res,
    all_samples: list[Sample],
    palette: str,
    ctx_meta: dict[str, str],
) -> None:
    scope = f"slide_{sec_idx}_sec_{sr.id}"
    stain = slide_res.params.stain
    s = sr.region_um_per_px
    has_cap = sr.capsule is not None and sr.capsule.any()

    ui.render_resolution_guardrail(smp, sr.roi_rgb.shape)
    kpi_items = ui.render_fbr_kpis(smp)
    findings = ui.render_key_findings(smp)
    ui.quality(smp)

    comp_df = metrics.tissue_composition(sr.tissue, sr.matrix, sr.capsule, s, "um")
    fig_comp = charts.tissue_composition_chart(comp_df, stain=stain, calibrated=True, palette=palette)
    fig_profile = charts.spatial_fbr_profile_chart(
        smp.profile,
        stain=stain,
        calibrated=True,
        palette=palette,
        capsule_width_um=smp.summary.get("capsule_thickness_p90_um"),
    )
    fig_capsule = charts.capsule_thickness_chart(
        sr.capsule_thickness,
        stain=stain,
        calibrated=True,
        palette=palette,
        coverage_pct=smp.summary.get("capsule_coverage_pct"),
    )
    fig_states_default = charts.nuclear_state_by_zone_chart(sr.cells, stain=stain, mode="stacked_pct", palette=palette)

    images = {"slide_overview.png": ui.png_bytes(viz.slide_overview(slide_res, add_scale_bar=True))}
    for sec in slide_res.sections:
        images[f"section_{sec.id}_overlay.png"] = ui.png_bytes(
            viz.section_overlay(sec, palette=palette, layer_mode="combined", add_scale_bar=True)
        )
        if sec.density is not None:
            images[f"section_{sec.id}_density.png"] = ui.png_bytes(
                viz.draw_scale_bar(viz.density_overlay(sec.roi_rgb, sec.density, sec.tissue)[0], sec.region_um_per_px)
            )
    overlay_png = ui.png_bytes(viz.section_overlay(sr, palette=palette, layer_mode="combined", add_scale_bar=True))
    html_bytes = exports.build_html_report(
        sample=smp,
        kpi_items=kpi_items,
        key_findings=findings,
        overlay_png=overlay_png,
        figures=[
            ("Tissue Composition Breakdown", fig_comp),
            ("Nuclear State Distribution by Anatomical Zone", fig_states_default),
            ("Spatial Foreign-Body Response Profile", fig_profile),
            ("Fibrotic Capsule Thickness Distribution", fig_capsule),
        ],
        palette=palette,
        context_meta=ctx_meta,
    )
    ui.downloads(
        all_samples,
        images,
        key=scope,
        primary_obj=sr,
        html_report_bytes=html_bytes,
        palette=palette,
    )

    t_ov, t_fbr, t_nuc, t_dens, t_zoom, t_data = st.tabs(
        [
            "Histology & Tissue Composition",
            "Spatial FBR & Capsule",
            "Nuclear States & Morphology",
            "Local Density Map",
            "Zoom to Cells",
            "Data Tables & Metrics",
        ]
    )

    with t_ov:
        c1, c2, c3, c4 = st.columns([2.2, 1.3, 1.0, 1.1])
        layer_choice = c1.radio(
            "Overlay Layer",
            options=["combined", "regions", "nuclei", "raw"],
            format_func=lambda k: {
                "combined": "Combined",
                "regions": "Tissue Region Overlay",
                "nuclei": "Nuclear State Overlay",
                "raw": "Raw Slide",
            }[k],
            horizontal=True,
            key=ui.widget_key(scope, "layer_choice"),
        )
        opacity = c2.slider(
            "Overlay Opacity",
            0.10,
            1.00,
            0.55,
            0.05,
            key=ui.widget_key(scope, "overlay_opacity"),
            disabled=layer_choice == "raw",
        )
        show_tiles = c3.checkbox(
            "Tile Grid", True, key=ui.widget_key(scope, "show_tiles"), disabled=layer_choice != "combined"
        )
        side_by_side = c4.toggle("Side-by-Side", True, key=ui.widget_key(scope, "side_by_side"))

        raw_img = viz.draw_scale_bar(sr.roi_rgb, s)
        ov_img = viz.section_overlay(
            sr,
            dot_px=2,
            show_tiles=show_tiles,
            palette=palette,
            layer_mode=layer_choice,
            opacity=opacity,
            add_scale_bar=True,
        )
        if side_by_side and layer_choice != "raw":
            left, right = st.columns(2)
            left.image(raw_img, caption=f"Raw Section {sr.id} ({ds.stain_label(stain)})", width="stretch")
            right.image(ov_img, caption="Annotated Overlay (Calibrated Scale Bar)", width="stretch")
        else:
            st.image(ov_img, caption=f"Section {sr.id} (Calibrated Scale Bar)", width="stretch")

        ui.render_legend(
            palette=palette,
            show_regions=layer_choice in ("combined", "regions"),
            show_nuclei=layer_choice in ("combined", "nuclei"),
            has_capsule=has_cap or (sr.collagen is not None and sr.collagen.any()),
            show_tiles=show_tiles and layer_choice == "combined",
        )
        ui.render_qc_zoom_panel(sr, smp, palette=palette, scope=scope)
        st.divider()
        st.plotly_chart(fig_comp, width="stretch", key=ui.widget_key(scope, "chart_tissue_comp"))

    with t_fbr:
        st.plotly_chart(fig_profile, width="stretch", key=ui.widget_key(scope, "chart_spatial_fbr"))
        st.divider()
        col_cap, col_tbl = st.columns([1.05, 1.15])
        with col_cap:
            st.plotly_chart(fig_capsule, width="stretch", key=ui.widget_key(scope, "chart_capsule_thk"))
        with col_tbl:
            st.markdown("##### Spatial Distance Band Breakdown")
            if smp.profile is not None and len(smp.profile):
                ui.formatted_profile_table(smp.profile, calibrated=True, scope=scope)
            else:
                st.info("No hydrogel–host interface detected to tabulate distance bands.")

    with t_nuc:
        mode_choice = st.radio(
            "Bar Chart Display",
            options=["stacked_pct", "grouped"],
            format_func=lambda k: "100% Stacked Composition (%)" if k == "stacked_pct" else "Grouped Counts (n)",
            horizontal=True,
            key=ui.widget_key(scope, "state_bar_mode"),
        )
        fig_states = (
            fig_states_default
            if mode_choice == "stacked_pct"
            else charts.nuclear_state_by_zone_chart(sr.cells, stain=stain, mode="grouped", palette=palette)
        )
        st.plotly_chart(fig_states, width="stretch", key=ui.widget_key(scope, "chart_nuclear_states"))
        st.markdown("##### Nuclear State Counts & Proportions by Anatomical Zone")
        ui.state_summary_table(sr.cells, scope=scope)

        with st.expander("Nuclear Morphology Feature Space Explorer (Interactive Scatter)", expanded=True):
            y_opts = {
                "mean_signal": "Hematoxylin OD (Mean)" if stain == "he" else "Nuclear Optical Density (Mean)",
                "circularity": "Circularity (0–1)",
                "solidity": "Solidity (0–1)",
                "rel_dark": "Relative Darkness (× Median)",
            }
            y_pick = st.selectbox(
                "Y-Axis Feature",
                options=list(y_opts.keys()),
                format_func=lambda k: y_opts[k],
                key=ui.widget_key(scope, "scatter_y_metric"),
            )
            st.plotly_chart(
                charts.nuclear_morphology_scatter(
                    sr.cells, stain=stain, calibrated=True, y_metric=y_pick, palette=palette
                ),
                width="stretch",
                key=ui.widget_key(scope, "chart_morph_scatter"),
            )

    with t_dens:
        whole = sr.cells[sr.cells["state"] != "fragment"] if len(sr.cells) else sr.cells
        cy = ((whole["y_um"] - sr.roi_um[1]) / s).to_numpy() if len(whole) else np.array([])
        cx = ((whole["x_um"] - sr.roi_um[0]) / s).to_numpy() if len(whole) else np.array([])
        sampled = _sampled_mask(sr)
        st.caption("Local nuclear density is computed across analyzed cell-resolution tiles only.")
        ui.density_panel(
            sr.roi_rgb,
            lambda sig: metrics.local_density(cy, cx, sr.tissue & sampled, s, sig),
            sr.tissue & sampled,
            "nuclei/mm²",
            key=scope,
            default_sigma=50,
            length_unit="µm",
            um_per_px=s,
        )

    with t_zoom:
        _zoom_to_cells(sr, palette, scope)

    with t_data:
        st.markdown("##### Filterable Per-Nucleus Measurements")
        ui.filterable_cells_table(sr.cells, calibrated=True, stain=stain, key=scope)
        st.divider()
        st.markdown("##### Complete Grouped Summary Metrics")
        ui.grouped_metrics(smp, scope=scope)


def _sampled_mask(sr) -> np.ndarray:
    s = sr.region_um_per_px
    m = np.zeros(sr.tissue.shape, bool)
    for tx, ty, w, h in sr.tiles:
        y0, x0 = int((ty - sr.roi_um[1]) / s), int((tx - sr.roi_um[0]) / s)
        m[y0 : int(np.ceil((ty - sr.roi_um[1] + h) / s)), x0 : int(np.ceil((tx - sr.roi_um[0] + w) / s))] = True
    return m


def _zoom_to_cells(sr, palette: str, scope: str) -> None:
    import cv2

    ss = st.session_state
    reader, sp = ss.get("slide_reader"), ss.get("slide_sp")
    if reader is None or sp is None:
        st.info("Open a slide (or load Demo Whole Slide) to inspect regions at full cellular resolution.")
        return
    s = sr.region_um_per_px
    H, W = sr.roi_rgb.shape[:2]
    ck = ui.widget_key(scope, "cz")
    if ck not in ss:
        if sr.density is not None and np.isfinite(sr.density).any():
            yy, xx = np.unravel_index(np.nanargmax(sr.density), sr.density.shape)
            ss[ck] = (float(xx), float(yy))
        else:
            ss[ck] = (W / 2, H / 2)
    c1, c2 = st.columns([1, 2])
    field_um = c1.select_slider(
        "Field of View (µm)", options=[100, 150, 250, 400, 600, 1000], value=250, key=ui.widget_key(scope, "fov")
    )
    show_cells = c1.checkbox("Show Detected Nuclei", True, key=ui.widget_key(scope, "zc"))
    show_edge = c1.checkbox("Show Hydrogel Boundary", True, key=ui.widget_key(scope, "ze"))
    cx, cy = ss[ck]
    half_px = field_um / 2 / s
    base = viz.zoom_box(
        viz.section_overlay(sr, 1, True, True, False, False, palette=palette, add_scale_bar=False),
        cx,
        cy,
        half_px,
    )
    disp_w = min(560, W)
    f = W / disp_w
    shown = Image.fromarray(base).resize((disp_w, max(1, int(H / f))))
    with c2:
        try:
            from streamlit_image_coordinates import streamlit_image_coordinates

            st.caption("Click any region to re-read the slide at cellular resolution (starts on densest hotspot).")
            click = streamlit_image_coordinates(shown, key=ui.widget_key(scope, "czi"))
            tkey = ui.widget_key(scope, "czt")
            if click and click.get("unix_time") != ss.get(tkey):
                ss[tkey] = click.get("unix_time")
                sc = W / max(1, click.get("width", disp_w))
                ss[ck] = (click["x"] * sc, click["y"] * sc)
                st.rerun()
        except ImportError:
            st.image(shown)
            ss[ck] = (
                st.slider("Zoom Center X", 0, W - 1, int(cx), key=ui.widget_key(scope, "czx")),
                st.slider("Zoom Center Y", 0, H - 1, int(cy), key=ui.widget_key(scope, "czy")),
            )

    an = sp.analysis_um_per_px
    x_um, y_um = sr.roi_um[0] + cx * s - field_um / 2, sr.roi_um[1] + cy * s - field_um / 2
    raw = reader.read_um(x_um, y_um, field_um, field_um, an)
    marked = np.ascontiguousarray(raw.copy())
    if show_edge and sr.matrix.any():
        x0, y0 = int((x_um - sr.roi_um[0]) / s), int((y_um - sr.roi_um[1]) / s)
        n = int(np.ceil(field_um / s))
        sub = np.zeros((n, n), bool)
        ys0, xs0 = max(0, y0), max(0, x0)
        ys1, xs1 = min(sr.matrix.shape[0], y0 + n), min(sr.matrix.shape[1], x0 + n)
        if ys1 > ys0 and xs1 > xs0:
            sub[ys0 - y0 : ys1 - y0, xs0 - x0 : xs1 - x0] = sr.matrix[ys0:ys1, xs0:xs1]
        big = cv2.resize(sub.astype(np.uint8), raw.shape[1::-1], interpolation=cv2.INTER_LINEAR) > 0
        edge = big & ~cv2.erode(big.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
        edge = cv2.dilate(edge.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
        marked[edge] = ds.region_rgb("matrix", palette)
    n_here = 0
    if show_cells and len(sr.cells):
        c = sr.cells
        sel = (c["x_um"] >= x_um) & (c["x_um"] < x_um + field_um) & (c["y_um"] >= y_um) & (c["y_um"] < y_um + field_um)
        n_here = int(sel.sum())
        for _, r in c[sel].iterrows():
            rad = max(2, int(round(np.sqrt(r["area_um2"] / np.pi) / an)) + 2)
            cv2.circle(
                marked,
                (int((r["x_um"] - x_um) / an), int((r["y_um"] - y_um) / an)),
                rad,
                ds.state_rgb(r["state"], palette),
                2,
                cv2.LINE_AA,
            )
    a, b = st.columns(2)
    a.image(
        viz.zoom_view(raw, raw.shape[1] / 2, raw.shape[0] / 2, max(raw.shape[:2]) / 2, 720, an),
        caption=f"Raw Slide ({an:.2f} µm/px · {field_um} µm FOV)",
        width="stretch",
    )
    b.image(
        viz.zoom_view(marked, raw.shape[1] / 2, raw.shape[0] / 2, max(raw.shape[:2]) / 2, 720, an),
        caption=f"Annotated Nuclei (n = {n_here:,} in field of view)",
        width="stretch",
    )
    ui.render_legend(palette=palette, show_regions=show_edge, show_nuclei=show_cells, has_capsule=False)


def _teach_regions(stain: str, selected_region_file: str, reg_model_map: dict[str, Path], palette: str) -> None:
    ss = st.session_state
    store = default_store()
    res = ss.get("slide_res")
    slide_key = Path(ss.get("slide_path", "slide")).name or "slide"
    st.markdown(
        "Train a multi-scale Random Forest **Tissue Region Classifier** by clicking representative examples of "
        "**Slide Background**, **Native Host Tissue**, **Hydrogel Matrix**, and (optionally) **Fibrotic Capsule**. "
        "Annotations and trained models are persisted automatically inside `.weaver_histo_data/`."
    )

    loaded_reg = None
    prev = ss.get("reg_model_preview")
    if prev is not None:
        loaded_reg = prev[1]
    elif selected_region_file != "Rule-Based (Default)" and selected_region_file in reg_model_map:
        try:
            loaded_reg = ml.PixelClassifier.load(reg_model_map[selected_region_file])
        except Exception:
            loaded_reg = None

    if res is None:
        st.info("Run an analysis (or load Demo Whole Slide) in the Slide Analysis tab to annotate sections.")
        if loaded_reg is not None:
            ui.render_model_diagnostics(
                loaded_reg, "Loaded Tissue Region Model", palette=palette, scope="teach_reg_loaded"
            )
        return

    try:
        from streamlit_image_coordinates import streamlit_image_coordinates
    except ImportError:
        st.error("Interactive click annotation requires `streamlit-image-coordinates`.")
        return

    classes = list(ml.DEFAULT_PIXEL_CLASSES)
    if stain == "trichrome" and "capsule" not in classes:
        classes.append("capsule")
    sid = st.selectbox(
        "Tissue Section to Annotate",
        [s.id for s in res.sections],
        format_func=lambda i: f"Section {i}",
        key="reg_sec",
    )
    sr = next(s for s in res.sections if s.id == sid)
    cls_name = st.radio(
        "Active Annotation Class",
        classes,
        horizontal=True,
        format_func=ds.region_label,
        key="reg_cls_radio",
    )
    cnum = classes.index(cls_name) + 1
    radius = st.slider("Brush Radius (px)", 2, 12, 5, key="reg_brush_radius")

    H, W = sr.roi_rgb.shape[:2]
    disp_w = min(900, W)
    f = W / disp_w
    base = sr.roi_rgb.copy()
    import cv2

    for psid, x, y, k in ss["region_points"]:
        if psid == sid and 1 <= k <= len(classes):
            col = ds.region_rgb(classes[k - 1], palette)
            cv2.circle(base, (int(x), int(y)), radius, col, -1)
            cv2.circle(base, (int(x), int(y)), radius, (15, 23, 42), 1)
    shown = Image.fromarray(base).resize((disp_w, int(H / f)))
    click = streamlit_image_coordinates(shown, key=ui.widget_key("teach_reg", f"click_{sid}"))
    if click and click.get("unix_time") != ss.get("reg_last_click"):
        ss["reg_last_click"] = click.get("unix_time")
        scale = W / max(1, click.get("width", disp_w))
        ss["region_points"].append((sid, click["x"] * scale, click["y"] * scale, cnum))
        store.save_region_corrections(slide_key, ss["region_points"], classes)
        st.rerun()

    pts = ss["region_points"]
    counts = {c: sum(1 for p in pts if p[3] == i + 1) for i, c in enumerate(classes)}
    st.caption(
        "Annotations collected (auto-saved): " + " · ".join(f"{ds.region_label(c)}: {n}" for c, n in counts.items())
    )
    low_marks = [ds.region_label(c) for c, n in counts.items() if 0 < n < 10]
    if low_marks:
        st.warning(
            f"Fewer than 10 clicks marked for: {', '.join(low_marks)}. Add more varied points for balanced training.",
            icon=ui.LEVEL_ICON["warn"],
        )

    b1, b2 = st.columns(2)
    if b1.button("Undo Last Mark", disabled=not pts, key="reg_undo_btn"):
        pts.pop()
        store.save_region_corrections(slide_key, pts, classes)
        st.rerun()
    if b2.button("Clear All Marks", disabled=not pts, key="reg_clear_btn"):
        ss["region_points"] = []
        store.save_region_corrections(slide_key, [], classes)
        st.rerun()

    st.divider()
    existing = ["Start a New Model", *reg_model_map.keys()]
    base_model = st.selectbox("Base Model", existing, key="reg_base")
    name = st.text_input("Model Name", value="hydrogel_regions", key="reg_model_name")
    if st.button("Train Tissue Region Model", type="primary", disabled=sum(counts.values()) < 4, key="reg_train_btn"):
        try:
            model = (
                ml.PixelClassifier.load(reg_model_map[base_model])
                if base_model != "Start a New Model"
                else ml.PixelClassifier(classes, sr.region_um_per_px, stain)
            )
            samples = []
            for s in res.sections:
                sp_pts = [(x, y, k) for (psid, x, y, k) in pts if psid == s.id]
                if sp_pts:
                    if abs(s.region_um_per_px - model.um_per_px) > 0.05:
                        st.warning(
                            f"Section {s.id} resolution ({s.region_um_per_px:.2f} µm/px) differs from model "
                            f"({model.um_per_px:.2f} µm/px); skipped."
                        )
                        continue
                    samples.append((s.roi_rgb, ml.annotations_from_points(s.roi_rgb.shape, sp_pts, radius)))
            model.fit(samples)
            fname = "region_" + "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in name) + ".joblib"
            model.save(store.models_dir / fname)
            store.save_region_corrections(slide_key, pts, classes)
            ss["reg_model_preview"] = (sid, model)
            loaded_reg = model
            st.success(
                f"Persisted `.weaver_histo_data/models/{fname}` — Out-of-Bag Accuracy: **{model.oob_accuracy_:.1%}**. "
                "Select it in the sidebar and re-run analysis."
            )
        except (OSError, ValueError, KeyError, EOFError, pickle.UnpicklingError) as e:
            st.error(f"Could not train model: {type(e).__name__}: {e}")

    prev = ss.get("reg_model_preview")
    if prev and prev[0] == sid:
        pred = prev[1].predict(sr.roi_rgb)
        lut = np.array([ds.region_rgb(c, palette) for c in prev[1].classes], np.float32)
        vis = (0.55 * sr.roi_rgb + 0.45 * lut[np.clip(pred, 1, len(lut)) - 1]).astype(np.uint8)
        st.image(
            viz.draw_scale_bar(vis, sr.region_um_per_px),
            caption="Trained Tissue Region Model Prediction (Calibrated Scale Bar)",
            width="stretch",
        )
        ui.render_legend(
            palette=palette,
            show_regions=True,
            show_nuclei=False,
            has_capsule="capsule" in prev[1].classes,
        )

    if loaded_reg is not None:
        st.divider()
        ui.render_model_diagnostics(loaded_reg, "Tissue Region Classifier", palette=palette, scope="teach_reg_diag")


def _teach_states(selected_state_file: str, state_model_map: dict[str, Path], palette: str) -> None:
    ss = st.session_state
    store = default_store()
    res, reader = ss.get("slide_res"), ss.get("slide_reader")
    slide_key = Path(ss.get("slide_path", "slide")).name or "slide"
    st.markdown(
        "Review a stratified sample of detected nuclei and correct any misclassified nuclear states "
        "(**Intact Nuclei**, **Pyknotic Nuclei**, **Karyolytic (Pale) Nuclei**, or **Nuclear Fragments**). "
        "Corrections and trained models persist automatically inside `.weaver_histo_data/`."
    )

    loaded_state = ss.get("trained_state_model")
    if (
        loaded_state is None
        and selected_state_file != "Rule-Based (Default)"
        and selected_state_file in state_model_map
    ):
        try:
            loaded_state = ml.StateClassifier.load(state_model_map[selected_state_file])
        except Exception:
            loaded_state = None

    if res is None or reader is None or not len(res.cells):
        st.info("Run an analysis (or load Demo Whole Slide) in the Slide Analysis tab first.")
        if loaded_state is not None:
            ui.render_model_diagnostics(
                loaded_state, "Loaded Nuclear State Classifier", palette=palette, scope="teach_st_loaded"
            )
        return

    n = st.slider("Nuclei Sample Size to Review", 24, 120, 48, 12, key="st_sample_n")
    if st.button("Sample Nuclei for Review", type="primary", key="st_sample_btn"):
        cells = res.cells
        per = max(3, n // 4)
        parts = [g.sample(min(per, len(g)), random_state=0) for _, g in cells.groupby("state")]
        pick = pd.concat(parts).sample(frac=1, random_state=1).head(n).reset_index(drop=True)
        an_um = ss["slide_sp"].analysis_um_per_px
        crops = []
        for _, r in pick.iterrows():
            tile = reader.read_um(r["x_um"] - 18, r["y_um"] - 18, 36, 36, an_um)
            crops.append(
                _data_uri(
                    np.asarray(Image.fromarray(tile).resize((tile.shape[1] * 2, tile.shape[0] * 2), Image.BICUBIC))
                )
            )
        guess_labels = [ds.state_label(s) for s in pick["state"]]
        ss["review_df"] = pd.DataFrame(
            {
                "Nucleus Crop": crops,
                "Current Classification": guess_labels,
                "Verified Label": guess_labels,
                "Section": pick["section_id"],
                "_idx": pick.index,
            }
        )
        ss["review_cells"] = pick

    rdf = ss.get("review_df")
    if rdf is not None:
        label_to_key = {ds.state_label(k): k for k in ds.NUCLEAR_STATE_ORDER}
        options = list(label_to_key.keys())
        cfg = {
            "Nucleus Crop": st.column_config.ImageColumn("Nucleus Crop", width="small"),
            "Current Classification": st.column_config.TextColumn("Current Classification"),
            "Verified Label": st.column_config.SelectboxColumn("Verified Label", options=options, required=True),
            "Section": st.column_config.NumberColumn("Section", format="%d"),
        }
        try:
            edited = st.data_editor(
                rdf.drop(columns=["_idx"]),
                column_config=cfg,
                hide_index=True,
                row_height=84,
                disabled=["Nucleus Crop", "Current Classification", "Section"],
                key="review_editor",
                width="stretch",
            )
        except TypeError:
            edited = st.data_editor(
                rdf.drop(columns=["_idx"]),
                column_config=cfg,
                hide_index=True,
                disabled=["Nucleus Crop", "Current Classification", "Section"],
                key="review_editor",
                width="stretch",
            )
        changed = int((edited["Verified Label"] != edited["Current Classification"]).sum())
        st.caption(f"{changed:,} label(s) corrected out of {len(edited):,} reviewed nuclei.")

        existing = ["Start a New Model", *state_model_map.keys()]
        base_model = st.selectbox("Base Model", existing, key="st_base")
        name = st.text_input("Model Name", value="nuclear_states", key="st_model_name")
        if st.button("Train Nuclear State Classifier", type="primary", key="st_train_btn"):
            try:
                model = (
                    ml.StateClassifier.load(state_model_map[base_model])
                    if base_model != "Start a New Model"
                    else ml.StateClassifier()
                )
                cells = ss["review_cells"].reset_index(drop=True)
                raw_labels = np.array([label_to_key.get(lbl, lbl) for lbl in edited["Verified Label"]], dtype=object)
                model.fit(cells, raw_labels)
                fname = "state_" + "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in name) + ".joblib"
                model.save(store.models_dir / fname)
                corrections = [
                    {
                        "section_id": int(cells.loc[i, "section_id"]),
                        "x_um": float(cells.loc[i, "x_um"]),
                        "y_um": float(cells.loc[i, "y_um"]),
                        "original_state": str(cells.loc[i, "state"]),
                        "verified_state": str(raw_labels[i]),
                    }
                    for i in range(len(cells))
                ]
                store.save_state_corrections(slide_key, corrections)
                ss["trained_state_model"] = model
                loaded_state = model
                cv_str = (
                    f"{model.cv_accuracy_:.1%}"
                    if model.cv_accuracy_ is not None
                    else "N/A (too few examples in rare class)"
                )
                st.success(
                    f"Persisted `.weaver_histo_data/models/{fname}` ({len(model.train_y):,} labeled nuclei · "
                    f"Cross-Validated Accuracy: **{cv_str}**)."
                )
            except (OSError, ValueError, KeyError, EOFError, pickle.UnpicklingError) as e:
                st.error(f"Could not train classifier: {type(e).__name__}: {e}")

    if loaded_state is not None:
        st.divider()
        ui.render_model_diagnostics(loaded_state, "Nuclear State Classifier", palette=palette, scope="teach_st_diag")


HELP = """
### How Whole-Slide Biomaterial Analysis Works

1. **Tissue Section Detection:** Reads a low-resolution slide overview and segments stained tissue
   sections by hue, excluding paper labels, pen ink, and dark slide holders.
2. **Coarse Compartment Mapping (~2 µm/px):** Identifies **Native Host Tissue**, **Hydrogel Matrix**,
   and (on Masson's Trichrome) **Fibrotic Capsule**, computing construct geometry, capsule thickness,
   and signed distance to the implant wall.
3. **Cellular-Resolution Tiling (~0.5 µm/px):** Segments and splits touching nuclei across overlapping
   tiles using Ruifrok-Johnston OD deconvolution and `peak_local_max` watershed splitting.
4. **Morphological State Classification:** Assigns every nucleus to **Intact Nuclei**, **Pyknotic
   Nuclei**, **Karyolytic (Pale) Nuclei**, or **Nuclear Fragments** relative to the slide's reference
   nucleus (or via your custom trained Random Forest).

### Local Persistence
- **Saved Runs:** Click **Save Run Locally** (or enable **Auto-save completed runs**) to save KPIs,
  overlays, nuclei, spatial profiles, and GeoJSON annotations in `.weaver_histo_data/`.
- **Trained Models & Corrections:** All trained Random Forest models and manual clicks persist
  automatically in `.weaver_histo_data/models/` and `.weaver_histo_data/annotations/`.
"""
