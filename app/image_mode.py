"""Single-image / region analysis mode (PNG, JPG, TIFF) with 1-Click Demo Mode & Local Persistence."""

from __future__ import annotations

import hashlib
import logging
from pathlib import Path

import numpy as np
import streamlit as st
import ui_common as ui
from PIL import Image

from weaver_histo import Params, analyze, charts, demo, exports, focus, metrics, ml, stains, viz
from weaver_histo import display_schema as ds
from weaver_histo.loading import load_image
from weaver_histo.pipeline import density_sigma
from weaver_histo.report import Sample
from weaver_histo.storage import default_store

logger = logging.getLogger(__name__)

MODELS = Path(__file__).resolve().parents[1] / "models"
FULL_RES_CAP = 12000
FOCUS_LABELS = {
    "Each tissue section separately (recommended)": "sections",
    "One region around all tissue": "tissue",
    "Off: analyze entire image": "none",
}


def _hex_to_rgb(h: str):
    h = h.lstrip("#")
    return tuple(int(h[i : i + 2], 16) for i in (0, 2, 4))


def _file_key(f) -> str:
    return f"{f.name}:{f.size}:{hashlib.md5(f.getvalue()[:65536]).hexdigest()[:8]}"


@st.cache_data(show_spinner=False, max_entries=24)
def _load_full(data: bytes, name: str):
    import io

    return load_image(io.BytesIO(data), max_side=FULL_RES_CAP)


@st.cache_data(show_spinner=False, max_entries=4)
def _cached_demo(stain: str):
    return demo.run_demo_image(stain=stain)


def _plan(f, stain, mode, pad, merge):
    rgb, down = _load_full(f.getvalue(), f.name)
    return rgb, down, focus.plan_focus(rgb, stain, mode, pad_frac=pad, merge_frac=merge)


def _load_demo_into_state(stain: str) -> None:
    with st.spinner(f"Running {ds.stain_label(stain)} biomaterial implant analysis..."):
        name, res = _cached_demo(stain)
    smp = Sample(
        name,
        res.summary,
        res.cells,
        res.notes,
        res.profile,
        calibrated=True,
        image_name=name,
        region_id=1,
    )
    st.session_state["img_samples"] = [smp]
    st.session_state["img_views"] = {name: res}
    st.session_state["img_is_demo"] = True
    st.session_state["img_demo_stain"] = stain
    st.session_state.pop("reloaded_run_meta", None)


def render() -> None:
    ss = st.session_state
    palette = ui.active_palette()
    store = default_store()

    # Handle 1-click demo trigger from sidebar or landing hero
    if ss.pop("trigger_demo", None) is not None:
        _load_demo_into_state(ss.get("demo_preset_select", "trichrome"))

    with st.sidebar:
        st.subheader("Image Settings")
        stain_label = st.radio("Stain Type", ["H&E", "Masson's Trichrome"], key="img_stain")
        stain = "he" if stain_label == "H&E" else "trichrome"

        um_in = st.number_input(
            "Pixel Calibration (µm/px; 0 = uncalibrated)",
            min_value=0.0,
            value=0.5,
            step=0.05,
            format="%.4f",
            key="img_um_in",
            help="Microns per pixel of the original export (QuPath: Image tab → Pixel width). Set to 0 if unknown.",
        )

        # User-tunable Detection Sensitivity slider (higher sensitivity = lower OD threshold -> catches fainter nuclei)
        sensitivity = st.slider(
            "Detection Sensitivity",
            min_value=0.4,
            max_value=1.4,
            value=1.0,
            step=0.05,
            key="img_nuc_sensitivity",
            help=(
                "Balanced default (1.0). Increase to detect fainter hematoxylin/trichrome nuclei; "
                "decrease if background stroma is over-segmented."
            ),
        )
        nuc_scale = round(max(0.4, 1.8 - sensitivity), 3)

        MODELS.mkdir(exist_ok=True)
        model_map = dict(store.list_models("state", extra_dirs=[MODELS]))
        state_file = st.selectbox(
            "Nuclear State Classifier",
            ["Rule-Based (Default)", *model_map.keys()],
            key="img_state_model",
            help="Select a custom trained StateClassifier or use built-in morphological rules.",
        )

        with st.expander("Advanced Settings"):
            focus_label = st.radio(
                "Tissue Focusing Mode",
                list(FOCUS_LABELS),
                key="img_focus_mode",
                help=(
                    "Automatically isolates stained tissue sections and excludes glass, "
                    "slide labels, and scanner frames."
                ),
            )
            focus_mode = FOCUS_LABELS[focus_label]
            pad = st.slider(
                "Tissue Crop Margin",
                0.0,
                0.25,
                0.05,
                0.01,
                format="%.2f",
                disabled=focus_mode == "none",
                key="img_pad",
            )
            merge = st.slider(
                "Section Merge Gap (fraction of width)",
                0.002,
                0.03,
                0.008,
                0.002,
                format="%.3f",
                disabled=focus_mode != "sections",
                key="img_merge",
            )
            max_side = st.select_slider(
                "Max Pixels per Region (Long Side)",
                options=[1500, 2000, 3000, 4000, 6000],
                value=3000,
                key="img_max_side",
            )
            norm_label = st.selectbox(
                "Stain Normalization",
                ["None", "Macenko (H&E only)", "Reinhard (reference)"],
                key="img_norm",
            )
            norm = {"None": "none", "Macenko (H&E only)": "macenko", "Reinhard (reference)": "reinhard"}[norm_label]
            ref_file = None
            if norm == "reinhard":
                ref_file = st.file_uploader(
                    "Reference Slide Image", type=["png", "jpg", "jpeg", "tif", "tiff"], key="ref"
                )

            mask_files = st.file_uploader(
                "Optional Hand-Drawn Hydrogel Masks (<name>_mask.png)",
                type=["png", "tif", "tiff"],
                accept_multiple_files=True,
                key="masks",
            )

            he_vec = "reference"
            if stain == "he":
                he_vec = st.selectbox(
                    "H&E Stain Vectors",
                    ["reference", "estimate"],
                    key="img_he_vec",
                    format_func=lambda v: (
                        "Ruifrok-Johnston Reference (Recommended)" if v == "reference" else "Macenko Per-Image Estimate"
                    ),
                )
            pyk_dark = st.slider("Pyknotic Min Relative Darkness", 1.0, 2.0, 1.15, 0.05, key="img_pyk_dark")
            pyk_area = st.slider("Pyknotic Max Relative Area", 0.2, 0.9, 0.60, 0.05, key="img_pyk_area")
            frag_area = st.slider("Fragment Max Relative Area", 0.05, 0.4, 0.25, 0.01, key="img_frag_area")
            pale_dark = st.slider("Karyolytic (Pale) Max Darkness", 0.2, 0.9, 0.60, 0.05, key="img_pale_dark")
            matrix_thr = st.number_input(
                "Hydrogel Threshold Override (0 = auto)", min_value=0.0, value=0.0, step=0.05, key="img_mat_thr"
            )
            capsule_um = st.number_input(
                "Fibrotic Capsule Search Distance (µm)", min_value=10.0, value=150.0, step=10.0, key="img_cap_um"
            )
            tissue_thr = st.number_input(
                "Tissue Threshold Override (0 = auto)", min_value=0.0, value=0.0, step=0.01, key="img_tis_thr"
            )
            tri_blue = tri_red = None
            if stain == "trichrome" and st.checkbox("Custom Trichrome Stain Colors", key="img_tri_custom"):
                tri_blue = _hex_to_rgb(st.color_picker("Collagen (Aniline Blue)", "#4673B4", key="img_tri_b"))
                tri_red = _hex_to_rgb(st.color_picker("Cytoplasm / Muscle (Red)", "#C84660", key="img_tri_r"))
            line_w_override = st.selectbox(
                "Overlay Contour Thickness",
                options=[0, 1, 2, 3, 4],
                index=0,
                key="img_line_w",
                format_func=lambda v: "Auto (scaled to image size)" if v == 0 else f"{v} px",
            )

    # Landing Hero Card when no results are loaded yet
    if not ss.get("img_samples"):
        st.markdown(
            """
            <div class="wh-hero-card">
                <h3>Ready to Analyze Biomaterial Histology</h3>
                <p>
                    Upload H&amp;E or Masson's Trichrome micrographs below, or launch a bundled
                    <b>Hydrogel Implant Demo</b> in one click to explore calibrated overlays, fibrotic capsule
                    thickness distributions, spatial foreign-body response profiles, and QuPath-compatible exports.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        h1, h2, _ = st.columns([1.85, 1.25, 1.5])
        if h1.button(
            "Load Demo Implant Slide (Masson's Trichrome)",
            type="primary",
            icon=":material/science:",
            key="hero_demo_tri",
            width="stretch",
        ):
            _load_demo_into_state("trichrome")
            st.rerun()
        if h2.button(
            "Load H&E Demo Slide",
            icon=":material/biotech:",
            key="hero_demo_he",
            width="stretch",
        ):
            _load_demo_into_state("he")
            st.rerun()

    # Upload Section
    with st.expander(
        "Upload New Histology Images (PNG, JPG, TIFF)",
        expanded=not bool(ss.get("img_samples")),
        icon=":material/upload_file:",
    ):
        files = st.file_uploader(
            "Select one or more micrographs or tissue scans",
            type=["png", "jpg", "jpeg", "tif", "tiff"],
            accept_multiple_files=True,
            key="img_uploader",
        )
        if files:
            fine_res = 0 < um_in <= 2.0
            picks: dict[str, list[int]] = {}
            plans = {}
            for f in files:
                try:
                    with st.spinner(f"Detecting tissue sections in {f.name}..."):
                        rgb_full, load_down, plan = _plan(f, stain, focus_mode, pad, merge)
                except Exception as e:
                    logger.exception("Could not read %s", f.name)
                    st.error(
                        f"Could not read **{f.name}** ({type(e).__name__}: {e}). "
                        "Verify the file is a valid, uncorrupted PNG, JPG, or TIFF image."
                    )
                    continue
                plans[f.name] = (rgb_full, load_down, plan)
                with st.container(border=True):
                    st.markdown(f"**{f.name}** — {rgb_full.shape[1]:,} × {rgb_full.shape[0]:,} px")
                    for n in plan.notes:
                        if "slide overview" in n and fine_res:
                            continue
                        (st.warning if "slide overview" in n else st.caption)(n)
                    left, right = st.columns([2, 3])
                    left.image(focus.draw_plan(plan), caption="Detected Tissue Sections", width="stretch")
                    cols = right.columns(min(4, max(1, len(plan.regions))))
                    chosen = []
                    for i, reg in enumerate(plan.regions):
                        prev_crop, _ = focus.crop_region(rgb_full, plan, reg, max_side=500)
                        with cols[i % len(cols)]:
                            st.image(
                                prev_crop,
                                width="stretch",
                                caption=f"Section {reg.id}: {reg.size[0]:,} × {reg.size[1]:,} px",
                            )
                            if st.checkbox(
                                f"Analyze Section {reg.id}",
                                True,
                                key=ui.widget_key(f"{_file_key(f)}_{focus_mode}", f"pick_{reg.id}"),
                            ):
                                chosen.append(reg.id)
                    picks[f.name] = chosen

            n_regions = sum(len(v) for v in picks.values())
            if st.button(
                f"Run Analysis on {n_regions} Section(s)",
                type="primary",
                disabled=n_regions == 0,
                key="img_run_btn",
            ):
                reinhard_target = None
                if norm == "reinhard":
                    if ref_file is None:
                        st.error("Upload a reference image for Reinhard stain normalization, or choose another method.")
                        st.stop()
                    ref_rgb, _ = load_image(ref_file, max_side=1500)
                    reinhard_target = stains.lab_stats(ref_rgb)

                masks = {}
                for mf in mask_files or []:
                    key = Path(mf.name).stem
                    key = key[:-5] if key.endswith("_mask") else key
                    masks[key] = np.asarray(Image.open(mf).convert("L")) > 127

                state_model = None
                if state_file != "Rule-Based (Default)":
                    try:
                        state_model = ml.StateClassifier.load(model_map[state_file])
                    except (OSError, ValueError, KeyError, EOFError) as e:
                        st.error(f"Could not load model {state_file}: {type(e).__name__}: {e}")
                        st.stop()

                samples, views = [], {}
                jobs = [(name, rid) for name, ids in picks.items() for rid in ids]
                bar = st.progress(0.0, text="Starting analysis...")
                for i, (name, rid) in enumerate(jobs):
                    rgb_full, load_down, plan = plans[name]
                    reg = next(r for r in plan.regions if r.id == rid)
                    multi = len(plan.regions) > 1
                    base_sname = f"{Path(name).stem} · Section {rid}" if multi else Path(name).stem
                    # Ensure distinct sample names even if duplicate filenames were uploaded
                    sname = base_sname if base_sname not in views else f"{base_sname} ({i + 1})"
                    bar.progress(i / len(jobs), text=f"Analyzing {sname} ({i + 1}/{len(jobs)})...")
                    try:
                        crop, crop_down = focus.crop_region(rgb_full, plan, reg, max_side=max_side)
                        down = load_down * crop_down
                        m = masks.get(Path(name).stem)
                        notes = (
                            [n for n in plan.notes if "slide overview" in n]
                            if plan.is_overview and not fine_res
                            else []
                        )
                        if m is not None:
                            full_m = (
                                np.asarray(
                                    Image.fromarray((m * 255).astype(np.uint8)).resize(
                                        (rgb_full.shape[1], rgb_full.shape[0]), Image.NEAREST
                                    )
                                )
                                > 127
                            )
                            m = focus.crop_mask(full_m, reg, crop.shape[:2])
                            notes.append("Hand-drawn Hydrogel Matrix mask applied.")
                        p = Params(
                            stain=stain,
                            um_per_px=(um_in * down) if um_in > 0 else None,
                            normalization=norm,
                            reinhard_target=reinhard_target,
                            he_vector_source=he_vec,
                            tissue_threshold=tissue_thr or None,
                            nuclei_thresh_scale=nuc_scale,
                            pyknotic_rel_dark=pyk_dark,
                            pyknotic_rel_area=pyk_area,
                            fragment_rel_area=frag_area,
                            pale_rel_dark=pale_dark,
                            matrix_thresh=matrix_thr or None,
                            capsule_search_um=capsule_um,
                            tri_blue_rgb=tri_blue,
                            tri_red_rgb=tri_red,
                        )
                        if crop_down > 1.05:
                            eff = f" ({p.um_per_px:.2f} µm/px)" if p.um_per_px else ""
                            notes.append(
                                f"Region was shrunk {crop_down:.1f}× to fit Max Pixels per Region ({max_side} px), "
                                f"so nuclei were detected at reduced resolution{eff}."
                            )
                        res = analyze(crop, p, matrix_mask=m, state_model=state_model)
                        summary = {
                            "image": name,
                            "region_id": rid,
                            **res.summary,
                            "downscale": down,
                            "focus_zoom": max(rgb_full.shape[:2]) / max(reg.size),
                        }
                        smp = Sample(
                            sname,
                            summary,
                            res.cells,
                            res.notes + notes,
                            res.profile,
                            calibrated=p.um_per_px is not None,
                            image_name=name,
                            region_id=rid,
                        )
                        samples.append(smp)
                        views[sname] = res
                    except Exception as e:
                        logger.exception("Analysis failed for %s", sname)
                        st.warning(f"{sname}: analysis failed ({type(e).__name__}: {e})")
                bar.progress(1.0, text="Analysis complete")
                ss["img_samples"], ss["img_views"] = samples, views
                ss["img_is_demo"] = False
                ss.pop("reloaded_run_meta", None)
                if ss.get("auto_save_runs") and samples:
                    ui.auto_save_run(
                        samples, views, samples[0].image_name or samples[0].name, mode="image", palette=palette
                    )
                st.rerun()

    if ss.get("img_samples"):
        _results(ss["img_samples"], ss["img_views"], line_w_override, palette)


def _results(samples: list[Sample], views: dict, line_w_override: int, palette: str) -> None:
    ui.show_save_notice()
    reloaded = st.session_state.get("reloaded_run_meta")
    if reloaded:
        st.success(
            f"**Reloaded Saved Run:** {reloaded['label']} (saved {reloaded['created_at']})."
            + (f" — *{reloaded['notes']}*" if reloaded.get("notes") else ""),
            icon=":material/restore:",
        )
    elif st.session_state.get("img_is_demo"):
        d_stain = st.session_state.get("img_demo_stain", "trichrome")
        st.info(
            f"**Portfolio Demo Mode Active:** {demo.DEMO_PRESETS[d_stain]['label']}. "
            "Switch stains or color palettes anytime in the sidebar.",
            icon=":material/science:",
        )

    first_smp = samples[0]
    first_res = views[first_smp.name]
    ctx_meta = ui.context_banner(
        slide_name=first_smp.image_name or first_smp.name,
        stain=str(first_smp.summary.get("stain", "he")),
        width_px=int(first_res.rgb.shape[1]),
        height_px=int(first_res.rgb.shape[0]),
        um_per_px=first_res.params.um_per_px,
        analysis_mode=str(first_smp.summary.get("state_source", "rules")),
        n_sections=len(samples),
    )

    ui.render_save_run_bar(
        samples, views, mode="image", palette=palette, scope=f"img_root_{len(samples)}_{first_smp.name}"
    )
    ui.overview(samples, scope=f"img_overview_{len(samples)}")

    if len(samples) == 1:
        _sample_view(
            first_smp,
            first_res,
            smp_idx=0,
            line_w_override=line_w_override,
            palette=palette,
            ctx_meta=ctx_meta,
            all_samples=samples,
            all_views=views,
        )
    else:
        tabs = st.tabs([s.name for s in samples])
        for smp_idx, (tab, smp) in enumerate(zip(tabs, samples, strict=True)):
            with tab:
                _sample_view(
                    smp,
                    views[smp.name],
                    smp_idx=smp_idx,
                    line_w_override=line_w_override,
                    palette=palette,
                    ctx_meta=ctx_meta,
                    all_samples=samples,
                    all_views=views,
                )

    with st.expander("Scientific Methods & Biological Interpretation Notes"):
        st.markdown(
            "- **Nuclear State Proxies:** *Pyknotic*, *Karyolytic (Pale)*, and *Nuclear Fragments* are H&E / Trichrome "
            "morphological proxies (chromatin condensation, lysis, and karyorrhexis). Confirm definitive apoptosis or "
            "necrosis with TUNEL or cleaved caspase-3 immunostaining.\n"
            "- **Tissue Composition Denominators:** *Slide Background* (empty glass) is strictly excluded from "
            "tissue area percentages so *Native Host Tissue*, *Hydrogel Matrix*, and *Fibrotic Capsule* "
            "sum to 100% of tissue.\n"
            "- **Spatial Foreign-Body Response (FBR) Profile:** Signed distance is measured perpendicular to the "
            "hydrogel–host interface (`< 0 µm` inside Hydrogel Matrix; `0 µm` implant wall; `> 0 µm` peri-implant "
            "capsule and Native Host Tissue).\n"
            "- **Fibrotic Capsule Thickness:** Computed as local skeleton width (`2 × distance-to-boundary`) along the "
            "contiguous aniline-blue collagen rim contacting the Hydrogel Matrix on Masson's Trichrome slides."
        )


def _sample_view(
    smp: Sample,
    r,
    smp_idx: int,
    line_w_override: int,
    palette: str,
    ctx_meta: dict[str, str],
    all_samples: list[Sample],
    all_views: dict,
) -> None:
    # Deterministic unique scope for every chart, dataframe, and widget in this sample view
    scope = f"img_{smp_idx}_{smp.name}"
    cal = r.params.um_per_px is not None
    s = r.params.um_per_px or 1.0
    U = "µm" if cal else "px"
    u_key = "um" if cal else "px"
    stain = r.params.stain
    dens_unit = "nuclei/mm²" if cal else "nuclei/Mpx²"
    has_cap = r.capsule is not None and r.capsule.any()
    line_w = line_w_override if line_w_override > 0 else viz.auto_line_width(r.rgb.shape)

    # Resolution guardrail banner (Issue 2)
    ui.render_resolution_guardrail(smp, r.rgb.shape)

    # Executive KPI Strip + Key Findings Callout
    kpi_items = ui.render_fbr_kpis(smp)
    findings = ui.render_key_findings(smp)
    ui.quality(smp)

    # Precompute publication Plotly figures
    comp_df = metrics.tissue_composition(r.tissue, r.matrix, r.capsule, s, u_key)
    fig_comp = charts.tissue_composition_chart(comp_df, stain=stain, calibrated=cal, palette=palette)
    fig_profile = charts.spatial_fbr_profile_chart(
        smp.profile,
        stain=stain,
        calibrated=cal,
        palette=palette,
        capsule_width_um=smp.summary.get(f"capsule_thickness_p90_{u_key}"),
    )
    fig_capsule = charts.capsule_thickness_chart(
        r.capsule_thickness,
        stain=stain,
        calibrated=cal,
        palette=palette,
        coverage_pct=smp.summary.get("capsule_coverage_pct"),
    )
    fig_states_default = charts.nuclear_state_by_zone_chart(r.cells, stain=stain, mode="stacked_pct", palette=palette)

    images = {}
    for s_item in all_samples:
        rv = all_views[s_item.name]
        lw_i = line_w_override if line_w_override > 0 else viz.auto_line_width(rv.rgb.shape)
        stem = s_item.name.replace(" · ", "_").replace(" ", "_")
        images[f"{stem}_raw.png"] = ui.png_bytes(viz.draw_scale_bar(rv.rgb, rv.params.um_per_px))
        images[f"{stem}_overlay.png"] = ui.png_bytes(
            viz.make_overlay(rv, lw_i, palette=palette, layer_mode="combined", add_scale_bar=True)
        )
        images[f"{stem}_density.png"] = ui.png_bytes(viz.draw_scale_bar(viz.density_heatmap(rv), rv.params.um_per_px))

    primary_overlay_png = ui.png_bytes(
        viz.make_overlay(r, line_w, palette=palette, layer_mode="combined", add_scale_bar=True)
    )
    html_bytes = exports.build_html_report(
        sample=smp,
        kpi_items=kpi_items,
        key_findings=findings,
        overlay_png=primary_overlay_png,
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
        primary_obj=r,
        html_report_bytes=html_bytes,
        palette=palette,
    )

    t_ov, t_fbr, t_nuc, t_dens, t_zoom, t_data = st.tabs(
        [
            "Histology & Tissue Composition",
            "Spatial FBR & Capsule",
            "Nuclear States & Morphology",
            "Local Density Map",
            "Zoom Explorer",
            "Data Tables & Metrics",
        ]
    )

    with t_ov:
        c_ctrl1, c_ctrl2, c_ctrl3 = st.columns([2.2, 1.5, 1.2])
        layer_choice = c_ctrl1.radio(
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
        opacity = c_ctrl2.slider(
            "Overlay Opacity",
            0.10,
            1.00,
            0.55,
            0.05,
            key=ui.widget_key(scope, "overlay_opacity"),
            disabled=layer_choice == "raw",
        )
        side_by_side = c_ctrl3.toggle(
            "Side-by-Side (Raw vs. Overlay)",
            value=True,
            key=ui.widget_key(scope, "side_by_side"),
        )

        raw_with_bar = viz.draw_scale_bar(r.rgb, r.params.um_per_px)
        annotated = viz.make_overlay(
            r,
            line_width=line_w,
            palette=palette,
            layer_mode=layer_choice,
            opacity=opacity,
            add_scale_bar=True,
        )

        if side_by_side and layer_choice != "raw":
            left, right = st.columns(2)
            left.image(raw_with_bar, caption=f"Raw Slide ({ds.stain_label(stain)})", width="stretch")
            right.image(annotated, caption="Annotated Overlay (Calibrated Scale Bar)", width="stretch")
        else:
            st.image(annotated, caption="Histology View (Calibrated Scale Bar)", width="stretch")

        ui.render_legend(
            palette=palette,
            show_regions=layer_choice in ("combined", "regions"),
            show_nuclei=layer_choice in ("combined", "nuclei"),
            has_capsule=has_cap or (r.collagen is not None and r.collagen.any()),
        )

        # Issue 2: Nucleus Detection QC Zoom Panel
        ui.render_qc_zoom_panel(r, smp, palette=palette, scope=scope)

        st.divider()
        st.plotly_chart(fig_comp, width="stretch", key=ui.widget_key(scope, "chart_tissue_comp"))

        sec_name = "Eosin Channel" if stain == "he" else "Aniline-Blue Collagen Channel"
        with st.expander(f"Deconvolved {sec_name}"):
            st.image(
                viz.draw_scale_bar(
                    np.repeat(viz.channel_image(r.second, r.tissue)[..., None], 3, axis=2),
                    r.params.um_per_px,
                ),
                caption=f"{sec_name} (darker pixels indicate stronger optical density)",
                width="stretch",
            )

    with t_fbr:
        st.plotly_chart(fig_profile, width="stretch", key=ui.widget_key(scope, "chart_spatial_fbr"))
        st.divider()
        col_cap, col_tbl = st.columns([1.05, 1.15])
        with col_cap:
            st.plotly_chart(fig_capsule, width="stretch", key=ui.widget_key(scope, "chart_capsule_thk"))
        with col_tbl:
            st.markdown("##### Spatial Distance Band Breakdown")
            if smp.profile is not None and len(smp.profile):
                ui.formatted_profile_table(smp.profile, calibrated=cal, scope=scope)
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
            else charts.nuclear_state_by_zone_chart(r.cells, stain=stain, mode="grouped", palette=palette)
        )
        st.plotly_chart(fig_states, width="stretch", key=ui.widget_key(scope, "chart_nuclear_states"))

        st.markdown("##### Nuclear State Counts & Proportions by Anatomical Zone")
        ui.state_summary_table(r.cells, scope=scope)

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
            fig_scat = charts.nuclear_morphology_scatter(
                r.cells,
                stain=stain,
                calibrated=cal,
                y_metric=y_pick,
                palette=palette,
            )
            st.plotly_chart(fig_scat, width="stretch", key=ui.widget_key(scope, "chart_morph_scatter"))

    with t_dens:
        c = r.cells
        whole = c[c["state"] != "fragment"] if len(c) else c
        cy = (whole[f"y_{u_key}"] / s).to_numpy() if len(whole) else np.array([])
        cx = (whole[f"x_{u_key}"] / s).to_numpy() if len(whole) else np.array([])
        ui.density_panel(
            r.rgb,
            lambda sig: metrics.local_density(cy, cx, r.tissue, s, sig),
            r.tissue,
            dens_unit,
            key=scope,
            default_sigma=density_sigma(r.params, r.tissue.shape),
            length_unit=U,
            um_per_px=r.params.um_per_px,
        )

    with t_zoom:
        start = None
        if r.density is not None and np.isfinite(r.density).any():
            yy, xx = np.unravel_index(np.nanargmax(r.density), r.density.shape)
            start = (float(xx), float(yy))
        ui.magnifier(
            {
                "Raw Slide": r.rgb,
                "Annotated Overlay": viz.make_overlay(
                    r, 1, palette=palette, layer_mode="combined", add_scale_bar=False
                ),
            },
            key=scope,
            um_per_px=r.params.um_per_px,
            start=start,
        )

    with t_data:
        st.markdown("##### Filterable Per-Nucleus Measurements")
        ui.filterable_cells_table(r.cells, calibrated=cal, stain=stain, key=scope)
        st.divider()
        st.markdown("##### Complete Grouped Summary Metrics")
        ui.grouped_metrics(smp, scope=scope)
