"""Shared publication-grade UI components for Single-Image, Whole-Slide, and Saved Runs views."""

from __future__ import annotations

import hashlib
import html
import io
import logging
import zipfile
from typing import Any

import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

from weaver_histo import charts, exports, metrics, report, viz
from weaver_histo import display_schema as ds
from weaver_histo.report import Sample
from weaver_histo.storage import default_store

LEVEL_ICON = {"ok": ":material/check_circle:", "warn": ":material/warning:", "bad": ":material/error:"}


def widget_key(scope: str, name: str) -> str:
    """Return a deterministic, globally unique Streamlit element key scoped by view + sample + widget."""
    digest = hashlib.md5(f"{scope}::{name}".encode()).hexdigest()[:10]
    safe_name = "".join(ch if ch.isalnum() or ch == "_" else "_" for ch in name)[:32]
    return f"wh_{safe_name}_{digest}"


# ------------------------------------------------------------------------------
# Custom Publication-Grade CSS Theme
# ------------------------------------------------------------------------------


def inject_styles() -> None:
    """Inject subtle, crisp styling for context banner, KPI cards, findings callout, and legends."""
    st.markdown(
        """
        <style>
        .block-container { padding-top: 1.4rem; padding-bottom: 2.5rem; }
        .wh-context-banner {
            display: flex; flex-wrap: wrap; align-items: center; gap: 0.55rem 1.1rem;
            background: #F8FAFC; border: 1px solid #E2E8F0; border-radius: 10px;
            padding: 0.72rem 1.05rem; margin: 0.35rem 0 1.0rem 0; font-size: 0.87rem; color: #334155;
        }
        .wh-context-item { display: inline-flex; align-items: center; gap: 0.35rem; }
        .wh-context-key { font-weight: 600; color: #0F172A; }
        .wh-context-pill {
            background: #EFF6FF; color: #0369A1; border: 1px solid #BAE6FD;
            border-radius: 999px; padding: 0.12rem 0.6rem; font-weight: 600; font-size: 0.8rem;
        }
        .wh-findings {
            background: linear-gradient(135deg, #F8FAFC 0%, #EFF6FF 100%);
            border: 1px solid #BFDBFE; border-left: 4px solid #0072B2;
            border-radius: 10px; padding: 0.9rem 1.15rem; margin: 0.75rem 0 1.2rem 0;
        }
        .wh-findings-title {
            font-size: 0.92rem; font-weight: 700; color: #0F172A;
            margin: 0 0 0.45rem 0; letter-spacing: 0.01em;
        }
        .wh-findings ul { margin: 0; padding-left: 1.25rem; }
        .wh-findings li { margin-bottom: 0.32rem; font-size: 0.9rem; color: #1E293B; line-height: 1.48; }
        .wh-findings li:last-child { margin-bottom: 0; }
        .wh-legend-box {
            background: #FFFFFF; border: 1px solid #E2E8F0; border-radius: 10px;
            padding: 0.75rem 0.95rem; margin-top: 0.5rem;
        }
        .wh-legend-heading {
            font-size: 0.76rem; font-weight: 700; text-transform: uppercase;
            letter-spacing: 0.04em; color: #64748B; margin: 0 0 0.45rem 0;
        }
        .wh-legend-grid { display: flex; flex-wrap: wrap; gap: 0.5rem 1.1rem; }
        .wh-legend-item {
            display: inline-flex; align-items: center; gap: 0.42rem;
            font-size: 0.84rem; color: #1E293B;
        }
        .wh-swatch {
            width: 12px; height: 12px; border-radius: 3px; display: inline-block;
            border: 1px solid rgba(15, 23, 42, 0.22); flex-shrink: 0;
        }
        .wh-swatch.round { border-radius: 999px; }
        .wh-hero-card {
            background: linear-gradient(135deg, #F8FAFC 0%, #F1F5F9 100%);
            border: 1px solid #CBD5E1; border-radius: 12px; padding: 1.35rem 1.5rem;
            margin: 0.5rem 0 1.1rem 0;
        }
        .wh-hero-card h3 { margin: 0 0 0.4rem 0; font-size: 1.15rem; color: #0F172A; }
        .wh-hero-card p { margin: 0; font-size: 0.92rem; color: #475569; line-height: 1.5; }
        div[data-testid="stMetric"] {
            background: #FFFFFF; border: 1px solid #E2E8F0; border-radius: 10px;
            padding: 0.72rem 0.85rem; box-shadow: 0 1px 2px rgba(15, 23, 42, 0.03);
            height: 100%;
        }
        div[data-testid="stMetricLabel"] {
            font-size: 0.8rem; font-weight: 600; color: #475569;
            white-space: normal !important; overflow: visible !important;
        }
        div[data-testid="stMetricLabel"] p {
            white-space: normal !important; overflow: visible !important;
            text-overflow: unset !important; line-height: 1.25;
        }
        div[data-testid="stMetricValue"] {
            font-size: 1.32rem; font-weight: 700; color: #0F172A;
            white-space: normal !important; overflow: visible !important;
        }
        div[data-testid="stMetricValue"] > div {
            white-space: normal !important; overflow: visible !important;
            text-overflow: unset !important;
        }
        div[data-testid="stMetricDelta"] {
            font-size: 0.78rem; color: #475569 !important;
            white-space: normal !important; overflow: visible !important;
            margin-top: 0.2rem;
        }
        div[data-testid="stMetricDelta"] svg { display: none !important; }
        div[data-testid="stMetricDelta"] > div {
            white-space: normal !important; overflow: visible !important;
            text-overflow: unset !important; line-height: 1.3;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def active_palette() -> str:
    return ds.resolve_palette_key(st.session_state.get("palette", "colorblind"))


def png_bytes(arr: np.ndarray) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG")
    return buf.getvalue()


def show_fig(fig, **kw) -> None:
    import matplotlib.pyplot as plt

    st.pyplot(fig, **kw)
    plt.close(fig)


def fig_png(fig) -> bytes:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=150, bbox_inches="tight")
    return buf.getvalue()


# ------------------------------------------------------------------------------
# Resolution Guardrail Banner (Issue 2)
# ------------------------------------------------------------------------------


# Pixel size above which a typical 6-8 um nucleus is under ~3 px wide (cannot be counted) or
# under ~6 px wide (counted, but small and touching nuclei start to merge or vanish).
LOW_RES_UM_PER_PX = 2.2
REDUCED_RES_UM_PER_PX = 1.0


def resolution_level(smp: Sample, img_shape: tuple[int, ...] | None = None) -> str | None:
    """'low' when nuclei are too small to count, 'reduced' when counts are likely too low, else None.

    Calibrated images are judged by the analysed pixel size (after any downscaling). Uncalibrated
    images are judged by the typical detected nucleus: under ~7 px^2 (about 3 px across) is 'low',
    under ~28 px^2 (about 6 px across) is 'reduced'. A slide-overview note always means 'low'."""
    S = smp.summary
    if any("slide overview" in str(n).lower() for n in smp.notes):
        return "low"
    um = S.get("analysis_um_per_px", S.get("um_per_px"))
    cal = smp.calibrated and um is not None and np.isfinite(um) and float(um) > 0
    if cal:
        if float(um) > LOW_RES_UM_PER_PX:
            return "low"
        return "reduced" if float(um) > REDUCED_RES_UM_PER_PX else None
    ref = S.get("ref_nucleus_area_px2")
    if ref is not None and np.isfinite(ref) and int(S.get("n_objects", 0) or 0) > 0:
        if float(ref) < 7.0:
            return "low"
        if float(ref) < 28.0:
            return "reduced"
    return None


def is_low_resolution_overview(smp: Sample, img_shape: tuple[int, ...] | None = None) -> bool:
    """True when pixel scale makes individual nuclei < ~3 px wide (single-cell counts unreliable)."""
    return resolution_level(smp, img_shape) == "low"


def render_resolution_guardrail(smp: Sample, img_shape: tuple[int, ...] | None = None) -> bool:
    """Amber banner when nuclei are too small to count; a softer note when counts are likely low."""
    level = resolution_level(smp, img_shape)
    if level is None:
        return False
    down = smp.summary.get("downscale")
    shrunk = down is not None and np.isfinite(down) and float(down) > 1.05
    tip = (
        f" This region was shrunk {float(down):.1f}× to fit **Max Pixels per Region** — raise that setting "
        "(Advanced) to analyse closer to full resolution."
        if shrunk
        else ""
    )
    if level == "low":
        st.warning(
            "**Low-resolution overview detected** — individual nuclei are too small (< 3 px diameter) for "
            "accurate single-cell counting. Upload a 20×/40× high-resolution crop/tile or calibrated whole "
            "slide for accurate nuclear counts." + tip,
            icon=LEVEL_ICON["warn"],
        )
    else:
        st.info(
            "**Reduced resolution** — nuclei are only about 3–6 px wide here, so small or touching nuclei "
            "may be missed and counts are likely an underestimate." + tip,
            icon=":material/zoom_in:",
        )
    return True


# ------------------------------------------------------------------------------
# Local Run Persistence Bar (Issue 3)
# ------------------------------------------------------------------------------


def auto_save_run(samples: list[Sample], views: dict[str, Any], label: str, mode: str, palette: str) -> None:
    """Auto-save a finished run. Never raises: the outcome is queued and shown on the next render
    (the analysis code calls st.rerun right after, which would wipe a message shown now)."""
    try:
        rid = default_store().save_run(samples, views, label=label, mode=mode, palette=palette)
        st.session_state["save_notice"] = ("ok", f"Auto-saved **{label}** locally (`{rid}`).")
    except Exception as e:  # saving must never lose a finished analysis
        logging.getLogger(__name__).exception("Auto-save failed")
        st.session_state["save_notice"] = (
            "bad",
            f"Analysis finished, but auto-save failed ({type(e).__name__}: {e}). Use **Save Run Locally** to retry.",
        )


def show_save_notice() -> None:
    """Show (once) the queued auto-save outcome."""
    notice = st.session_state.pop("save_notice", None)
    if notice:
        level, msg = notice
        (st.success if level == "ok" else st.error)(msg, icon=LEVEL_ICON[level])


def render_save_run_bar(
    samples: list[Sample],
    views: dict[str, Any],
    mode: str,
    palette: str,
    scope: str,
) -> None:
    """Render an inline 'Save Run Locally' expander/form that persists the active run to SQLite + disk."""
    default_label = samples[0].image_name or samples[0].name
    if len(samples) > 1:
        default_label = f"{default_label} ({len(samples)} sections)"
    with st.expander("Save Run Locally (Persist Across Restarts)", expanded=False, icon=":material/save:"):
        c1, c2, c3 = st.columns([2.0, 2.2, 1.1])
        run_label = c1.text_input(
            "Run Label",
            value=default_label,
            placeholder="e.g., Mouse 4 — Alginate Hydrogel Day 14 H&E",
            key=widget_key(scope, "save_run_label"),
        )
        run_notes = c2.text_input(
            "Experimental Notes (optional)",
            value="",
            placeholder="Treatment group, timepoint, staining batch...",
            key=widget_key(scope, "save_run_notes"),
        )
        c3.markdown("<div style='height:1.75rem'></div>", unsafe_allow_html=True)
        if c3.button(
            "Save Run Locally",
            type="primary",
            width="stretch",
            icon=":material/bookmark_add:",
            key=widget_key(scope, "save_run_btn"),
        ):
            try:
                store = default_store()
                rid = store.save_run(
                    samples=samples,
                    views=views,
                    label=run_label or default_label,
                    notes=run_notes,
                    mode=mode,
                    palette=palette,
                )
                st.session_state["last_saved_run_id"] = rid
                st.success(
                    f"Saved **{run_label or default_label}** locally (`{rid}`). "
                    "Reload or compare anytime under **Saved Runs & Comparison**.",
                    icon=LEVEL_ICON["ok"],
                )
            except Exception as e:
                st.error(f"Could not save run locally: {type(e).__name__}: {e}")


# ------------------------------------------------------------------------------
# Phase 2: Slide Context Banner, Biomaterial FBR KPIs & Key Findings Summary
# ------------------------------------------------------------------------------


def context_banner(
    slide_name: str,
    stain: str,
    width_px: int,
    height_px: int,
    um_per_px: float | None,
    analysis_mode: str,
    n_sections: int,
) -> dict[str, str]:
    """Render the Slide Context Banner at the top of the main view and return metadata dict."""
    stain_txt = ds.stain_label(stain)
    dims_txt = f"{width_px:,} × {height_px:,} px"
    cal_txt = f"{um_per_px:.3f} µm/px" if not ds.is_missing(um_per_px) else "Uncalibrated (px)"
    mode_txt = ds.source_label(analysis_mode)
    sec_txt = f"{n_sections} section{'s' if n_sections != 1 else ''}"

    st.markdown(
        f"""
        <div class="wh-context-banner">
            <span class="wh-context-item"><span class="wh-context-key">Slide:</span> {html.escape(slide_name)}</span>
            <span class="wh-context-pill">{html.escape(stain_txt)}</span>
            <span class="wh-context-item"><span class="wh-context-key">Dimensions:</span> {html.escape(dims_txt)}</span>
            <span class="wh-context-item"><span class="wh-context-key">Calibration:</span> {html.escape(cal_txt)}</span>
            <span class="wh-context-item"><span class="wh-context-key">Classifier:</span> {html.escape(mode_txt)}</span>
            <span class="wh-context-item"><span class="wh-context-key">Detected:</span> {html.escape(sec_txt)}</span>
        </div>
        """,
        unsafe_allow_html=True,
    )
    return {
        "Slide": slide_name,
        "Stain": stain_txt,
        "Dimensions": dims_txt,
        "Calibration": cal_txt,
        "Classifier": mode_txt,
        "Detected Tissue": sec_txt,
    }


def compute_fbr_kpis(smp: Sample) -> list[dict[str, str]]:
    """Compute the 5 executive Biomaterial Foreign-Body Response KPI cards with strict units."""
    S = smp.summary
    cal = smp.calibrated
    u = "µm" if cal else "px"
    dens_u = "nuclei/mm²" if cal else "nuclei/Mpx²"

    # 1. Total Tissue Area (mm²) + Hydrogel Matrix %
    t_key = "tissue_area_um2" if cal else "tissue_area_px2"
    tissue_area = ds.format_area_mm2(S.get(t_key), calibrated=cal)
    mat_pct = S.get("matrix_area_pct_of_tissue")
    mat_sub = f"Hydrogel: {mat_pct:.1f}% of tissue" if not ds.is_missing(mat_pct) else "No hydrogel detected"

    # 2. Fibrotic Capsule Thickness (µm) — Median with IQR
    cap_med = S.get(f"capsule_thickness_median_{u.replace('µ', 'u')}")
    cap_q25 = S.get(f"capsule_thickness_q25_{u.replace('µ', 'u')}")
    cap_q75 = S.get(f"capsule_thickness_q75_{u.replace('µ', 'u')}")
    if not ds.is_missing(cap_med) and float(cap_med) > 0:
        cap_val = ds.format_distance(cap_med, u)
        if not ds.is_missing(cap_q25) and not ds.is_missing(cap_q75):
            cap_sub = f"IQR: {float(cap_q25):.1f}–{float(cap_q75):.1f} {u}"
        else:
            cap_sub = "Collagen capsule rim"
    else:
        cap_val = "N/A"
        cap_sub = "No capsule detected"

    # 3. Total Nuclei Detected (n) + overall density
    n_whole = int(S.get("n_whole_nuclei", 0) or 0)
    n_frag = int(S.get("n_fragments", 0) or 0)
    dens_key = "nuclei_per_mm2" if cal else "nuclei_per_Mpx2"
    overall_dens = ds.format_density(S.get(dens_key), calibrated=cal)
    nuc_sub = overall_dens if not n_frag else f"{overall_dens} · {n_frag:,} frag"

    # 4. Intact Nuclear Fraction (%) + stressed/damaged %
    intact_pct = S.get("intact_nuclei_pct")
    if ds.is_missing(intact_pct) and n_whole > 0:
        intact_pct = 100.0 * float(S.get("n_intact", 0) or 0) / n_whole
    n_intact = int(S.get("n_intact", 0) or 0)
    n_pyk = int(S.get("n_pyknotic", 0) or 0)
    n_pale = int(S.get("n_pale", 0) or 0)
    total_obj = n_whole + n_frag
    stressed_pct = 100.0 * (n_pyk + n_pale + n_frag) / total_obj if total_obj > 0 else float("nan")
    intact_val = ds.format_pct(intact_pct) if not ds.is_missing(intact_pct) else ds.MISSING
    intact_sub = (
        f"n = {n_intact:,} · {stressed_pct:.1f}% stressed" if not ds.is_missing(stressed_pct) else "No whole nuclei"
    )

    # 5. Matrix Infiltration Density (nuclei/mm²) vs Native Host Tissue
    mat_d_key = "matrix_nuclei_per_mm2" if cal else "matrix_nuclei_per_Mpx2"
    host_d_key = "host_nuclei_per_mm2" if cal else "host_nuclei_per_Mpx2"
    mat_dens = S.get(mat_d_key)
    host_dens = S.get(host_d_key)
    short_d_u = "/mm²" if cal else "/Mpx²"
    mat_dens_val = f"{int(round(float(mat_dens))):,} {short_d_u}" if not ds.is_missing(mat_dens) else ds.MISSING
    host_sub = (
        f"Host Tissue: {int(round(float(host_dens))):,} {short_d_u}"
        if not ds.is_missing(host_dens)
        else f"Measured in {dens_u}"
    )

    return [
        {
            "label": "Total Tissue Area",
            "value": tissue_area,
            "sub": mat_sub,
            "help": (
                "Stained tissue area excluding Slide Background. "
                "Sub-label shows the Hydrogel Matrix share of analyzed tissue."
            ),
        },
        {
            "label": "Capsule Thickness",
            "value": cap_val,
            "sub": cap_sub,
            "help": (
                "Median local thickness of the collagen-rich Fibrotic Capsule touching the Hydrogel Matrix "
                "perimeter, with interquartile range (Q1–Q3). Requires Masson's Trichrome stain."
            ),
        },
        {
            "label": "Total Nuclei Detected",
            "value": f"{n_whole:,}" if n_whole > 0 else "0",
            "sub": nuc_sub,
            "help": (
                "Count of whole nuclei (Intact + Pyknotic + Karyolytic) across analyzed tissue, "
                "with overall nuclear density and Nuclear Fragments noted."
            ),
        },
        {
            "label": "Intact Nuclei",
            "value": intact_val,
            "sub": intact_sub,
            "help": (
                "Percentage of whole nuclei classified as viable Intact Nuclei. "
                "Stressed/damaged share includes Pyknotic, Karyolytic (Pale), and Nuclear Fragments."
            ),
        },
        {
            "label": "Matrix Density",
            "value": mat_dens_val,
            "sub": host_sub,
            "help": (
                "Whole-nuclear cellular density (nuclei/mm²) specifically inside the Hydrogel Matrix construct, "
                "compared against surrounding Native Host Tissue density."
            ),
        },
    ]


def render_fbr_kpis(smp: Sample) -> list[dict[str, str]]:
    """Render the 5 executive KPI cards with help tooltips and clean sub-labels."""
    items = compute_fbr_kpis(smp)
    cols = st.columns(5)
    for col, item in zip(cols, items, strict=True):
        col.metric(
            label=item["label"],
            value=item["value"],
            delta=item["sub"],
            delta_color="off",
            help=item["help"],
        )
    return items


def generate_key_findings(smp: Sample) -> list[str]:
    """Generate 3 strictly quantitative plain-language biological takeaways grounded in computed numbers."""
    S = smp.summary
    cal = smp.calibrated
    u = "µm" if cal else "px"
    u_key = "um" if cal else "px"
    stain = str(S.get("stain", "he"))

    t_area = ds.format_area_mm2(S.get(f"tissue_area_{u_key}2"), calibrated=cal)
    mat_pct = S.get("matrix_area_pct_of_tissue")
    cap_med = S.get(f"capsule_thickness_median_{u_key}")
    cap_q25 = S.get(f"capsule_thickness_q25_{u_key}")
    cap_q75 = S.get(f"capsule_thickness_q75_{u_key}")
    cap_cov = S.get("capsule_coverage_pct")

    if not ds.is_missing(cap_med) and float(cap_med) > 0:
        iqr_txt = (
            f" (IQR: {float(cap_q25):.1f}–{float(cap_q75):.1f} {u})"
            if not ds.is_missing(cap_q25) and not ds.is_missing(cap_q75)
            else ""
        )
        cov_txt = (
            f" covering <b>{float(cap_cov):.1f}%</b> of the implant perimeter" if not ds.is_missing(cap_cov) else ""
        )
        b1 = (
            f"<b>Fibrotic Encapsulation:</b> Collagen-rich Fibrotic Capsule measured a median thickness of "
            f"<b>{float(cap_med):.1f} {u}</b>{iqr_txt}{cov_txt}; Hydrogel Matrix spans "
            f"<b>{ds.format_pct(mat_pct)}</b> of the {t_area} tissue area."
        )
    elif stain == "he":
        b1 = (
            f"<b>Tissue &amp; Construct Footprint:</b> Analyzed <b>{t_area}</b> of tissue (Slide Background excluded), "
            f"with Hydrogel Matrix occupying <b>{ds.format_pct(mat_pct)}</b>. "
            "Fibrotic Capsule thickness is N/A on H&amp;E (requires Masson's Trichrome)."
        )
    else:
        b1 = (
            f"<b>Tissue &amp; Encapsulation:</b> Analyzed <b>{t_area}</b> of tissue with Hydrogel Matrix occupying "
            f"<b>{ds.format_pct(mat_pct)}</b>; no contiguous Fibrotic Capsule rim was detected at the implant boundary."
        )

    n_in = int(S.get("n_whole_inside_matrix", 0) or 0)
    infil_pct = S.get("infiltration_pct_cells_inside")
    depth_med = S.get(f"infiltration_depth_median_{u_key}")
    depth_p90 = S.get(f"infiltration_depth_p90_{u_key}")
    mat_d = S.get(f"matrix_nuclei_per_{'mm2' if cal else 'Mpx2'}")
    host_d = S.get(f"host_nuclei_per_{'mm2' if cal else 'Mpx2'}")

    if n_in > 0 and not ds.is_missing(infil_pct):
        ratio_txt = ""
        if not ds.is_missing(mat_d) and not ds.is_missing(host_d) and float(host_d) > 0:
            ratio = float(mat_d) / float(host_d)
            ratio_txt = (
                f" ({ds.format_density(mat_d, cal)} inside Hydrogel Matrix vs. "
                f"{ds.format_density(host_d, cal)} in Native Host Tissue; {ratio:.2f}× ratio)"
            )
        depth_txt = (
            f", reaching a median depth of <b>{ds.format_distance(depth_med, u)}</b> "
            f"(90th percentile: {ds.format_distance(depth_p90, u)})"
            if not ds.is_missing(depth_med)
            else ""
        )
        b2 = (
            f"<b>Hydrogel Infiltration:</b> <b>{float(infil_pct):.1f}%</b> of whole nuclei (n = {n_in:,}) "
            f"infiltrated inside the Hydrogel Matrix{depth_txt}{ratio_txt}."
        )
    else:
        b2 = (
            "<b>Hydrogel Infiltration:</b> No whole nuclei were detected inside a segmented Hydrogel Matrix boundary "
            "in this region."
        )

    n_whole = int(S.get("n_whole_nuclei", 0) or 0)
    n_intact = int(S.get("n_intact", 0) or 0)
    n_pyk = int(S.get("n_pyknotic", 0) or 0)
    n_pale = int(S.get("n_pale", 0) or 0)
    n_frag = int(S.get("n_fragments", 0) or 0)
    if n_whole > 0:
        intact_pct = 100.0 * n_intact / n_whole
        pyk_pct = 100.0 * n_pyk / n_whole
        pale_pct = 100.0 * n_pale / n_whole
        frag_100 = 100.0 * n_frag / n_whole
        b3 = (
            f"<b>Nuclear Viability &amp; Stress Profile:</b> Across <b>n = {n_whole:,}</b> whole nuclei, "
            f"<b>{intact_pct:.1f}%</b> (n = {n_intact:,}) were Intact Nuclei, "
            f"<b>{pyk_pct:.1f}%</b> (n = {n_pyk:,}) Pyknotic Nuclei, and "
            f"<b>{pale_pct:.1f}%</b> (n = {n_pale:,}) Karyolytic (Pale) Nuclei, alongside "
            f"<b>{n_frag:,}</b> Nuclear Fragments ({frag_100:.1f} per 100 whole nuclei)."
        )
    else:
        b3 = "<b>Nuclear Viability &amp; Stress Profile:</b> No whole nuclei were detected in this tissue section."

    return [b1, b2, b3]


def render_key_findings(smp: Sample) -> list[str]:
    findings = generate_key_findings(smp)
    bullets = "".join(f"<li>{b}</li>" for b in findings)
    st.markdown(
        f"""
        <div class="wh-findings">
            <div class="wh-findings-title">Key Biological Findings</div>
            <ul>{bullets}</ul>
        </div>
        """,
        unsafe_allow_html=True,
    )
    return findings


def render_legend(
    palette: str = "colorblind",
    show_regions: bool = True,
    show_nuclei: bool = True,
    has_capsule: bool = True,
    show_tiles: bool = False,
) -> None:
    """Render a persistent, colorblind-matched visual legend with biological definitions."""
    parts = []
    if show_regions:
        reg_keys = ["host_tissue", "matrix"] + (["capsule"] if has_capsule else [])
        items = "".join(
            f"<span class='wh-legend-item' title='{html.escape(ds.region_definition(k))}'>"
            f"<span class='wh-swatch' style='background:{ds.region_hex(k, palette)}'></span>"
            f"<b>{html.escape(ds.region_label(k))}</b></span>"
            for k in reg_keys
        )
        if show_tiles:
            items += (
                "<span class='wh-legend-item' title='Sampled high-resolution analysis tiles'>"
                "<span class='wh-swatch' style='background:transparent;border:2px solid #475569'></span>"
                "<b>Analyzed Tile</b></span>"
            )
        parts.append(
            "<div class='wh-legend-heading'>Tissue Regions (hover for definition)</div>"
            f"<div class='wh-legend-grid'>{items}</div>"
        )

    if show_nuclei:
        items = "".join(
            f"<span class='wh-legend-item' title='{html.escape(ds.state_definition(k))}'>"
            f"<span class='wh-swatch round' style='background:{ds.state_hex(k, palette)}'></span>"
            f"<b>{html.escape(ds.state_label(k))}</b></span>"
            for k in ds.NUCLEAR_STATE_ORDER
        )
        margin_top = " style='margin-top:0.55rem'" if parts else ""
        parts.append(
            f"<div class='wh-legend-heading'{margin_top}>Nuclear States (hover for definition)</div>"
            f"<div class='wh-legend-grid'>{items}</div>"
        )

    if parts:
        st.markdown(f"<div class='wh-legend-box'>{''.join(parts)}</div>", unsafe_allow_html=True)


def render_qc_zoom_panel(result_or_section, smp: Sample, palette: str, scope: str) -> None:
    """Render the Nucleus Detection QC Zoom panel for rapid visual verification of nuclear counts."""
    n_whole = int(smp.summary.get("n_whole_nuclei", 0) or 0)
    n_obj = int(smp.summary.get("n_objects", 0) or 0)
    with st.expander(
        f"Nucleus Detection QC Zoom — Live Count Verification (n = {n_whole:,} whole · {n_obj:,} total)",
        expanded=True,
        icon=":material/center_focus_strong:",
    ):
        qc_img, n_crop, fov_um = viz.qc_zoom_crop(result_or_section, palette=palette)
        c_img, c_info = st.columns([1.35, 1.0])
        fov_txt = f"{fov_um:.0f} µm FOV" if fov_um is not None else "High-magnification crop"
        c_img.image(
            qc_img,
            caption=f"Densest Tissue Region ({fov_txt}) — Outlines + Centroid Markers",
            width="stretch",
        )
        with c_info:
            st.metric(
                "Detected Objects in QC Crop",
                f"{n_crop:,}",
                delta=f"of {n_obj:,} across section",
                delta_color="off",
            )
            st.markdown(
                "**How to verify detection quality:**\n"
                "- Each counted nucleus is marked with a crisp white-haloed centroid dot colored by "
                "**Nuclear State**.\n"
                "- Clustered/touching nuclei are split via distance-transform `peak_local_max` watershed.\n"
                "- If faint nuclei are missed or background speckles are counted, adjust the **Detection Sensitivity** "
                "slider in the sidebar and re-run."
            )
            st.download_button(
                "Download QC Crop (PNG)",
                png_bytes(qc_img),
                f"{smp.name.replace(' ', '_')}_qc_zoom.png",
                "image/png",
                key=widget_key(scope, "dl_qc_crop"),
            )


# ------------------------------------------------------------------------------
# Cross-Sample Overview & Downloadable Analysis Bundle
# ------------------------------------------------------------------------------


def overview(samples: list[Sample], scope: str = "overview") -> None:
    """Cross-sample summary table with formatted progress bars and clean headers."""
    if len(samples) <= 1:
        return
    st.subheader("All Sections at a Glance")
    qc = {s.name: report.qc_checks(s) for s in samples}
    worst = {
        n: ("bad" if any(lv == "bad" for lv, _ in q) else "warn" if any(lv == "warn" for lv, _ in q) else "ok")
        for n, q in qc.items()
    }
    n_bad = sum(v == "bad" for v in worst.values())
    if n_bad:
        st.error(
            f"{n_bad} section(s) flagged a critical quality issue (see Quality Checks inside each section tab).",
            icon=LEVEL_ICON["bad"],
        )

    rows = []
    for smp in samples:
        S = smp.summary
        cal = smp.calibrated
        u_key = "um" if cal else "px"
        u_disp = "µm" if cal else "px"
        d_key = "per_mm2" if cal else "per_Mpx2"
        d_disp = "nuclei/mm²" if cal else "nuclei/Mpx²"
        rows.append(
            {
                "Section": smp.name,
                "Quality": {"ok": "Pass", "warn": "Review", "bad": "Flagged"}[worst[smp.name]],
                f"Tissue Area ({'mm²' if cal else 'Mpx²'})": (
                    float(S[f"tissue_area_{u_key}2"]) / 1e6
                    if not ds.is_missing(S.get(f"tissue_area_{u_key}2"))
                    else np.nan
                ),
                "Hydrogel Matrix (%)": S.get("matrix_area_pct_of_tissue", np.nan),
                f"Capsule Thickness ({u_disp})": S.get(f"capsule_thickness_median_{u_key}", np.nan),
                "Whole Nuclei (n)": int(S.get("n_whole_nuclei", 0) or 0),
                f"Overall Density ({d_disp})": S.get(f"nuclei_{d_key}", np.nan),
                "Intact Nuclei (%)": S.get("intact_nuclei_pct", np.nan),
                "Pyknotic Nuclei (%)": S.get("pyknosis_index_pct", np.nan),
                "Infiltration (%)": S.get("infiltration_pct_cells_inside", np.nan),
            }
        )
    df = pd.DataFrame(rows)
    cal = samples[0].calibrated
    u_disp = "µm" if cal else "px"
    d_disp = "nuclei/mm²" if cal else "nuclei/Mpx²"
    cfg = {
        "Section": st.column_config.TextColumn("Section", width="medium"),
        "Quality": st.column_config.TextColumn("Quality", width="small"),
        f"Tissue Area ({'mm²' if cal else 'Mpx²'})": st.column_config.NumberColumn(format="%.2f"),
        "Hydrogel Matrix (%)": st.column_config.ProgressColumn(min_value=0, max_value=100, format="%.1f%%"),
        f"Capsule Thickness ({u_disp})": st.column_config.NumberColumn(format="%.1f"),
        "Whole Nuclei (n)": st.column_config.NumberColumn(format="%d"),
        f"Overall Density ({d_disp})": st.column_config.NumberColumn(format="%.0f"),
        "Intact Nuclei (%)": st.column_config.ProgressColumn(min_value=0, max_value=100, format="%.1f%%"),
        "Pyknotic Nuclei (%)": st.column_config.ProgressColumn(min_value=0, max_value=100, format="%.1f%%"),
        "Infiltration (%)": st.column_config.ProgressColumn(min_value=0, max_value=100, format="%.1f%%"),
    }
    st.dataframe(df, column_config=cfg, hide_index=True, width="stretch", key=widget_key(scope, "overview_df"))


def downloads(
    samples: list[Sample],
    images: dict[str, bytes],
    key: str,
    primary_obj: Any = None,
    html_report_bytes: bytes | None = None,
    palette: str = "colorblind",
) -> None:
    """Clean 1-click publication export bundle: Summary CSV, QuPath TSV & GeoJSON, HTML Report, Excel, Images."""
    with st.expander("Export Publication-Ready Analysis Bundle", expanded=False, icon=":material/download:"):
        c1, c2, c3 = st.columns(3)
        c1.download_button(
            "Summary Metrics (CSV)",
            exports.summary_metrics_csv(samples),
            "summary_metrics.csv",
            "text/csv",
            type="primary",
            key=widget_key(key, "sum_csv"),
            width="stretch",
            help="Clean publication-ready summary table with explicit units and human-readable headers.",
        )
        tsv_data = exports.detections_tsv(samples)
        c2.download_button(
            "Nuclear Detections (QuPath TSV)",
            tsv_data,
            "detection_measurements.tsv",
            "text/tab-separated-values",
            disabled=not tsv_data,
            key=widget_key(key, "det_tsv"),
            width="stretch",
            help="QuPath-compatible per-nucleus measurements TSV with micron coordinates and canonical labels.",
        )
        geo_data = exports.annotations_geojson(primary_obj, palette=palette) if primary_obj is not None else b""
        c3.download_button(
            "Annotations & Detections (GeoJSON)",
            geo_data,
            "annotations.geojson",
            "application/geo+json",
            disabled=not geo_data,
            key=widget_key(key, "geo_json"),
            width="stretch",
            help="QuPath-compatible GeoJSON containing Hydrogel Matrix, Fibrotic Capsule, and nuclear features.",
        )

        c4, c5, c6 = st.columns(3)
        c4.download_button(
            "Self-Contained Slide Report (HTML)",
            html_report_bytes or b"",
            "weaver_histo_report.html",
            "text/html",
            disabled=not html_report_bytes,
            key=widget_key(key, "html_rep"),
            width="stretch",
            help="Standalone HTML report with KPI cards, Key Findings, calibrated overlay, and charts.",
        )
        c5.download_button(
            "Multi-Sheet Workbook (Excel)",
            report.write_excel(samples),
            "weaver_histo_report.xlsx",
            "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            key=widget_key(key, "excel_wb"),
            width="stretch",
            help="Full workbook: Key Results, Quality Checks, All Metrics, Nuclear States, and Definitions.",
        )
        zbuf = io.BytesIO()
        with zipfile.ZipFile(zbuf, "w", zipfile.ZIP_DEFLATED) as z:
            for name, data in images.items():
                z.writestr(name, data)
        c6.download_button(
            "Calibrated Overlays (ZIP)",
            zbuf.getvalue(),
            "annotated_overlays.zip",
            "application/zip",
            key=widget_key(key, "zip_imgs"),
            disabled=not images,
            width="stretch",
            help="PNG images with calibrated physical scale bars.",
        )


# ------------------------------------------------------------------------------
# Quality Checks, Formatted Tables & Interactive Per-Sample Widgets
# ------------------------------------------------------------------------------


def quality(smp: Sample) -> None:
    checks = report.qc_checks(smp)
    worst = "bad" if any(lv == "bad" for lv, _ in checks) else "warn" if any(lv == "warn" for lv, _ in checks) else "ok"
    title = {
        "ok": "Quality Checks — All Passed",
        "warn": "Quality Checks — Notes to Review",
        "bad": "Quality Checks — Critical Resolution / Detection Warning",
    }[worst]
    with st.expander(title, expanded=worst == "bad", icon=LEVEL_ICON[worst]):
        for lv, msg in checks:
            {"ok": st.success, "warn": st.warning, "bad": st.error}[lv](msg, icon=LEVEL_ICON[lv])
        for n in smp.notes:
            if not any(n == m for _, m in checks):
                st.caption(n)


def grouped_metrics(smp: Sample, scope: str = "metrics") -> None:
    """Display all metrics cleanly grouped with em-dash for missing values and zero raw snake_case."""
    for g_idx, (group, df) in enumerate(report.grouped_table(smp.summary).items()):
        clean = df.copy()
        clean["Value"] = clean["Value"].map(lambda v: ds.format_value(v) if str(v).strip() != "" else ds.MISSING)
        clean["Unit"] = clean["Unit"].map(lambda v: v if str(v).strip() != "" else ds.MISSING)
        with st.expander(
            group, expanded=group in ("Nuclear state, whole section", "Infiltration", "Collagen and capsule")
        ):
            st.dataframe(
                clean,
                hide_index=True,
                width="stretch",
                key=widget_key(scope, f"grp_{g_idx}"),
                column_config={
                    "Metric": st.column_config.TextColumn("Metric", width="medium"),
                    "Value": st.column_config.TextColumn("Value", width="small"),
                    "Unit": st.column_config.TextColumn("Unit", width="small"),
                    "What it means": st.column_config.TextColumn("Biological Definition", width="large"),
                },
            )


def state_summary_table(cells: pd.DataFrame, scope: str = "states") -> None:
    """Clean per-zone nuclear state counts & shares using canonical human-readable class labels."""
    if cells is None or cells.empty or "state" not in cells.columns:
        st.caption("No nuclei detected.")
        return

    zone_col = "zone" if "zone" in cells.columns else ("region" if "region" in cells.columns else None)
    zones: list[tuple[str, pd.DataFrame]] = [("All Analyzed Tissue", cells)]
    if zone_col and (cells[zone_col] != "no_matrix").any():
        norm_z = cells[zone_col].map(lambda z: ds.ZONE_ALIASES.get(str(z), str(z)))
        for z_key in ds.ANATOMICAL_ZONE_ORDER:
            sub = cells[norm_z == z_key]
            if len(sub):
                zones.append((ds.region_label(z_key), sub))

    rows = []
    for st_key in ds.NUCLEAR_STATE_ORDER:
        row: dict[str, Any] = {
            "Nuclear State": ds.state_label(st_key),
            "Biological Meaning": ds.state_definition(st_key),
        }
        for z_name, sub in zones:
            n = int((sub["state"] == st_key).sum())
            whole = int((sub["state"] != "fragment").sum())
            if st_key == "fragment":
                share = f"{100.0 * n / whole:.1f} / 100 whole" if whole > 0 else ds.MISSING
            else:
                share = f"{100.0 * n / whole:.1f}%" if whole > 0 else ds.MISSING
            row[f"{z_name} (n)"] = f"{n:,}"
            row[f"{z_name} (%)"] = share
        rows.append(row)

    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch", key=widget_key(scope, "state_summary_df"))
    st.caption(
        "Percentages for Intact, Pyknotic, and Karyolytic (Pale) nuclei use whole nuclei as denominator; "
        "Nuclear Fragments are reported per 100 whole nuclei."
    )


def formatted_profile_table(prof: pd.DataFrame, calibrated: bool = True, scope: str = "profile") -> None:
    """Display the spatial distance profile table with clean column names and units."""
    if prof is None or prof.empty:
        return
    u = "µm" if calibrated else "px"
    a_u = "mm²" if calibrated else "Mpx²"
    d_u = "nuclei/mm²" if calibrated else "nuclei/Mpx²"
    dens_col = next((c for c in prof.columns if c.startswith("density_")), None)
    area_col = next((c for c in prof.columns if c.startswith("tissue_area_")), None)

    out = pd.DataFrame(
        {
            f"Distance Band ({u})": [f"{a:g} to {b:g}" for a, b in zip(prof["from"], prof["to"], strict=True)],
            "Compartment": [
                ds.region_label("matrix") if hi <= 0 else "Peri-Implant / Native Host Tissue" for hi in prof["to"]
            ],
            "Whole Nuclei (n)": prof["n_nuclei"].astype(int),
            f"Band Area ({a_u})": prof[area_col] if area_col else np.nan,
            f"Nuclear Density ({d_u})": prof[dens_col] if dens_col else np.nan,
            "Intact Nuclei (%)": prof["intact_pct"] if "intact_pct" in prof.columns else np.nan,
            "Pyknotic Nuclei (%)": prof["pyknosis_index_pct"] if "pyknosis_index_pct" in prof.columns else np.nan,
        }
    )
    st.dataframe(
        out,
        hide_index=True,
        width="stretch",
        key=widget_key(scope, "profile_band_df"),
        column_config={
            "Whole Nuclei (n)": st.column_config.NumberColumn(format="%d"),
            f"Band Area ({a_u})": st.column_config.NumberColumn(format="%.4f"),
            f"Nuclear Density ({d_u})": st.column_config.NumberColumn(format="%.0f"),
            "Intact Nuclei (%)": st.column_config.ProgressColumn(min_value=0, max_value=100, format="%.1f%%"),
            "Pyknotic Nuclei (%)": st.column_config.ProgressColumn(min_value=0, max_value=100, format="%.1f%%"),
        },
    )


def filterable_cells_table(
    cells: pd.DataFrame,
    calibrated: bool = True,
    stain: str = "he",
    key: str = "cells",
) -> None:
    """Searchable, filterable per-nucleus measurement table with clean headers, progress bars, and CSV/TSV export."""
    if cells is None or cells.empty:
        st.info("No individual nuclei were detected in this tissue region.")
        return

    disp_df, specs = ds.format_cell_table(cells, calibrated=calibrated, stain=stain)

    f1, f2, f3 = st.columns([2, 2, 1.5])
    state_opts = (
        sorted(disp_df["Nuclear State"].dropna().unique().tolist()) if "Nuclear State" in disp_df.columns else []
    )
    sel_states = f1.multiselect(
        "Filter by Nuclear State",
        options=state_opts,
        default=state_opts,
        key=widget_key(key, "flt_st"),
    )
    zone_col = (
        "Anatomical Zone"
        if "Anatomical Zone" in disp_df.columns
        else ("Implant Region" if "Implant Region" in disp_df.columns else None)
    )
    sel_zones = None
    if zone_col:
        zone_opts = sorted(disp_df[zone_col].dropna().unique().tolist())
        sel_zones = f2.multiselect(
            "Filter by Anatomical Zone",
            options=zone_opts,
            default=zone_opts,
            key=widget_key(key, "flt_zn"),
        )

    filtered = disp_df
    if sel_states and "Nuclear State" in filtered.columns:
        filtered = filtered[filtered["Nuclear State"].isin(sel_states)]
    if sel_zones is not None and zone_col:
        filtered = filtered[filtered[zone_col].isin(sel_zones)]

    f3.metric("Matching Objects", f"{len(filtered):,}", delta=f"of {len(disp_df):,} total", delta_color="off")

    col_cfg = {}
    for col_name, spec in specs.items():
        if col_name not in filtered.columns:
            continue
        if spec.kind == "text":
            col_cfg[col_name] = st.column_config.TextColumn(col_name, help=spec.help)
        elif spec.kind == "progress":
            max_v = 100.0 if "%" in col_name else 1.0
            fmt = "%.1f%%" if "%" in col_name else "%.2f"
            col_cfg[col_name] = st.column_config.ProgressColumn(
                col_name, help=spec.help, min_value=0.0, max_value=max_v, format=fmt
            )
        else:
            fmt = "%d" if spec.decimals == 0 else f"%.{spec.decimals}f"
            col_cfg[col_name] = st.column_config.NumberColumn(col_name, help=spec.help, format=fmt)

    st.dataframe(
        filtered,
        column_config=col_cfg,
        hide_index=True,
        width="stretch",
        height=420,
        key=widget_key(key, "cells_df"),
    )

    d1, d2, _ = st.columns([1.4, 1.9, 2.4])
    d1.download_button(
        "Download Filtered CSV",
        filtered.to_csv(index=False).encode("utf-8"),
        f"{key}_nuclei.csv",
        "text/csv",
        key=widget_key(key, "dl_csv"),
        width="stretch",
    )
    d2.download_button(
        "Download Filtered TSV (QuPath)",
        filtered.to_csv(sep="\t", index=False).encode("utf-8"),
        f"{key}_nuclei.tsv",
        "text/tab-separated-values",
        key=widget_key(key, "dl_tsv"),
        width="stretch",
    )


def density_panel(
    rgb: np.ndarray,
    density_fn,
    tissue: np.ndarray,
    unit_label: str,
    key: str,
    default_sigma: float,
    length_unit: str,
    um_per_px: float | None = None,
):
    """Interactive local nuclear density heatmap with calibrated scale bar and hotspot KPIs."""
    c1, c2, c3 = st.columns(3)
    opts = sorted({5, 10, 25, 50, 100, 200, round(default_sigma)})
    sigma = c1.select_slider(
        f"Smoothing Neighbourhood ({length_unit})",
        options=opts,
        value=round(default_sigma),
        key=widget_key(key, "dsig"),
        help="Gaussian kernel radius used for tissue-normalized local nuclear density.",
    )
    pct = c2.slider(
        "Highlight Densest Tissue Fraction",
        10,
        90,
        50,
        5,
        key=widget_key(key, "dpct"),
        format="%d%%",
        help="Tissue below this percentile remains neutral grey so cellular crowding hotspots stand out.",
    )
    show_from = 100 - pct
    opacity = c3.slider("Heatmap Opacity", 0.3, 1.0, 0.85, 0.05, key=widget_key(key, "dop"))
    dens = density_fn(sigma)
    fig = viz.density_figure(
        rgb,
        dens,
        tissue,
        unit_label,
        show_from_pct=show_from,
        opacity=opacity,
        um_per_px=um_per_px,
    )
    png = fig_png(fig)
    show_fig(fig)
    S = metrics.density_stats(dens, "x")
    a, b, c, d = st.columns(4)
    a.metric("Median Local Density", ds.format_int(S["local_density_median_x"]), delta=unit_label, delta_color="off")
    b.metric("90th Percentile Density", ds.format_int(S["local_density_p90_x"]), delta=unit_label, delta_color="off")
    c.metric("Peak Local Density", ds.format_int(S["local_density_max_x"]), delta=unit_label, delta_color="off")
    d.metric(
        "Hotspot Tissue Share",
        ds.format_pct(S["hotspot_area_pct_of_tissue"]),
        delta="≥ 2× median density",
        delta_color="off",
        help="Fraction of analyzed tissue with local nuclear density at least twice the slide median.",
    )
    return png


def magnifier(
    images: dict[str, np.ndarray],
    key: str,
    um_per_px=None,
    start=None,
    label="Click anywhere on the overview to inspect at high magnification",
):
    """Interactive click-to-zoom magnifier with calibrated physical scale bar."""
    first = next(iter(images.values()))
    H, W = first.shape[:2]
    ss = st.session_state
    ck = widget_key(key, "zc")
    if ck not in ss:
        ss[ck] = start if start is not None else (W / 2, H / 2)
    zc1, zc2 = st.columns([1, 2])
    zoom = zc1.select_slider("Magnification", options=[2, 3, 4, 6, 8, 12, 16], value=4, key=widget_key(key, "zm"))
    half = max(H, W) / (2 * zoom)
    base_name = zc1.radio("Click Target View", list(images), horizontal=True, key=widget_key(key, "zb"))
    if start is not None and zc1.button("Jump to Densest Hotspot", key=widget_key(key, "zj")):
        ss[ck] = start
    cx, cy = ss[ck]
    disp_w = min(560, W)
    f = W / disp_w
    shown = viz.zoom_box(images[base_name], cx, cy, half, width=max(2, int(2 * f)))
    shown = Image.fromarray(shown).resize((disp_w, max(1, int(H / f))))
    with zc2:
        try:
            from streamlit_image_coordinates import streamlit_image_coordinates

            st.caption(label)
            click = streamlit_image_coordinates(shown, key=widget_key(key, "zi"))
            tkey = widget_key(key, "zt")
            if click and click.get("unix_time") != ss.get(tkey):
                ss[tkey] = click.get("unix_time")
                sc = W / max(1, click.get("width", disp_w))
                ss[ck] = (click["x"] * sc, click["y"] * sc)
                st.rerun()
        except ImportError:
            st.image(shown)
            ss[ck] = (
                st.slider("Zoom Center X", 0, W - 1, int(cx), key=widget_key(key, "zx")),
                st.slider("Zoom Center Y", 0, H - 1, int(cy), key=widget_key(key, "zy")),
            )
    cols = st.columns(len(images))
    for col, (name, img) in zip(cols, images.items(), strict=True):
        col.image(viz.zoom_view(img, cx, cy, half, 720, um_per_px), caption=f"{name} ({zoom}×)", width="stretch")


# ------------------------------------------------------------------------------
# Model Performance Transparency Panel (Training Tabs)
# ------------------------------------------------------------------------------


def render_model_diagnostics(
    model: Any, model_title: str, palette: str = "colorblind", scope: str = "model_diag"
) -> None:
    """Render Labeled Confusion Matrix, per-class Precision/Recall/F1, and < 10 sample warnings."""
    if model is None or not getattr(model, "is_trained", False):
        return
    eval_dict = model.evaluation_metrics()
    if not eval_dict:
        return

    st.markdown(f"#### {model_title} — Performance & Data Balance Diagnostics")

    counts = eval_dict.get("class_counts", {})
    low_classes = eval_dict.get("low_sample_classes", [])
    if low_classes:
        names = ", ".join(f"**{ds.class_label(c)}** (n = {counts[c]:,})" for c in low_classes)
        st.warning(
            f"Data balance notice: {names} has fewer than 10 training examples. "
            "Add more varied examples of rare classes for reliable generalization.",
            icon=LEVEL_ICON["warn"],
        )

    c_left, c_right = st.columns([1.25, 1.0])
    with c_left:
        cm_fig = charts.confusion_matrix_chart(eval_dict, model_title=model_title, palette=palette)
        st.plotly_chart(cm_fig, width="stretch", key=widget_key(scope, "confusion_matrix_chart"))

    with c_right:
        per_cls = eval_dict.get("per_class", [])
        if per_cls:
            df = pd.DataFrame(
                [
                    {
                        "Class": ds.class_label(r["class"]),
                        "Precision": r["precision"] * 100.0,
                        "Recall": r["recall"] * 100.0,
                        "F1 Score": r["f1"] * 100.0,
                        "Samples (n)": r["support"],
                    }
                    for r in per_cls
                ]
            )
            st.markdown("**Per-Class Classification Metrics**")
            st.dataframe(
                df,
                hide_index=True,
                width="stretch",
                key=widget_key(scope, "per_class_df"),
                column_config={
                    "Class": st.column_config.TextColumn("Class"),
                    "Precision": st.column_config.ProgressColumn(min_value=0, max_value=100, format="%.1f%%"),
                    "Recall": st.column_config.ProgressColumn(min_value=0, max_value=100, format="%.1f%%"),
                    "F1 Score": st.column_config.ProgressColumn(min_value=0, max_value=100, format="%.1f%%"),
                    "Samples (n)": st.column_config.NumberColumn(format="%d"),
                },
            )

        if counts:
            st.markdown("**Training Sample Counts by Class**")
            cnt_df = pd.DataFrame(
                [
                    {
                        "Class": ds.class_label(k),
                        "Training Samples (n)": v,
                        "Balance Status": "Low (< 10)" if v < 10 else "Sufficient",
                    }
                    for k, v in counts.items()
                ]
            )
            st.dataframe(cnt_df, hide_index=True, width="stretch", key=widget_key(scope, "counts_df"))
