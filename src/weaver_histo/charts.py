"""Publication-grade interactive Plotly charts for the Weaver Lab Histology Analyzer.

Every figure pulls labels, units, biological definitions, colors, and marker shapes from
``weaver_histo.display_schema`` so raw snake_case variable names never appear anywhere.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from . import display_schema as ds

FONT_FAMILY = "Inter, -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif"


def _apply_pub_layout(
    fig: go.Figure,
    title: str,
    subtitle: str,
    height: int = 400,
    margin: dict | None = None,
    show_legend: bool = True,
) -> go.Figure:
    fig.update_layout(
        template="plotly_white",
        font=dict(family=FONT_FAMILY, size=12, color="#1E293B"),
        title=dict(
            text=f"<b>{title}</b><br><span style='font-size:12px;color:#64748B'>{subtitle}</span>",
            x=0.0,
            xanchor="left",
            y=0.94,
            yanchor="top",
            pad=dict(t=4, b=4),
            font=dict(size=15, color="#0F172A"),
        ),
        height=height,
        margin=margin or dict(l=64, r=28, t=106 if show_legend else 84, b=58),
        paper_bgcolor="white",
        plot_bgcolor="white",
        showlegend=show_legend,
        hoverlabel=dict(
            bgcolor="white",
            bordercolor="#CBD5E1",
            font=dict(family=FONT_FAMILY, size=12, color="#0F172A"),
        ),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.03,
            xanchor="left",
            x=0.0,
            font=dict(size=11.5),
            title_text="",
            bgcolor="rgba(255,255,255,0.0)",
        ),
    )
    return fig


def _empty_figure(title: str, subtitle: str, message: str, height: int = 340) -> go.Figure:
    fig = go.Figure()
    fig.add_annotation(
        text=message,
        xref="paper",
        yref="paper",
        x=0.5,
        y=0.5,
        showarrow=False,
        font=dict(size=13, color="#64748B"),
        align="center",
    )
    fig.update_xaxes(visible=False)
    fig.update_yaxes(visible=False)
    return _apply_pub_layout(fig, title, subtitle, height=height)


# ------------------------------------------------------------------------------
# Chart 1 — Tissue Composition Breakdown
# ------------------------------------------------------------------------------


def tissue_composition_chart(
    comp_df: pd.DataFrame,
    stain: str = "he",
    calibrated: bool = True,
    palette: str = "colorblind",
) -> go.Figure:
    """Horizontal bar + donut showing mm² and % of Native Host Tissue, Hydrogel Matrix, and Fibrotic Capsule."""
    area_col = "area_mm2" if calibrated else "area_Mpx2"
    area_unit = "mm²" if calibrated else "Mpx²"
    stain_str = ds.stain_label(stain)

    if comp_df is None or comp_df.empty:
        return _empty_figure(
            "Tissue Composition Breakdown",
            f"Stain: {stain_str} · Slide Background excluded",
            "No tissue compartments detected in this image.",
        )

    df = comp_df.copy()
    # Keep regions with >0 area (plus always keep Host Tissue & Hydrogel Matrix for context)
    df = df[(df["area_px"] > 0) | df["key"].isin(["host_tissue", "matrix"])].reset_index(drop=True)
    total_area = float(df[area_col].sum())
    labels = [ds.region_label(k) for k in df["key"]]
    colors = [ds.region_hex(k, palette) for k in df["key"]]
    defs = [ds.region_definition(k) for k in df["key"]]
    areas = df[area_col].to_numpy(float)
    pcts = df["pct_of_tissue"].to_numpy(float)

    subtitle = (
        f"Total Analyzed Tissue: {total_area:,.2f} {area_unit} · Stain: {stain_str} "
        "· Slide Background excluded from tissue % denominators"
    )

    fig = make_subplots(
        rows=1,
        cols=2,
        column_widths=[0.60, 0.40],
        specs=[[{"type": "xy"}, {"type": "domain"}]],
        horizontal_spacing=0.08,
    )

    bar_text = [f"{a:,.2f} {area_unit} ({p:.1f}%)" for a, p in zip(areas, pcts, strict=True)]
    fig.add_trace(
        go.Bar(
            y=labels,
            x=pcts,
            orientation="h",
            marker=dict(color=colors, line=dict(color="white", width=1)),
            text=bar_text,
            textposition="outside",
            cliponaxis=False,
            customdata=np.column_stack([areas, defs]),
            hovertemplate=(
                "<b>%{y}</b><br>"
                "Share of Tissue: <b>%{x:.1f}%</b><br>"
                f"Area: <b>%{{customdata[0]:.3f}} {area_unit}</b><br>"
                "<span style='color:#64748B'>%{customdata[1]}</span>"
                "<extra></extra>"
            ),
            showlegend=False,
        ),
        row=1,
        col=1,
    )

    fig.add_trace(
        go.Pie(
            labels=labels,
            values=areas,
            hole=0.56,
            marker=dict(colors=colors, line=dict(color="white", width=2)),
            textinfo="percent",
            textposition="inside",
            insidetextorientation="horizontal",
            customdata=defs,
            hovertemplate=(
                "<b>%{label}</b><br>"
                f"Area: <b>%{{value:.3f}} {area_unit}</b> (%{{percent}})<br>"
                "<span style='color:#64748B'>%{customdata}</span>"
                "<extra></extra>"
            ),
            sort=False,
        ),
        row=1,
        col=2,
    )

    fig.update_xaxes(
        title_text="Share of Analyzed Tissue (%)",
        range=[0, max(108.0, float(np.nanmax(pcts)) * 1.32) if len(pcts) else 100.0],
        gridcolor="#E2E8F0",
        zeroline=True,
        zerolinecolor="#CBD5E1",
        row=1,
        col=1,
    )
    fig.update_yaxes(autorange="reversed", row=1, col=1)
    fig.add_annotation(
        text=f"<b>{total_area:,.2f}</b><br><span style='font-size:11px;color:#64748B'>{area_unit}</span>",
        x=0.835,
        y=0.5,
        xref="paper",
        yref="paper",
        showarrow=False,
        font=dict(size=14, color="#0F172A"),
    )
    return _apply_pub_layout(
        fig,
        "Tissue Composition Breakdown",
        subtitle,
        height=370,
        margin=dict(l=148, r=28, t=88, b=54),
        show_legend=False,
    )


# ------------------------------------------------------------------------------
# Chart 2 — Nuclear State Distribution by Anatomical Zone
# ------------------------------------------------------------------------------


def nuclear_state_by_zone_chart(
    cells: pd.DataFrame,
    stain: str = "he",
    mode: str = "stacked_pct",
    palette: str = "colorblind",
) -> go.Figure:
    """Compare Intact, Pyknotic, Karyolytic (Pale), and Nuclear Fragments across anatomical zones."""
    stain_str = ds.stain_label(stain)
    if cells is None or cells.empty or "state" not in cells.columns:
        return _empty_figure(
            "Nuclear State Distribution by Anatomical Zone",
            f"n = 0 objects · Stain: {stain_str}",
            "No nuclei detected in this section.",
        )

    zone_col = "zone" if "zone" in cells.columns else ("region" if "region" in cells.columns else None)
    df = cells.copy()
    if zone_col is None or (df[zone_col] == "no_matrix").all():
        df["_zone"] = "all"
        zones = ["all"]
    else:
        df["_zone"] = df[zone_col].map(lambda z: ds.ZONE_ALIASES.get(str(z), str(z)))
        zones = [z for z in ds.ANATOMICAL_ZONE_ORDER if (df["_zone"] == z).any()]
        if not zones:
            zones = list(df["_zone"].unique())

    n_total = len(df)
    zone_labels = [f"{ds.region_label(z)}<br>(n = {int((df['_zone'] == z).sum()):,})" for z in zones]
    totals_per_zone = [max(1, int((df["_zone"] == z).sum())) for z in zones]

    fig = go.Figure()
    for state in ds.NUCLEAR_STATE_ORDER:
        counts = [int(((df["_zone"] == z) & (df["state"] == state)).sum()) for z in zones]
        pcts = [100.0 * c / t for c, t in zip(counts, totals_per_zone, strict=True)]
        y_vals = pcts if mode == "stacked_pct" else counts
        text_labels = [
            f"{p:.1f}%"
            if (mode == "stacked_pct" and p >= 5.5)
            else (f"{c:,}" if (mode != "stacked_pct" and c > 0) else "")
            for c, p in zip(counts, pcts, strict=True)
        ]
        fig.add_trace(
            go.Bar(
                name=ds.state_label(state),
                x=zone_labels,
                y=y_vals,
                marker=dict(color=ds.state_hex(state, palette), line=dict(color="white", width=1)),
                text=text_labels,
                textposition="inside" if mode == "stacked_pct" else "outside",
                insidetextanchor="middle",
                cliponaxis=False,
                customdata=np.column_stack([counts, pcts, [ds.state_definition(state)] * len(zones)]),
                hovertemplate=(
                    f"<b>{ds.state_label(state)}</b><br>"
                    "Zone: %{x}<br>"
                    "Count: <b>%{customdata[0]:,}</b> (%{customdata[1]:.1f}% of zone objects)<br>"
                    "<span style='color:#64748B'>%{customdata[2]}</span>"
                    "<extra></extra>"
                ),
            )
        )

    fig.update_layout(barmode="stack" if mode == "stacked_pct" else "group")
    if mode == "stacked_pct":
        fig.update_yaxes(title_text="Share of Detected Nuclear Objects (%)", range=[0, 102], gridcolor="#E2E8F0")
    else:
        fig.update_yaxes(title_text="Detected Nuclear Objects (n)", gridcolor="#E2E8F0")
    fig.update_xaxes(title_text="Anatomical Zone")

    subtitle = f"n = {n_total:,} nuclear objects · Stain: {stain_str}"
    return _apply_pub_layout(
        fig,
        "Nuclear State Distribution by Anatomical Zone",
        subtitle,
        height=430,
        margin=dict(l=64, r=28, t=108, b=64),
        show_legend=True,
    )


# ------------------------------------------------------------------------------
# Chart 3 — Spatial Foreign-Body Response Profile (Distance from Implant Wall)
# ------------------------------------------------------------------------------


def spatial_fbr_profile_chart(
    profile: pd.DataFrame | None,
    stain: str = "he",
    calibrated: bool = True,
    palette: str = "colorblind",
    capsule_width_um: float | None = None,
) -> go.Figure:
    """Line/ribbon plot of nuclear density and nuclear state fractions vs signed distance from implant wall."""
    u = "µm" if calibrated else "px"
    dens_unit = "nuclei/mm²" if calibrated else "nuclei/Mpx²"
    stain_str = ds.stain_label(stain)

    if profile is None or profile.empty:
        return _empty_figure(
            "Spatial Foreign-Body Response Profile",
            f"Stain: {stain_str}",
            "No hydrogel–host interface detected, so a spatial distance profile cannot be computed.",
        )

    dens_col = next((c for c in profile.columns if c.startswith("density_")), None)
    if dens_col is None:
        return _empty_figure(
            "Spatial Foreign-Body Response Profile",
            f"Stain: {stain_str}",
            "Spatial density column unavailable.",
        )

    df = profile.sort_values("from").reset_index(drop=True)
    mid = ((df["from"] + df["to"]) / 2.0).to_numpy(float)
    dens = df[dens_col].to_numpy(float)
    n_bin = df["n_nuclei"].to_numpy(int)
    n_total = int(n_bin.sum())
    area_col = next((c for c in df.columns if c.startswith("tissue_area_")), None)
    areas = df[area_col].to_numpy(float) if area_col else np.ones_like(dens)

    # Approximate Poisson standard error ribbon on binned nuclear density: sqrt(n) / area
    se = np.where((areas > 0) & (n_bin > 0), np.sqrt(np.maximum(n_bin, 0)) / np.maximum(areas, 1e-9), 0.0)
    upper = dens + se
    lower = np.maximum(0.0, dens - se)

    pal = ds.get_palette(palette)
    acc = pal["accents"]

    has_states = "intact_pct" in df.columns
    fig = make_subplots(
        rows=2 if has_states else 1,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.10,
        row_heights=[0.54, 0.46] if has_states else [1.0],
    )

    # Shaded biological zones across subplots
    x_min = float(df["from"].min())
    x_max = float(df["to"].max())
    cap_hi = min(x_max, float(capsule_width_um) if (capsule_width_um and capsule_width_um > 0) else 100.0)

    n_rows = 2 if has_states else 1
    for r in range(1, n_rows + 1):
        if x_min < 0:
            fig.add_vrect(
                x0=x_min,
                x1=0,
                fillcolor=acc["matrix_zone_bg"],
                line_width=0,
                layer="below",
                row=r,
                col=1,
            )
        if cap_hi > 0:
            fig.add_vrect(
                x0=0,
                x1=cap_hi,
                fillcolor=acc["capsule_zone_bg"],
                line_width=0,
                layer="below",
                row=r,
                col=1,
            )
        if x_max > cap_hi:
            fig.add_vrect(
                x0=cap_hi,
                x1=x_max,
                fillcolor=acc["host_zone_bg"],
                line_width=0,
                layer="below",
                row=r,
                col=1,
            )
        fig.add_vline(
            x=0,
            line_width=1.8,
            line_dash="dash",
            line_color=acc["interface_line"],
            row=r,
            col=1,
        )

    # Top panel: Density + Poisson ±1 SE ribbon
    fig.add_trace(
        go.Scatter(
            x=np.concatenate([mid, mid[::-1]]),
            y=np.concatenate([upper, lower[::-1]]),
            fill="toself",
            fillcolor=acc["density_ribbon"],
            line=dict(color="rgba(0,0,0,0)"),
            hoverinfo="skip",
            name="Density ±1 SE (Poisson)",
            showlegend=True,
        ),
        row=1,
        col=1,
    )
    band_labels = [f"{a:g} to {b:g} {u}" for a, b in zip(df["from"], df["to"], strict=True)]
    fig.add_trace(
        go.Scatter(
            x=mid,
            y=dens,
            mode="lines+markers",
            name=f"Nuclear Density ({dens_unit})",
            line=dict(color=acc["density_primary"], width=2.6),
            marker=dict(size=7, symbol="circle", color=acc["density_primary"], line=dict(color="white", width=1)),
            customdata=np.column_stack([band_labels, n_bin]),
            hovertemplate=(
                "<b>Band: %{customdata[0]}</b><br>"
                f"Density: <b>%{{y:,.0f}} {dens_unit}</b><br>"
                "Whole Nuclei: <b>n = %{customdata[1]:,}</b>"
                "<extra></extra>"
            ),
        ),
        row=1,
        col=1,
    )

    # Zone header annotations on top panel
    if x_min < 0:
        fig.add_annotation(
            x=x_min / 2,
            y=1.06,
            xref="x",
            yref="y domain",
            text="<b>Hydrogel Matrix</b> (< 0)",
            showarrow=False,
            font=dict(size=10.5, color=ds.region_hex("matrix", palette)),
        )
    if cap_hi > 0:
        fig.add_annotation(
            x=cap_hi / 2,
            y=1.06,
            xref="x",
            yref="y domain",
            text=f"<b>Peri-Implant / Capsule</b> (0–{cap_hi:.1f} {u})",
            showarrow=False,
            font=dict(size=10.5, color="#0284C7"),
        )
    if x_max > cap_hi + 15:
        fig.add_annotation(
            x=(cap_hi + x_max) / 2,
            y=1.06,
            xref="x",
            yref="y domain",
            text=f"<b>Native Host Tissue</b> (> {cap_hi:.1f} {u})",
            showarrow=False,
            font=dict(size=10.5, color=ds.region_hex("host_tissue", palette)),
        )

    # Bottom panel: Nuclear state fractions by distance
    if has_states:
        state_cols = [
            ("intact", "intact_pct", "n_intact"),
            ("pyknotic", "pyknosis_index_pct", "n_pyknotic"),
            ("pale", "pale_pct", "n_pale"),
        ]
        for st_key, pct_col, n_col in state_cols:
            if pct_col not in df.columns:
                continue
            vals = df[pct_col].to_numpy(float)
            cnts = df[n_col].to_numpy(int) if n_col in df.columns else np.zeros(len(df), int)
            fig.add_trace(
                go.Scatter(
                    x=mid,
                    y=vals,
                    mode="lines+markers",
                    name=f"{ds.state_label(st_key)} (%)",
                    line=dict(color=ds.state_hex(st_key, palette), width=2.2),
                    marker=dict(
                        size=7,
                        symbol=ds.state_marker(st_key),
                        color=ds.state_hex(st_key, palette),
                        line=dict(color="white", width=0.8),
                    ),
                    customdata=np.column_stack([band_labels, cnts, n_bin]),
                    hovertemplate=(
                        f"<b>{ds.state_label(st_key)}</b><br>"
                        "Band: %{customdata[0]}<br>"
                        "Fraction: <b>%{y:.1f}%</b> (n = %{customdata[1]:,} / %{customdata[2]:,})"
                        "<extra></extra>"
                    ),
                ),
                row=2,
                col=1,
            )

    fig.update_yaxes(title_text=f"Density ({dens_unit})", gridcolor="#E2E8F0", rangemode="tozero", row=1, col=1)
    if has_states:
        fig.update_yaxes(title_text="State Fraction (%)", range=[-3, 105], gridcolor="#E2E8F0", row=2, col=1)
        fig.update_xaxes(
            title_text=f"Signed Distance from Hydrogel–Host Interface ({u})",
            gridcolor="#F1F5F9",
            row=2,
            col=1,
        )
    else:
        fig.update_xaxes(
            title_text=f"Signed Distance from Hydrogel–Host Interface ({u})",
            gridcolor="#F1F5F9",
            row=1,
            col=1,
        )

    subtitle = (
        f"n = {n_total:,} whole nuclei within [{x_min:g}, {x_max:g}] {u} · Stain: {stain_str} · 0 {u} = Implant Wall"
    )
    return _apply_pub_layout(
        fig,
        "Spatial Foreign-Body Response Profile",
        subtitle,
        height=560 if has_states else 400,
        margin=dict(l=72, r=28, t=122, b=58),
        show_legend=True,
    )


# ------------------------------------------------------------------------------
# Chart 4 — Fibrotic Capsule Thickness Distribution
# ------------------------------------------------------------------------------


def capsule_thickness_chart(
    thickness_samples: np.ndarray | None,
    stain: str = "trichrome",
    calibrated: bool = True,
    palette: str = "colorblind",
    coverage_pct: float | None = None,
) -> go.Figure:
    """Violin + box + strip plot of fibrotic capsule thickness around the hydrogel perimeter."""
    u = "µm" if calibrated else "px"
    stain_str = ds.stain_label(stain)

    vals = np.asarray(thickness_samples, float) if thickness_samples is not None else np.array([], float)
    vals = vals[np.isfinite(vals) & (vals > 0)]

    if vals.size == 0:
        reason = (
            "H&E staining does not resolve collagen separately<br>"
            "from eosinophilic stroma. Load a Masson's Trichrome<br>"
            "slide to quantify Fibrotic Capsule thickness."
            if stain == "he"
            else "No contiguous collagen-rich Fibrotic Capsule rim<br>was detected contacting the Hydrogel Matrix."
        )
        return _empty_figure(
            "Fibrotic Capsule Thickness Distribution",
            f"Stain: {stain_str} · N/A — no capsule detected",
            reason,
            height=340,
        )

    med = float(np.median(vals))
    q25, q75 = float(np.percentile(vals, 25)), float(np.percentile(vals, 75))
    p90 = float(np.percentile(vals, 90))
    n_pts = int(vals.size)

    # Subsample display strip points cleanly if very dense, keeping exact stats on full array
    if vals.size > 400:
        rng = np.random.default_rng(42)
        disp = rng.choice(vals, 400, replace=False)
    else:
        disp = vals

    cap_hex = ds.region_hex("capsule", palette)
    fig = go.Figure()
    fig.add_trace(
        go.Violin(
            y=disp,
            x=["Fibrotic Capsule Perimeter"] * len(disp),
            name="Fibrotic Capsule",
            box_visible=True,
            meanline_visible=True,
            points="all",
            pointpos=-0.38,
            jitter=0.22,
            marker=dict(size=4.5, opacity=0.45, color=cap_hex, line=dict(width=0)),
            line=dict(color="#0369A1" if palette == "colorblind" else "#0077CC", width=1.8),
            fillcolor=cap_hex,
            opacity=0.65,
            hovertemplate=f"Local Thickness: <b>%{{y:.1f}} {u}</b><extra>Fibrotic Capsule</extra>",
            showlegend=False,
        )
    )

    cov_str = f"<br>Perimeter Coverage: <b>{coverage_pct:.1f}%</b>" if not ds.is_missing(coverage_pct) else ""
    fig.add_annotation(
        x=0.98,
        y=0.95,
        xref="paper",
        yref="paper",
        xanchor="right",
        yanchor="top",
        align="left",
        showarrow=False,
        bgcolor="rgba(248, 250, 252, 0.94)",
        bordercolor="#CBD5E1",
        borderwidth=1,
        borderpad=8,
        font=dict(size=11.5, color="#0F172A"),
        text=(
            f"<b>Median: {med:.1f} {u}</b><br>"
            f"IQR (Q1–Q3): {q25:.1f}–{q75:.1f} {u}<br>"
            f"90th Percentile: {p90:.1f} {u}"
            f"{cov_str}"
        ),
    )

    fig.update_yaxes(title_text=f"Capsule Thickness ({u})", rangemode="tozero", gridcolor="#E2E8F0")
    fig.update_xaxes(title_text="")

    subtitle = f"n = {n_pts:,} perimeter skeleton measurements · Stain: {stain_str}"
    return _apply_pub_layout(
        fig,
        "Fibrotic Capsule Thickness Distribution",
        subtitle,
        height=400,
        margin=dict(l=68, r=28, t=88, b=46),
        show_legend=False,
    )


# ------------------------------------------------------------------------------
# Chart 5 — Nuclear Morphology Scatter Explorer
# ------------------------------------------------------------------------------


def nuclear_morphology_scatter(
    cells: pd.DataFrame,
    stain: str = "he",
    calibrated: bool = True,
    y_metric: str = "mean_signal",
    palette: str = "colorblind",
    max_points: int = 2500,
) -> go.Figure:
    """Interactive scatter of Nuclear Area vs Optical Density / Circularity colored by Nuclear State."""
    stain_str = ds.stain_label(stain)
    area_col = "area_um2" if (calibrated and "area_um2" in cells.columns) else "area_px2"
    area_unit = "µm²" if area_col == "area_um2" else "px²"
    dist_col = "dist_to_matrix_edge_um" if calibrated else "dist_to_matrix_edge_px"
    dist_unit = "µm" if calibrated else "px"

    schema = ds.cell_column_schema(calibrated=calibrated, stain=stain)
    y_spec = schema.get(y_metric)
    y_label = y_spec.label if y_spec else y_metric.replace("_", " ").title()

    if cells is None or cells.empty or area_col not in cells.columns or y_metric not in cells.columns:
        return _empty_figure(
            "Nuclear Morphology Feature Space",
            f"Stain: {stain_str}",
            "No per-nucleus morphology features available to plot.",
        )

    df = cells.copy()
    n_total = len(df)
    sampled_note = ""
    if n_total > max_points:
        df = df.sample(max_points, random_state=42)
        sampled_note = f" (showing {max_points:,} sampled)"

    zone_col = "zone" if "zone" in df.columns else ("region" if "region" in df.columns else None)

    fig = go.Figure()
    for state in ds.NUCLEAR_STATE_ORDER:
        sub = df[df["state"] == state]
        if sub.empty:
            continue
        zones_txt = [ds.region_label(z) for z in sub[zone_col]] if zone_col else ["Analyzed Tissue"] * len(sub)
        dist_txt = (
            [ds.format_distance(v, dist_unit) for v in sub[dist_col]]
            if dist_col in sub.columns
            else [ds.MISSING] * len(sub)
        )
        circ_txt = (
            [ds.format_float(v, 2) for v in sub["circularity"]]
            if "circularity" in sub.columns
            else [ds.MISSING] * len(sub)
        )
        fig.add_trace(
            go.Scattergl(
                x=sub[area_col],
                y=sub[y_metric],
                mode="markers",
                name=f"{ds.state_label(state)} (n = {int((cells['state'] == state).sum()):,})",
                marker=dict(
                    size=7,
                    symbol=ds.state_marker(state),
                    color=ds.state_hex(state, palette),
                    opacity=0.78,
                    line=dict(color="white", width=0.6),
                ),
                customdata=np.column_stack([zones_txt, dist_txt, circ_txt]),
                hovertemplate=(
                    f"<b>{ds.state_label(state)}</b><br>"
                    f"Nuclear Area: <b>%{{x:.1f}} {area_unit}</b><br>"
                    f"{y_label}: <b>%{{y:.2f}}</b><br>"
                    "Zone: %{customdata[0]}<br>"
                    "Distance from Wall: %{customdata[1]}<br>"
                    "Circularity: %{customdata[2]}"
                    "<extra></extra>"
                ),
            )
        )

    fig.update_xaxes(title_text=f"Nuclear Area ({area_unit})", gridcolor="#E2E8F0", rangemode="tozero")
    fig.update_yaxes(title_text=y_label, gridcolor="#E2E8F0")

    subtitle = (
        f"n = {n_total:,} nuclear objects{sampled_note} · Stain: {stain_str} · Color & shape encode Nuclear State"
    )
    return _apply_pub_layout(
        fig,
        "Nuclear Morphology Feature Space Explorer",
        subtitle,
        height=450,
        margin=dict(l=68, r=28, t=108, b=58),
        show_legend=True,
    )


# ------------------------------------------------------------------------------
# Chart 6 — Labeled Confusion Matrix (Model Performance Transparency)
# ------------------------------------------------------------------------------


def confusion_matrix_chart(
    eval_dict: dict,
    model_title: str = "Trained Classifier",
    palette: str = "colorblind",
) -> go.Figure:
    """Labeled confusion matrix heatmap using canonical human-readable class names."""
    cm = eval_dict.get("confusion_matrix")
    raw_classes = eval_dict.get("classes", [])
    if cm is None or len(raw_classes) == 0:
        return _empty_figure(
            f"{model_title} — Confusion Matrix",
            eval_dict.get("evaluation_method", ""),
            "Not enough labeled samples across classes to compute a confusion matrix.",
            height=320,
        )

    labels = [ds.class_label(c) for c in raw_classes]
    cm_arr = np.asarray(cm, dtype=int)
    row_sums = np.maximum(cm_arr.sum(axis=1, keepdims=True), 1)
    pct_arr = 100.0 * cm_arr / row_sums

    text_cells = [
        [f"<b>{cm_arr[i, j]:,}</b><br>({pct_arr[i, j]:.1f}%)" for j in range(len(labels))] for i in range(len(labels))
    ]
    colorscale = "Blues" if palette == "colorblind" else "Teal"

    fig = go.Figure(
        data=go.Heatmap(
            z=pct_arr,
            x=labels,
            y=labels,
            text=text_cells,
            texttemplate="%{text}",
            textfont=dict(size=12),
            colorscale=colorscale,
            zmin=0,
            zmax=100,
            colorbar=dict(title="Row Recall (%)", ticksuffix="%"),
            customdata=cm_arr,
            hovertemplate=(
                "True Class: <b>%{y}</b><br>"
                "Predicted Class: <b>%{x}</b><br>"
                "Samples: <b>%{customdata:,}</b> (%{z:.1f}% of true class)"
                "<extra></extra>"
            ),
        )
    )
    fig.update_xaxes(title_text="Predicted Class", side="bottom")
    fig.update_yaxes(title_text="True (Labeled) Class", autorange="reversed")

    acc = eval_dict.get("overall_accuracy")
    acc_str = f"Overall Accuracy: {acc * 100:.1f}%" if not ds.is_missing(acc) else ""
    total_n = int(cm_arr.sum())
    method = eval_dict.get("evaluation_method", "Validation")
    subtitle = f"{method} · n = {total_n:,} labeled examples" + (f" · {acc_str}" if acc_str else "")
    return _apply_pub_layout(
        fig,
        f"{model_title} — Labeled Confusion Matrix",
        subtitle,
        height=390,
        margin=dict(l=140, r=40, t=88, b=72),
        show_legend=False,
    )


# ------------------------------------------------------------------------------
# Chart 7 — Multi-Run Comparison Chart (Saved Runs Persistence)
# ------------------------------------------------------------------------------


def multi_run_comparison_chart(
    runs_df: pd.DataFrame,
    metric_col: str,
    metric_label: str,
    unit: str = "",
    palette: str = "colorblind",
) -> go.Figure:
    """Grouped bar chart comparing 2+ saved runs on a selected biological metric."""
    if runs_df is None or runs_df.empty or metric_col not in runs_df.columns:
        return _empty_figure(
            f"Saved Runs Comparison — {metric_label}",
            "Select 2 or more saved runs to compare",
            "No comparable numeric values available for the selected metric.",
            height=340,
        )

    df = runs_df.copy()
    labels = df["label"].astype(str).tolist()
    vals = pd.to_numeric(df[metric_col], errors="coerce").to_numpy(float)
    stains = [ds.stain_label(s) for s in df["stain"]]
    bar_colors = [
        ds.state_hex("intact", palette) if str(s).lower() == "he" else ds.region_hex("capsule", palette)
        for s in df["stain"]
    ]
    unit_suffix = f" {unit}" if unit and unit != "%" else unit
    text_vals = [f"{v:,.1f}{unit_suffix}" if np.isfinite(v) else ds.MISSING for v in vals]

    fig = go.Figure(
        go.Bar(
            x=labels,
            y=np.where(np.isfinite(vals), vals, 0.0),
            marker=dict(color=bar_colors, line=dict(color="white", width=1)),
            text=text_vals,
            textposition="outside",
            cliponaxis=False,
            customdata=np.column_stack([stains, df["n_whole_nuclei"].fillna(0).astype(int)]),
            hovertemplate=(
                "<b>%{x}</b><br>"
                f"{metric_label}: <b>%{{text}}</b><br>"
                "Stain: %{customdata[0]} · Whole Nuclei: n = %{customdata[1]:,}"
                "<extra></extra>"
            ),
            showlegend=False,
        )
    )
    y_title = f"{metric_label} ({unit})" if unit else metric_label
    fig.update_yaxes(title_text=y_title, gridcolor="#E2E8F0", rangemode="tozero")
    fig.update_xaxes(title_text="Saved Run")
    return _apply_pub_layout(
        fig,
        f"Multi-Run Comparison — {metric_label}",
        f"Comparing n = {len(df)} saved local runs",
        height=390,
        margin=dict(l=68, r=28, t=88, b=76),
        show_legend=False,
    )
