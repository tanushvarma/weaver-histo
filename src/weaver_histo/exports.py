"""Publication-ready exports: summary CSV, QuPath-compatible TSV & GeoJSON, and self-contained HTML report."""

from __future__ import annotations

import base64
import datetime as dt
import html
import json
from typing import Any

import numpy as np
import pandas as pd
from skimage import measure

from . import display_schema as ds
from . import report
from .report import Sample


def summary_metrics_csv(samples: list[Sample]) -> bytes:
    """Clean, publication-ready summary CSV with human-readable column headers and units."""
    wide_df = report.wide(samples)
    if wide_df.empty:
        return b""
    out = wide_df.copy()
    for col in out.columns:
        if col == "Sample":
            continue
        if out[col].dtype == object:
            out[col] = out[col].map(lambda v: ds.format_value(v) if isinstance(v, str) else v)
    return out.to_csv(index=False).encode("utf-8")


def detections_tsv(samples: list[Sample]) -> bytes:
    """QuPath-compatible tab-separated per-nucleus measurements with canonical labels and units."""
    frames = []
    for smp in samples:
        if smp.cells is None or smp.cells.empty:
            continue
        stain = str(smp.summary.get("stain", "he"))
        disp_df, _ = ds.format_cell_table(smp.cells, calibrated=smp.calibrated, stain=stain)
        disp_df.insert(0, "Sample", smp.name)
        frames.append(disp_df)
    if not frames:
        return b""
    combined = pd.concat(frames, ignore_index=True)
    return combined.to_csv(sep="\t", index=False).encode("utf-8")


def _mask_to_polygons(
    mask: np.ndarray,
    scale: float,
    offset_x: float = 0.0,
    offset_y: float = 0.0,
    max_contours: int = 20,
    simplify_tol: float = 1.5,
) -> list[list[list[float]]]:
    """Convert a binary mask into simplified GeoJSON polygon coordinate rings (in µm or px)."""
    if mask is None or not mask.any():
        return []
    contours = measure.find_contours(mask.astype(np.uint8), 0.5)
    # Keep the largest contours first so GeoJSON stays compact and fast in QuPath
    contours = sorted(contours, key=len, reverse=True)[:max_contours]
    rings: list[list[list[float]]] = []
    for c in contours:
        if len(c) < 4:
            continue
        approx = measure.approximate_polygon(c, tolerance=simplify_tol)
        if len(approx) < 4:
            approx = c[:: max(1, len(c) // 20)]
        ring = [[round(float(offset_x + pt[1] * scale), 2), round(float(offset_y + pt[0] * scale), 2)] for pt in approx]
        if ring[0] != ring[-1]:
            ring.append(ring[0])
        if len(ring) >= 4:
            rings.append(ring)
    return rings


def annotations_geojson(
    result_or_section: Any,
    palette: str = "colorblind",
    max_detections: int = 5000,
) -> bytes:
    """Export QuPath-compatible GeoJSON FeatureCollection with tissue regions and nuclear detections."""
    is_section = hasattr(result_or_section, "region_um_per_px")
    if is_section:
        scale = float(result_or_section.region_um_per_px)
        ox, oy = float(result_or_section.roi_um[0]), float(result_or_section.roi_um[1])
        calibrated = True
    else:
        um = getattr(result_or_section.params, "um_per_px", None)
        calibrated = um is not None
        scale = float(um) if calibrated else 1.0
        ox, oy = 0.0, 0.0

    features: list[dict[str, Any]] = []

    # 1. Tissue Region Polygons (Hydrogel Matrix & Fibrotic Capsule)
    region_masks = [
        ("matrix", getattr(result_or_section, "matrix", None)),
        ("capsule", getattr(result_or_section, "capsule", None)),
    ]
    for key, mask in region_masks:
        if mask is None or not mask.any():
            continue
        rings = _mask_to_polygons(mask, scale=scale, offset_x=ox, offset_y=oy)
        if not rings:
            continue
        rgb = list(ds.region_rgb(key, palette))
        features.append(
            {
                "type": "Feature",
                "id": f"region_{key}",
                "geometry": {
                    "type": "MultiPolygon",
                    "coordinates": [[ring] for ring in rings],
                },
                "properties": {
                    "objectType": "annotation",
                    "name": ds.region_label(key),
                    "classification": {
                        "name": ds.region_label(key),
                        "color": rgb,
                    },
                    "isLocked": False,
                },
            }
        )

    # 2. Nuclear Detection Points
    cells = getattr(result_or_section, "cells", None)
    if cells is not None and len(cells):
        x_col = "x_um" if (calibrated and "x_um" in cells.columns) else "x_px"
        y_col = "y_um" if (calibrated and "y_um" in cells.columns) else "y_px"
        area_col = "area_um2" if (calibrated and "area_um2" in cells.columns) else "area_px2"
        dist_col = "dist_to_matrix_edge_um" if calibrated else "dist_to_matrix_edge_px"

        sub = cells.head(max_detections)
        for idx, row in sub.iterrows():
            st_key = str(row.get("state", "intact"))
            rgb = list(ds.state_rgb(st_key, palette))
            meas = {}
            if area_col in sub.columns and not ds.is_missing(row[area_col]):
                meas["Nuclear Area" + (" (µm²)" if calibrated else " (px²)")] = round(float(row[area_col]), 2)
            if "circularity" in sub.columns and not ds.is_missing(row["circularity"]):
                meas["Circularity"] = round(float(row["circularity"]), 3)
            if "mean_signal" in sub.columns and not ds.is_missing(row["mean_signal"]):
                meas["Mean Optical Density"] = round(float(row["mean_signal"]), 3)
            if dist_col in sub.columns and not ds.is_missing(row[dist_col]):
                dist_key = "Distance from Implant Wall" + (" (µm)" if calibrated else " (px)")
                meas[dist_key] = round(float(row[dist_col]), 2)

            features.append(
                {
                    "type": "Feature",
                    "id": f"nucleus_{idx}",
                    "geometry": {
                        "type": "Point",
                        "coordinates": [round(float(row[x_col]), 2), round(float(row[y_col]), 2)],
                    },
                    "properties": {
                        "objectType": "detection",
                        "classification": {
                            "name": ds.state_label(st_key),
                            "color": rgb,
                        },
                        "measurements": meas,
                    },
                }
            )

    payload = {
        "type": "FeatureCollection",
        "metadata": {
            "generator": "Weaver Lab Histology Analyzer (weaver-histo)",
            "units": "µm" if calibrated else "px",
            "palette": ds.PALETTE_NAMES[ds.resolve_palette_key(palette)],
        },
        "features": features,
    }
    return json.dumps(payload, indent=2).encode("utf-8")


def build_html_report(
    sample: Sample,
    kpi_items: list[dict[str, str]],
    key_findings: list[str],
    overlay_png: bytes,
    figures: list[tuple[str, Any]],
    palette: str = "colorblind",
    context_meta: dict[str, str] | None = None,
) -> bytes:
    """Build a self-contained publication-grade HTML Slide Report with KPIs, overlay, legend, and Plotly charts."""
    b64_img = base64.b64encode(overlay_png).decode("ascii")
    timestamp = dt.datetime.now().strftime("%Y-%m-%d %H:%M")

    # Context metadata badges
    ctx_html = ""
    if context_meta:
        pills = "".join(
            f"<span class='pill'><b>{html.escape(k)}:</b> {html.escape(str(v))}</span>" for k, v in context_meta.items()
        )
        ctx_html = f"<div class='context-bar'>{pills}</div>"

    # KPI cards
    kpi_html = "".join(
        "<div class='kpi'>"
        f"<div class='kpi-label'>{html.escape(item['label'])}</div>"
        f"<div class='kpi-value'>{html.escape(item['value'])}</div>"
        f"<div class='kpi-sub'>{html.escape(item.get('sub', ''))}</div>"
        "</div>"
        for item in kpi_items
    )

    # Key findings bullets
    findings_html = "".join(f"<li>{bullet}</li>" for bullet in key_findings)

    # Legend swatches
    reg_swatches = "".join(
        f"<span class='legend-item'><span class='swatch' style='background:{ds.region_hex(k, palette)}'></span>"
        f"<b>{html.escape(ds.region_label(k))}</b></span>"
        for k in ("host_tissue", "matrix", "capsule")
    )
    st_swatches = "".join(
        f"<span class='legend-item'><span class='swatch round' style='background:{ds.state_hex(k, palette)}'></span>"
        f"<b>{html.escape(ds.state_label(k))}</b></span>"
        for k in ds.NUCLEAR_STATE_ORDER
    )

    # Interactive Plotly charts embedded (first chart includes Plotly CDN, rest reuse it)
    charts_html_parts = []
    for idx, (sec_title, fig) in enumerate(figures):
        if fig is None:
            continue
        inc_js = "cdn" if idx == 0 else False
        snippet = fig.to_html(full_html=False, include_plotlyjs=inc_js, config={"displayModeBar": True})
        charts_html_parts.append(f"<div class='chart-card'><h3>{html.escape(sec_title)}</h3>{snippet}</div>")
    charts_html = "\n".join(charts_html_parts)

    # Summary metrics table
    grouped = report.grouped_table(sample.summary)
    rows_html = []
    for grp, df in grouped.items():
        rows_html.append(f"<tr class='grp-row'><td colspan='4'>{html.escape(grp)}</td></tr>")
        for _, r in df.iterrows():
            val_txt = ds.format_value(r["Value"]) if r["Value"] != "" else ds.MISSING
            rows_html.append(
                f"<tr><td>{html.escape(str(r['Metric']))}</td>"
                f"<td class='num'>{html.escape(val_txt)}</td>"
                f"<td>{html.escape(str(r['Unit']) or ds.MISSING)}</td>"
                f"<td class='muted'>{html.escape(str(r['What it means']))}</td></tr>"
            )
    table_html = "".join(rows_html)

    doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>Weaver Lab Histology Report — {html.escape(sample.name)}</title>
<style>
  body {{ font-family: Inter, -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
         background: #F8FAFC; color: #0F172A; margin: 0; padding: 28px; line-height: 1.5; }}
  .wrap {{ max-width: 1180px; margin: 0 auto; }}
  header {{ display: flex; justify-content: space-between; align-items: baseline; border-bottom: 2px solid #E2E8F0;
            padding-bottom: 12px; margin-bottom: 18px; }}
  header h1 {{ margin: 0; font-size: 24px; color: #0F172A; }}
  header .meta {{ font-size: 12.5px; color: #64748B; }}
  .context-bar {{ display: flex; flex-wrap: wrap; gap: 8px; margin-bottom: 18px; }}
  .pill {{ background: #FFFFFF; border: 1px solid #CBD5E1; border-radius: 999px; padding: 4px 12px;
           font-size: 12.5px; color: #334155; }}
  .kpi-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(200px, 1fr)); gap: 14px;
               margin-bottom: 20px; }}
  .kpi {{ background: #FFFFFF; border: 1px solid #E2E8F0; border-radius: 10px; padding: 14px 16px;
          box-shadow: 0 1px 2px rgba(15,23,42,0.04); }}
  .kpi-label {{ font-size: 12px; font-weight: 600; text-transform: uppercase; letter-spacing: 0.03em; color: #475569; }}
  .kpi-value {{ font-size: 22px; font-weight: 700; color: #0F172A; margin: 6px 0 4px; }}
  .kpi-sub {{ font-size: 12px; color: #64748B; }}
  .findings {{ background: #EFF6FF; border-left: 4px solid #0072B2; border-radius: 8px; padding: 14px 18px;
               margin-bottom: 22px; }}
  .findings h2 {{ margin: 0 0 8px; font-size: 15px; color: #0F172A; }}
  .findings ul {{ margin: 0; padding-left: 20px; }}
  .findings li {{ margin-bottom: 5px; font-size: 13.5px; color: #1E293B; }}
  .card, .chart-card {{ background: #FFFFFF; border: 1px solid #E2E8F0; border-radius: 10px; padding: 18px;
                        margin-bottom: 20px; box-shadow: 0 1px 2px rgba(15,23,42,0.04); }}
  .card h2, .chart-card h3 {{ margin: 0 0 12px; font-size: 16px; color: #0F172A; }}
  .overlay-img {{ width: 100%; max-height: 620px; object-fit: contain; border-radius: 6px; border: 1px solid #E2E8F0; }}
  .legend {{ display: flex; flex-wrap: wrap; gap: 14px; margin-top: 12px; font-size: 12.5px; color: #334155; }}
  .legend-item {{ display: inline-flex; align-items: center; gap: 6px; }}
  .swatch {{ width: 12px; height: 12px; border-radius: 3px; display: inline-block;
             border: 1px solid rgba(15,23,42,0.2); }}
  .swatch.round {{ border-radius: 999px; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 13px; }}
  th, td {{ padding: 8px 10px; border-bottom: 1px solid #E2E8F0; text-align: left; }}
  th {{ background: #F1F5F9; font-weight: 600; color: #334155; }}
  .grp-row td {{ background: #F8FAFC; font-weight: 700; color: #0F172A; padding-top: 12px; }}
  .num {{ font-variant-numeric: tabular-nums; font-weight: 600; white-space: nowrap; }}
  .muted {{ color: #64748B; }}
  footer {{ text-align: center; font-size: 12px; color: #94A3B8; margin-top: 28px; }}
</style>
</head>
<body>
<div class="wrap">
  <header>
    <h1>Weaver Lab Histology Report — {html.escape(sample.name)}</h1>
    <div class="meta">Generated {timestamp} · Palette:
      {html.escape(ds.PALETTE_NAMES[ds.resolve_palette_key(palette)])}</div>
  </header>
  {ctx_html}
  <div class="kpi-grid">{kpi_html}</div>
  <div class="findings">
    <h2>Key Biological Findings</h2>
    <ul>{findings_html}</ul>
  </div>
  <div class="card">
    <h2>Annotated Histology Overlay (Calibrated Scale Bar)</h2>
    <img class="overlay-img" src="data:image/png;base64,{b64_img}" alt="Annotated histology overlay" />
    <div class="legend">{reg_swatches} &nbsp;|&nbsp; {st_swatches}</div>
  </div>
  {charts_html}
  <div class="card">
    <h2>Complete Quantitative Metrics Summary</h2>
    <table>
      <thead><tr><th>Metric</th><th>Value</th><th>Unit</th><th>Biological Definition</th></tr></thead>
      <tbody>{table_html}</tbody>
    </table>
  </div>
  <footer>
    Weaver Lab Histology Analyzer (weaver-histo) · Morphological nuclear states are
    H&amp;E/Trichrome proxies; confirm cell death with TUNEL or cleaved caspase-3.
  </footer>
</div>
</body>
</html>
"""
    return doc.encode("utf-8")
