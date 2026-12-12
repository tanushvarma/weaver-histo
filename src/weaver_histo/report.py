"""Readable results: metric names, units, groups, quality checks, tables and an Excel report.

The pipeline returns a flat dict of machine names (``infiltration_depth_p90_um``). This module
turns that into something a person can read and a spreadsheet can sort:

* ``describe(key)``        group, readable label, unit, decimals and a one-line definition
* ``tidy(samples)``        one row per sample x metric (long format; best for R / pandas / Prism)
* ``wide(samples)``        one row per sample, readable column headers with units
* ``key_results(samples)`` the handful of numbers most people want first
* ``qc_checks(sample)``    plain-language warnings when a number should not be trusted
* ``state_by_region``, ``morphology``  extra tables built from the per-nucleus data
* ``write_excel(...)``     all of the above as one formatted workbook with a Read-me sheet
"""

from __future__ import annotations

import io
import re
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

GROUPS = [
    "Key results",
    "Tissue and nuclei",
    "Nuclear state, whole section",
    "Nuclear state, inside hydrogel",
    "Nuclear state, outside hydrogel",
    "Infiltration",
    "Density by distance from hydrogel edge",
    "Local density and hotspots",
    "Hydrogel geometry",
    "Collagen and capsule",
    "Spatial pattern",
    "Analysis settings and quality",
]

_STATE_BITS = [
    (
        "n_whole_nuclei",
        "Whole nuclei",
        "count",
        0,
        "Intact + pyknotic + pale nuclei. Fragments are not whole cells and are excluded.",
    ),
    ("n_intact", "Intact nuclei", "count", 0, "Normal-looking nuclei."),
    ("n_pyknotic", "Pyknotic nuclei", "count", 0, "Small, dark, round, compact nuclei (pyknosis proxy)."),
    (
        "n_pale",
        "Pale nuclei",
        "count",
        0,
        "Normal size but faint (karyolysis proxy). The least reliable class; out-of-focus nuclei look pale too.",
    ),
    ("n_fragments", "Nuclear fragments", "count", 0, "Very small dark bodies (karyorrhexis proxy)."),
    ("intact_nuclei_pct", "Intact nuclear fraction", "%", 1, "Viable intact nuclei as % of whole nuclei."),
    ("pyknosis_index_pct", "Pyknosis index", "%", 1, "Pyknotic nuclei as % of whole nuclei."),
    ("pale_nuclei_pct", "Pale-nuclei share", "%", 1, "Pale nuclei as % of whole nuclei."),
    ("fragments_per_100_nuclei", "Fragments per 100 nuclei", "per 100", 1, "Nuclear fragments per 100 whole nuclei."),
]

# (pattern, group, label, decimals, definition). Unit is read from the key suffix.
_RULES: list[tuple[str, str, str, int, str]] = [
    (r"image", "Analysis settings and quality", "Image file", 0, "File the region was cut from."),
    (
        r"region_id",
        "Analysis settings and quality",
        "Region",
        0,
        "Tissue region number within the image (S1, S2, ...).",
    ),
    (r"section_id", "Analysis settings and quality", "Section", 0, "Tissue section number on the slide."),
    (r"stain", "Analysis settings and quality", "Stain", 0, "he = H&E, trichrome = Masson's trichrome."),
    (r"normalization", "Analysis settings and quality", "Colour normalisation", 0, "Stain normalisation used."),
    (
        r"state_source",
        "Analysis settings and quality",
        "Nuclear states from",
        0,
        "rules = built-in size/darkness rules; trained_model = your taught model.",
    ),
    (
        r"matrix_source",
        "Analysis settings and quality",
        "Hydrogel outline from",
        0,
        "auto = found from stain intensity; user_mask = your hand-drawn mask; trained_model = your taught model.",
    ),
    (
        r"white_reference",
        "Analysis settings and quality",
        "Optical-density white from",
        0,
        "glass = measured on the visible glass; default = pure white (no glass in view); "
        "macenko = the normalised image's white.",
    ),
    (
        r"white_reference_rgb",
        "Analysis settings and quality",
        "White reference (R/G/B)",
        0,
        "Brightness of the incident light used to convert colour to optical density.",
    ),
    (r"um_per_px", "Analysis settings and quality", "Pixel size", 3, "Microns per pixel of the analysed image."),
    (
        r"analysis_um_per_px",
        "Analysis settings and quality",
        "Nuclei resolution",
        3,
        "Microns per pixel used for nuclei.",
    ),
    (
        r"region_um_per_px",
        "Analysis settings and quality",
        "Tissue-map resolution",
        3,
        "Microns per pixel of the coarse tissue / hydrogel / collagen map.",
    ),
    (
        r"downscale",
        "Analysis settings and quality",
        "Downscale factor",
        2,
        "Original pixels per analysed pixel (1 = full resolution).",
    ),
    (
        r"focus_zoom",
        "Analysis settings and quality",
        "Focus zoom",
        1,
        "How many times larger this region was analysed compared with analysing the whole image.",
    ),
    (
        r"(tissue|nuclei|matrix|collagen)_threshold",
        "Analysis settings and quality",
        "{0} threshold",
        3,
        "Automatic cut-off chosen for this mask (stain units).",
    ),
    (r"roi_[xywh]_um", "Analysis settings and quality", "Section box {0}", 0, "Section position on the slide."),
    (
        r"tiles_total",
        "Analysis settings and quality",
        "Tiles with tissue",
        0,
        "Tiles of the section that contain tissue.",
    ),
    (
        r"tiles_analyzed",
        "Analysis settings and quality",
        "Tiles analysed",
        0,
        "Tiles actually measured at cell resolution.",
    ),
    (
        r"pct_tissue_analyzed",
        "Analysis settings and quality",
        "Tissue analysed",
        1,
        "Share of the section's tissue that was measured at cell resolution.",
    ),
    (
        r"tissue_area_analyzed_(um2|px2)",
        "Tissue and nuclei",
        "Tissue area analysed",
        0,
        "Tissue area in the analysed tiles.",
    ),
    (r"tissue_area_(um2|px2)", "Tissue and nuclei", "Tissue area", 0, "Stained tissue area, hydrogel included."),
    (r"n_objects", "Tissue and nuclei", "Objects detected", 0, "All nuclear objects, fragments included."),
    (r"nuclei_per_(mm2|Mpx2)", "Tissue and nuclei", "Nuclear density", 0, "Nuclear objects per tissue area."),
    (r"nuclear_area_pct_of_tissue", "Tissue and nuclei", "Nuclear area", 1, "Share of tissue area covered by nuclei."),
    (
        r"ref_nucleus_area_(um2|px2)",
        "Tissue and nuclei",
        "Typical nucleus size",
        1,
        "Median core area of a normal-sized nucleus. Every size judgement is relative to this.",
    ),
    (r"n_whole_inside_matrix", "Infiltration", "Whole nuclei inside hydrogel", 0, "Count."),
    (r"n_whole_outside_matrix", "Infiltration", "Whole nuclei outside hydrogel", 0, "Count."),
    (
        r"infiltration_pct_cells_inside",
        "Infiltration",
        "Cells inside hydrogel",
        1,
        "Whole nuclei inside the hydrogel edge as % of all whole nuclei.",
    ),
    (
        r"infiltration_depth_median_(um|px)",
        "Infiltration",
        "Infiltration depth, median",
        1,
        "How far infiltrating nuclei sit inside the hydrogel edge (median).",
    ),
    (
        r"infiltration_depth_p90_(um|px)",
        "Infiltration",
        "Infiltration depth, 90th percentile",
        1,
        "Depth reached by the deepest 10% of infiltrating nuclei.",
    ),
    (
        r"infiltration_depth_max_(um|px)",
        "Infiltration",
        "Infiltration depth, maximum",
        1,
        "Deepest infiltrating nucleus.",
    ),
    (
        r"density_outside_(\d+)_(\d+)(um|px)_per_(mm2|Mpx2)",
        "Density by distance from hydrogel edge",
        "Density {0}-{1} {2} outside edge",
        0,
        "Nuclei per tissue area in this band outside the hydrogel.",
    ),
    (
        r"density_inside_(\d+)_(\d+)(um|px)_per_(mm2|Mpx2)",
        "Density by distance from hydrogel edge",
        "Density {0}-{1} {2} inside edge",
        0,
        "Nuclei per hydrogel area in this band inside the hydrogel.",
    ),
    (
        r"local_density_median_per_(mm2|Mpx2)",
        "Local density and hotspots",
        "Local density, typical",
        0,
        "Median of the local-density map (cells counted within ~50 um of each point).",
    ),
    (
        r"local_density_p90_per_(mm2|Mpx2)",
        "Local density and hotspots",
        "Local density, 90th percentile",
        0,
        "Density in the densest 10% of tissue.",
    ),
    (
        r"local_density_max_per_(mm2|Mpx2)",
        "Local density and hotspots",
        "Local density, peak",
        0,
        "Highest local density anywhere in the tissue.",
    ),
    (
        r"hotspot_area_pct_of_tissue",
        "Local density and hotspots",
        "Hotspot area",
        1,
        "Tissue where local density is at least twice the typical value.",
    ),
    (r"matrix_area_(um2|px2)", "Hydrogel geometry", "Hydrogel area", 0, "Area inside the hydrogel outline."),
    (r"matrix_perimeter_(um|px)", "Hydrogel geometry", "Hydrogel perimeter", 0, "Length of the hydrogel edge."),
    (r"matrix_n_pieces", "Hydrogel geometry", "Hydrogel pieces", 0, "Separate pieces of hydrogel."),
    (
        r"matrix_void_fraction_in_hull_pct",
        "Hydrogel geometry",
        "Void fraction",
        1,
        "Share of the hydrogel's convex hull that is not hydrogel (open channels, gaps between spiral arms).",
    ),
    (
        r"matrix_wall_thickness_median_(um|px)",
        "Hydrogel geometry",
        "Wall thickness, median",
        1,
        "Local thickness of the hydrogel walls.",
    ),
    (
        r"matrix_wall_thickness_p90_(um|px)",
        "Hydrogel geometry",
        "Wall thickness, 90th percentile",
        1,
        "Thickness of the thickest 10% of wall.",
    ),
    (
        r"matrix_area_pct_of_tissue",
        "Hydrogel geometry",
        "Hydrogel share of tissue",
        1,
        "Hydrogel area as % of all tissue.",
    ),
    (r"collagen_area_pct_of_tissue", "Collagen and capsule", "Collagen area", 1, "Collagen as % of tissue."),
    (
        r"collagen_area_pct_inside_matrix",
        "Collagen and capsule",
        "Collagen inside hydrogel",
        1,
        "Collagen as % of hydrogel area.",
    ),
    (
        r"matrix_nuclei_per_(mm2|Mpx2)",
        "Infiltration",
        "Hydrogel matrix nuclear density",
        0,
        "Whole nuclei per area inside the Hydrogel Matrix.",
    ),
    (
        r"host_nuclei_per_(mm2|Mpx2)",
        "Infiltration",
        "Native host tissue nuclear density",
        0,
        "Whole nuclei per area in Native Host Tissue.",
    ),
    (
        r"capsule_nuclei_per_(mm2|Mpx2)",
        "Collagen and capsule",
        "Fibrotic capsule nuclear density",
        0,
        "Whole nuclei per area inside the Fibrotic Capsule.",
    ),
    (
        r"capsule_thickness_median_(um|px)",
        "Collagen and capsule",
        "Capsule thickness, median",
        1,
        "Width of the collagen layer touching the hydrogel. Capped at the search distance.",
    ),
    (r"capsule_thickness_mean_(um|px)", "Collagen and capsule", "Capsule thickness, mean", 1, "As above, mean."),
    (
        r"capsule_thickness_q25_(um|px)",
        "Collagen and capsule",
        "Capsule thickness, 25th percentile",
        1,
        "Lower quartile (Q1) of fibrotic capsule thickness around the hydrogel perimeter.",
    ),
    (
        r"capsule_thickness_q75_(um|px)",
        "Collagen and capsule",
        "Capsule thickness, 75th percentile",
        1,
        "Upper quartile (Q3) of fibrotic capsule thickness around the hydrogel perimeter.",
    ),
    (
        r"capsule_thickness_p90_(um|px)",
        "Collagen and capsule",
        "Capsule thickness, 90th percentile",
        1,
        "Thickest 10% of the capsule.",
    ),
    (
        r"capsule_area_(um2|px2)",
        "Collagen and capsule",
        "Fibrotic capsule area",
        0,
        "Total area of the collagen-rich fibrotic capsule touching the hydrogel.",
    ),
    (
        r"capsule_area_pct_of_tissue",
        "Collagen and capsule",
        "Fibrotic capsule share of tissue",
        1,
        "Fibrotic capsule area as % of analyzed tissue (excluding Slide Background).",
    ),
    (
        r"capsule_coverage_pct",
        "Collagen and capsule",
        "Capsule coverage",
        1,
        "Share of the hydrogel edge with collagen directly against it.",
    ),
    (
        r"clark_evans_R",
        "Spatial pattern",
        "Clark-Evans R",
        2,
        "Nearest-neighbour ratio: below 1 clustered, about 1 random, above 1 evenly spaced.",
    ),
    (
        r"nn_distance_mean_(um|px)",
        "Spatial pattern",
        "Nearest-neighbour distance",
        1,
        "Mean distance from each nucleus to its closest neighbour.",
    ),
]

_UNITS = [
    (r"um_per_px$", "µm/px"),
    (r"_per_mm2$", "/mm²"),
    (r"_per_Mpx2$", "/Mpx²"),
    (r"_um2$", "µm²"),
    (r"_px2$", "px²"),
    (r"_um$", "µm"),
    (r"_px$", "px"),
    (r"_pct(_|$)", "%"),
]

KEY_METRICS = [
    ("n_whole_nuclei", None),
    ("nuclei_per_mm2", "nuclei_per_Mpx2"),
    ("pyknosis_index_pct", None),
    ("pale_nuclei_pct", None),
    ("fragments_per_100_nuclei", None),
    ("infiltration_pct_cells_inside", None),
    ("infiltration_depth_median_um", "infiltration_depth_median_px"),
    ("inside_pyknosis_index_pct", None),
    ("outside_pyknosis_index_pct", None),
    ("hotspot_area_pct_of_tissue", None),
    ("matrix_area_pct_of_tissue", None),
    ("capsule_thickness_median_um", "capsule_thickness_median_px"),
    ("capsule_coverage_pct", None),
    ("clark_evans_R", None),
]


def _unit(key: str) -> str:
    for pat, u in _UNITS:
        if re.search(pat, key):
            return u
    if key.startswith(("n_", "inside_n_", "outside_n_")) or key in ("tiles_total", "tiles_analyzed", "n_objects"):
        return "count"
    return ""


def describe(key: str) -> dict:
    """Group, readable label, unit, decimals and definition for a summary key."""
    for prefix, group in (
        ("inside_", "Nuclear state, inside hydrogel"),
        ("outside_", "Nuclear state, outside hydrogel"),
    ):
        if key.startswith(prefix):
            base = key[len(prefix) :]
            where = group.split(", ")[1]
            for b, label, unit, dec, help_ in _STATE_BITS:
                if base == b:
                    return dict(group=group, label=f"{label}, {where}", unit=unit, decimals=dec, help=help_, key=key)
    for b, label, unit, dec, help_ in _STATE_BITS:
        if key == b:
            return dict(group="Nuclear state, whole section", label=label, unit=unit, decimals=dec, help=help_, key=key)
    for pat, group, label, dec, help_ in _RULES:
        m = re.fullmatch(pat, key)
        if m:
            groups = [g for g in m.groups() if g is not None]
            if "{0}" in label and groups:
                parts = [{"um": "µm", "px": "px"}.get(g, g) for g in groups]
                if label.startswith("Section box"):
                    parts = [{"x": "left", "y": "top", "w": "width", "h": "height"}[key.split("_")[1]]]
                label = label.format(
                    *[p.capitalize() if i == 0 and "threshold" in label else p for i, p in enumerate(parts)]
                )
            elif "{0}" in label:
                label = label.format(key.split("_")[0].capitalize())
            return dict(group=group, label=label, unit=_unit(key), decimals=dec, help=help_, key=key)
    return dict(
        group="Analysis settings and quality",
        label=key.replace("_", " "),
        unit=_unit(key),
        decimals=3,
        help="",
        key=key,
    )


def fmt_value(v, decimals: int = 2) -> str:
    """Human formatting: thousands separators, fixed decimals, blank for missing."""
    if v is None:
        return ""
    if isinstance(v, (bool, np.bool_)):
        return "yes" if v else "no"
    if isinstance(v, (int, np.integer)):
        return f"{int(v):,}"
    if isinstance(v, (float, np.floating)):
        if not np.isfinite(v):
            return ""
        if decimals == 0:
            return f"{v:,.0f}"
        if abs(v) >= 1e5:
            return f"{v:,.0f}"
        return f"{v:,.{decimals}f}"
    return str(v)


def label_with_unit(key: str) -> str:
    d = describe(key)
    u = d["unit"]
    return f"{d['label']} ({u})" if u and u != "count" else d["label"]


# --------------------------------------------------------------------------------------------- samples


@dataclass
class Sample:
    """One analysed region (an image, a focused section of an image, or a slide section)."""

    name: str
    summary: dict
    cells: pd.DataFrame
    notes: list = field(default_factory=list)
    profile: pd.DataFrame | None = None
    calibrated: bool = True
    image_name: str = ""
    region_id: int | None = None


def _get(summary: dict, a: str, b: str | None):
    if a in summary:
        return a
    if b and b in summary:
        return b
    return None


def key_results(samples: list[Sample]) -> pd.DataFrame:
    """The headline numbers, one row per sample, readable headers."""
    rows = []
    for smp in samples:
        row = {"Sample": smp.name}
        for a, b in KEY_METRICS:
            k = _get(smp.summary, a, b)
            if k is None:
                continue
            row[label_with_unit(k)] = smp.summary[k]
        rows.append(row)
    return pd.DataFrame(rows)


def tidy(samples: list[Sample]) -> pd.DataFrame:
    """Long format: sample, group, metric, value, unit, definition, machine name."""
    rows = []
    for smp in samples:
        for k, v in smp.summary.items():
            d = describe(k)
            rows.append(
                {
                    "sample": smp.name,
                    "group": d["group"],
                    "metric": d["label"],
                    "value": v,
                    "unit": d["unit"],
                    "definition": d["help"],
                    "key": k,
                }
            )
    df = pd.DataFrame(rows)
    if len(df):
        order = {g: i for i, g in enumerate(GROUPS)}
        df["_g"] = df["group"].map(order).fillna(len(GROUPS))
        df["_s"] = df["sample"].map({s.name: i for i, s in enumerate(samples)})
        df = df.sort_values(["_s", "_g"], kind="stable").drop(columns=["_g", "_s"]).reset_index(drop=True)
    return df


def grouped_table(summary: dict) -> dict[str, pd.DataFrame]:
    """Per-group display tables (Metric, Value, Unit, What it means) with formatted values."""
    out: dict[str, list] = {}
    for k, v in summary.items():
        d = describe(k)
        out.setdefault(d["group"], []).append(
            {
                "Metric": d["label"],
                "Value": fmt_value(v, d["decimals"]),
                "Unit": "" if d["unit"] == "count" else d["unit"],
                "What it means": d["help"],
            }
        )
    return {g: pd.DataFrame(out[g]) for g in GROUPS if g in out}


def wide(samples: list[Sample]) -> pd.DataFrame:
    """One row per sample; columns ordered by group, with readable headers and units."""
    keys: list[str] = []
    for smp in samples:
        for k in smp.summary:
            if k not in keys:
                keys.append(k)
    order = {g: i for i, g in enumerate(GROUPS)}
    keys.sort(key=lambda k: order.get(describe(k)["group"], len(GROUPS)))
    rows = [{"Sample": s.name, **{label_with_unit(k): s.summary.get(k, np.nan) for k in keys}} for s in samples]
    return pd.DataFrame(rows)


def state_by_region(samples: list[Sample]) -> pd.DataFrame:
    """Counts and % of each nuclear state, overall and inside / outside the hydrogel."""
    rows = []
    for smp in samples:
        c = smp.cells
        if not len(c) or "state" not in c:
            continue
        regions = [("all tissue", np.ones(len(c), bool))]
        if "region" in c and (c["region"] != "no_matrix").any():
            regions += [
                ("inside hydrogel", (c["region"] == "inside_matrix").to_numpy()),
                ("outside hydrogel", (c["region"] == "outside").to_numpy()),
            ]
        for rname, m in regions:
            sub = c[m]
            whole = int((sub["state"] != "fragment").sum())
            for state in ("intact", "pyknotic", "pale", "fragment"):
                n = int((sub["state"] == state).sum())
                rows.append(
                    {
                        "sample": smp.name,
                        "where": rname,
                        "state": state,
                        "n": n,
                        "share": 100 * n / whole if whole else np.nan,
                        "share unit": "per 100 whole nuclei" if state == "fragment" else "% of whole nuclei",
                    }
                )
    return pd.DataFrame(rows, columns=["sample", "where", "state", "n", "share", "share unit"])


def morphology(samples: list[Sample]) -> pd.DataFrame:
    """Median and interquartile range of nuclear size and shape per state (and in/out of hydrogel)."""
    rows = []
    for smp in samples:
        c = smp.cells
        if not len(c):
            continue
        area_col = next((x for x in ("area_um2", "area_px2") if x in c), None)
        unit = "µm²" if area_col == "area_um2" else "px²"
        groups = [("all", c)]
        if "region" in c and (c["region"] != "no_matrix").any():
            groups += [
                ("inside hydrogel", c[c["region"] == "inside_matrix"]),
                ("outside hydrogel", c[c["region"] == "outside"]),
            ]
        for where, g in groups:
            for state, sub in [
                ("all states", g),
                *[(s, g[g["state"] == s]) for s in ("intact", "pyknotic", "pale", "fragment")],
            ]:
                if not len(sub):
                    continue
                r = {"sample": smp.name, "where": where, "state": state, "n": len(sub)}
                for col, name in (
                    (area_col, f"area ({unit})"),
                    ("circularity", "circularity"),
                    ("eccentricity", "eccentricity"),
                    ("solidity", "solidity"),
                    ("rel_dark", "darkness vs typical"),
                    ("rel_area", "size vs typical"),
                ):
                    if col and col in sub:
                        v = sub[col].to_numpy(float)
                        v = v[np.isfinite(v)]
                        if v.size:
                            q1, med, q3 = np.percentile(v, [25, 50, 75])
                            r[f"{name} median"] = med
                            r[f"{name} IQR"] = f"{q1:.3g}-{q3:.3g}"
                rows.append(r)
    return pd.DataFrame(rows)


def profiles(samples: list[Sample]) -> pd.DataFrame:
    parts = [s.profile.assign(sample=s.name) for s in samples if s.profile is not None and len(s.profile)]
    if not parts:
        return pd.DataFrame()
    df = pd.concat(parts, ignore_index=True)
    return df[["sample", *[c for c in df.columns if c != "sample"]]]


# --------------------------------------------------------------------------------------------- quality


def qc_checks(smp: Sample) -> list[tuple[str, str]]:
    """(level, message) pairs; level is 'ok', 'warn' or 'bad'. Plain language, actionable."""
    S = smp.summary
    out: list[tuple[str, str]] = []
    um = S.get("analysis_um_per_px", S.get("um_per_px"))
    cal = smp.calibrated and um is not None and np.isfinite(um)
    ref_key = "ref_nucleus_area_um2" if "ref_nucleus_area_um2" in S else "ref_nucleus_area_px2"
    ref = S.get(ref_key, np.nan)
    n_whole = S.get("n_whole_nuclei", 0) or 0
    n_obj = S.get("n_objects", 0) or 0

    if not cal:
        out.append(
            (
                "warn",
                "No pixel size given, so lengths are in pixels and densities per million px². "
                "Enter microns per pixel to get µm and per-mm² values that compare across images.",
            )
        )
    else:
        if um > 2.0:
            out.append(
                (
                    "bad",
                    f"Resolution is {um:.2f} µm/px. A nucleus (about 6-10 µm) is only a few pixels wide here, "
                    "so nuclear counts, states and infiltration are not meaningful. Use a 10x or higher "
                    "export (≤ 1 µm/px). Tissue area, hydrogel geometry and collagen % are still usable.",
                )
            )
        elif um > 1.0:
            out.append(
                (
                    "warn",
                    f"Resolution is {um:.2f} µm/px. Nuclei are detected but small ones (fragments, "
                    "pyknotic) are under-resolved; prefer ≤ 0.5 µm/px for cell-state numbers.",
                )
            )
        else:
            out.append(("ok", f"Resolution {um:.2f} µm/px is fine for cell-level measurements."))

    if np.isfinite(ref):
        if cal and (ref < 8 or ref > 250):
            out.append(
                (
                    "bad",
                    f"The typical 'nucleus' is {ref:,.0f} µm²; real nuclei are about 20-100 µm². "
                    "Objects being counted are probably not single nuclei: check the pixel size and stain.",
                )
            )
        elif not cal and ref > 1500 and n_obj < 60:
            out.append(
                (
                    "bad",
                    f"Only {n_obj} objects, each about {ref:,.0f} px²: these are tissue blobs, not single nuclei. "
                    "This looks like a low-magnification overview. Cell-level numbers from it are not "
                    "meaningful; export the region at 10x-40x from QuPath or the scanner software.",
                )
            )
        elif not cal and ref < 12:
            out.append(
                (
                    "bad",
                    f"The typical nucleus is only {ref:.0f} px², so nuclei are 3-4 pixels across. "
                    "Increase the max image side or crop tighter.",
                )
            )
    if 0 < n_whole < 30:
        out.append(
            (
                "warn",
                f"Only {n_whole} whole nuclei: percentages (pyknosis, infiltration) will swing a lot "
                "from a handful of cells.",
            )
        )
    elif n_whole == 0:
        out.append(("bad", "No whole nuclei were found. Check the stain choice and the nuclei sensitivity slider."))
    elif n_whole >= 30:
        out.append(("ok", f"{n_whole:,} whole nuclei measured."))

    src = S.get("matrix_source")
    if "matrix_area_pct_of_tissue" not in S:
        out.append(
            (
                "warn",
                "No hydrogel outline found, so infiltration, distance profile and capsule are blank. "
                "Upload a hand-drawn mask or teach the hydrogel model.",
            )
        )
    else:
        mp = S["matrix_area_pct_of_tissue"]
        if mp > 85:
            out.append(
                (
                    "warn",
                    f"Hydrogel covers {mp:.0f}% of the tissue, so the outline probably swallowed host tissue. "
                    "Check the magenta outline; use a mask or the matrix threshold.",
                )
            )
        elif mp < 1:
            out.append(("warn", f"Hydrogel covers only {mp:.1f}% of the tissue; check the magenta outline."))
        if src == "auto":
            out.append(
                (
                    "warn",
                    "Hydrogel outline was found automatically from stain intensity. For final numbers, "
                    "check it on the overlay or use a hand-drawn mask or a trained region model.",
                )
            )
    if S.get("state_source") == "rules" or "state_source" not in S:
        out.append(
            (
                "warn",
                "Nuclear states come from the built-in rules. Pyknotic, pale and fragment are "
                "morphological proxies; confirm cell death with TUNEL or cleaved caspase-3.",
            )
        )
    pct = S.get("pct_tissue_analyzed")
    if pct is not None and np.isfinite(pct) and pct < 99:
        out.append(
            (
                "warn",
                f"Only {pct:.0f}% of this section's tissue was measured at cell resolution (tile sampling). "
                "Counts are for the sampled part; percentages and densities are estimates.",
            )
        )
    for n in smp.notes:
        if "slide overview" in n.lower():
            out.insert(0, ("bad", n))
            continue
        if any(w in n.lower() for w in ("no matrix", "no hydrogel", "little tissue", "failed", "unreliable")):
            out.append(("warn", n))
    return out


# --------------------------------------------------------------------------------------------- excel


def _readme(samples: list[Sample]) -> pd.DataFrame:
    sheets = [
        ("Key results", "The headline numbers, one row per sample."),
        ("Quality checks", "Warnings about numbers that should not be trusted, per sample. Read this first."),
        (
            "All metrics (long)",
            "Every metric, one row per sample x metric, with unit and definition. "
            "Best for pivot tables, R, pandas or Prism.",
        ),
        ("All metrics (wide)", "Every metric, one row per sample, readable column names with units."),
        (
            "Nuclear states",
            "Counts and % of intact / pyknotic / pale / fragment, overall and inside vs outside hydrogel.",
        ),
        (
            "Distance profile",
            "Nuclear density and pyknosis in 25 µm bands from the hydrogel edge (negative = inside the hydrogel).",
        ),
        ("Morphology", "Median and interquartile range of nuclear size and shape per state."),
        ("Nuclei", "One row per detected nucleus with position, state, distance to the hydrogel edge and shape."),
        ("Metric definitions", "What every metric means."),
    ]
    return pd.DataFrame(sheets, columns=["Sheet", "What it contains"])


def _definitions(samples: list[Sample]) -> pd.DataFrame:
    seen, rows = set(), []
    for smp in samples:
        for k in smp.summary:
            if k in seen:
                continue
            seen.add(k)
            d = describe(k)
            rows.append(
                {
                    "Group": d["group"],
                    "Metric": d["label"],
                    "Unit": d["unit"],
                    "Definition": d["help"],
                    "Column name in CSV": k,
                }
            )
    df = pd.DataFrame(rows)
    if len(df):
        order = {g: i for i, g in enumerate(GROUPS)}
        df = df.sort_values("Group", key=lambda s: s.map(order).fillna(99), kind="stable")
    return df


def qc_table(samples: list[Sample]) -> pd.DataFrame:
    rows = [{"sample": s.name, "level": lvl, "message": msg} for s in samples for lvl, msg in qc_checks(s)]
    return pd.DataFrame(rows, columns=["sample", "level", "message"])


def write_excel(samples: list[Sample], target=None) -> bytes | None:
    """Write the full report workbook. target: path or file-like; None returns the bytes."""
    from openpyxl.styles import Alignment, Font, PatternFill
    from openpyxl.utils import get_column_letter

    nuclei = (
        pd.concat([s.cells.assign(sample=s.name) for s in samples if len(s.cells)], ignore_index=True)
        if any(len(s.cells) for s in samples)
        else pd.DataFrame()
    )
    if len(nuclei):
        nuclei = nuclei[["sample", *[c for c in nuclei.columns if c != "sample"]]].head(1_000_000)
    sheets = {
        "Read me": _readme(samples),
        "Key results": key_results(samples),
        "Quality checks": qc_table(samples),
        "All metrics (long)": tidy(samples).drop(columns=["key"], errors="ignore"),
        "All metrics (wide)": wide(samples),
        "Nuclear states": state_by_region(samples),
        "Distance profile": profiles(samples),
        "Morphology": morphology(samples),
        "Nuclei": nuclei,
        "Metric definitions": _definitions(samples),
    }
    buf = io.BytesIO() if target is None else target
    header_fill = PatternFill("solid", fgColor="E1E0D9")
    with pd.ExcelWriter(buf, engine="openpyxl") as xw:
        for name, df in sheets.items():
            if df is None or not len(df.columns):
                df = pd.DataFrame({"": ["(nothing to report for these samples)"]})
            df.to_excel(xw, sheet_name=name, index=False)
            ws = xw.sheets[name]
            ws.freeze_panes = "B2" if name not in ("Read me", "Metric definitions", "Quality checks") else "A2"
            for cell in ws[1]:
                cell.font = Font(bold=True)
                cell.fill = header_fill
                cell.alignment = Alignment(wrap_text=True, vertical="top")
            for j, col in enumerate(df.columns, start=1):
                letter = get_column_letter(j)
                sample = df[col].head(200)
                width = max([len(str(col))] + [len(fmt_value(v, 2)) for v in sample]) + 2
                ws.column_dimensions[letter].width = min(
                    70 if name in ("Read me", "Metric definitions", "Quality checks") else 28, max(9, width)
                )
                if pd.api.types.is_float_dtype(df[col]):
                    for (c,) in ws.iter_rows(min_row=2, min_col=j, max_col=j):
                        c.number_format = "#,##0.00"
                elif pd.api.types.is_integer_dtype(df[col]):
                    for (c,) in ws.iter_rows(min_row=2, min_col=j, max_col=j):
                        c.number_format = "#,##0"
            if name in ("Read me", "Metric definitions", "Quality checks", "All metrics (long)"):
                for row in ws.iter_rows(min_row=2):
                    for c in row:
                        c.alignment = Alignment(wrap_text=True, vertical="top")
            if name == "Quality checks":
                fills = {"bad": "F6D3D3", "warn": "FDEBC8", "ok": "D7EED7"}
                for row in ws.iter_rows(min_row=2):
                    lvl = row[1].value
                    if lvl in fills:
                        for c in row:
                            c.fill = PatternFill("solid", fgColor=fills[lvl])
    if target is None:
        return buf.getvalue()
    return None
