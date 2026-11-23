"""Single source of truth for human-readable labels, biological definitions,
colorblind-safe palettes, marker shapes, and strict unit/number formatting.

Used across every KPI card, Plotly chart, Matplotlib figure, histology overlay,
legend, interactive data table, and exported report so raw snake_case variable
names and unformatted floats/NaNs never appear in the UI.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

# ------------------------------------------------------------------------------
# Canonical Class Metadata
# ------------------------------------------------------------------------------


@dataclass(frozen=True)
class ClassSpec:
    key: str
    label: str
    short_label: str
    definition: str
    marker: str = "circle"


TISSUE_REGIONS: dict[str, ClassSpec] = {
    "background": ClassSpec(
        key="background",
        label="Slide Background",
        short_label="Background",
        definition="Empty glass / non-tissue area (excluded from tissue % denominators)",
        marker="square",
    ),
    "host_tissue": ClassSpec(
        key="host_tissue",
        label="Native Host Tissue",
        short_label="Host Tissue",
        definition="Surrounding native muscle and stromal tissue",
        marker="circle",
    ),
    "matrix": ClassSpec(
        key="matrix",
        label="Hydrogel Matrix",
        short_label="Hydrogel",
        definition="Implanted biomaterial hydrogel construct wall",
        marker="diamond",
    ),
    "capsule": ClassSpec(
        key="capsule",
        label="Fibrotic Capsule",
        short_label="Capsule",
        definition="Collagen-rich foreign-body encapsulation rim around the implant",
        marker="triangle-up",
    ),
}

NUCLEAR_STATES: dict[str, ClassSpec] = {
    "intact": ClassSpec(
        key="intact",
        label="Intact Nuclei",
        short_label="Intact",
        definition="Normal round/oval nuclei with smooth chromatin (viable)",
        marker="circle",
    ),
    "pyknotic": ClassSpec(
        key="pyknotic",
        label="Pyknotic Nuclei",
        short_label="Pyknotic",
        definition="Shrunken, condensed hyperchromatic nuclei (cellular stress / apoptosis)",
        marker="diamond",
    ),
    "pale": ClassSpec(
        key="pale",
        label="Karyolytic (Pale) Nuclei",
        short_label="Karyolytic (Pale)",
        definition="Normal-sized faint/washed-out nuclei (chromatin lysis)",
        marker="triangle-up",
    ),
    "fragment": ClassSpec(
        key="fragment",
        label="Nuclear Fragments",
        short_label="Fragments",
        definition="Small karyorrhectic nuclear debris (< 25% normal nuclear area)",
        marker="x",
    ),
}

NUCLEAR_STATE_ORDER: tuple[str, ...] = ("intact", "pyknotic", "pale", "fragment")
TISSUE_REGION_ORDER: tuple[str, ...] = ("host_tissue", "matrix", "capsule", "background")
ANALYZED_TISSUE_ORDER: tuple[str, ...] = ("host_tissue", "matrix", "capsule")
ANATOMICAL_ZONE_ORDER: tuple[str, ...] = ("matrix", "capsule", "host_tissue")

ZONE_ALIASES: dict[str, str] = {
    "inside_matrix": "matrix",
    "inside hydrogel": "matrix",
    "matrix": "matrix",
    "capsule": "capsule",
    "fibrotic_capsule": "capsule",
    "outside": "host_tissue",
    "outside hydrogel": "host_tissue",
    "host_tissue": "host_tissue",
    "no_matrix": "no_matrix",
    "all": "all",
    "all tissue": "all",
}

STAIN_LABELS: dict[str, str] = {
    "he": "H&E",
    "trichrome": "Masson's Trichrome",
}

SOURCE_LABELS: dict[str, str] = {
    "rules": "Rule-Based",
    "auto": "Automatic Stain-Based",
    "user_mask": "Hand-Drawn Mask",
    "trained_model": "Trained Model",
}

NORM_LABELS: dict[str, str] = {
    "none": "None",
    "macenko": "Macenko (H&E)",
    "reinhard": "Reinhard LAB",
}


# ------------------------------------------------------------------------------
# Palettes: Okabe-Ito / Paul Tol (Colorblind-Safe) & QuPath Classic
# ------------------------------------------------------------------------------

PALETTE_NAMES: dict[str, str] = {
    "colorblind": "Colorblind-Safe (Default)",
    "qupath": "QuPath Classic",
}

PALETTES: dict[str, dict[str, dict[str, str]]] = {
    "colorblind": {
        "regions": {
            "background": "#CBD5E1",  # Cool Slate Grey
            "host_tissue": "#009E73",  # Okabe-Ito Bluish Green (Teal)
            "matrix": "#882255",  # Paul Tol Wine / Deep Magenta
            "capsule": "#56B4E9",  # Okabe-Ito Sky Blue
        },
        "states": {
            "intact": "#0072B2",  # Okabe-Ito Blue
            "pyknotic": "#D55E00",  # Okabe-Ito Vermilion
            "pale": "#E69F00",  # Okabe-Ito Amber
            "fragment": "#CC79A7",  # Okabe-Ito Reddish Purple
        },
        "accents": {
            "matrix_edge": "#882255",
            "capsule_fill": "#56B4E9",
            "interface_line": "#1E293B",
            "density_primary": "#0072B2",
            "density_ribbon": "rgba(0, 114, 178, 0.16)",
            "matrix_zone_bg": "rgba(136, 34, 85, 0.08)",
            "capsule_zone_bg": "rgba(86, 180, 233, 0.12)",
            "host_zone_bg": "rgba(0, 158, 115, 0.06)",
            "tile_box": "#475569",
        },
    },
    "qupath": {
        "regions": {
            "background": "#969696",  # Neutral Grey
            "host_tissue": "#00AA00",  # QuPath Green
            "matrix": "#FF00FF",  # QuPath Magenta
            "capsule": "#00AAFF",  # QuPath Cyan-Blue
        },
        "states": {
            "intact": "#00C800",  # QuPath Bright Green
            "pyknotic": "#FF0000",  # QuPath Red
            "pale": "#0078FF",  # QuPath Blue
            "fragment": "#FFDC00",  # QuPath Yellow
        },
        "accents": {
            "matrix_edge": "#FF00FF",
            "capsule_fill": "#00DCDC",
            "interface_line": "#1E293B",
            "density_primary": "#0078FF",
            "density_ribbon": "rgba(0, 120, 255, 0.16)",
            "matrix_zone_bg": "rgba(255, 0, 255, 0.07)",
            "capsule_zone_bg": "rgba(0, 170, 255, 0.11)",
            "host_zone_bg": "rgba(0, 170, 0, 0.06)",
            "tile_box": "#475569",
        },
    },
}


def resolve_palette_key(palette: str = "colorblind") -> str:
    if palette in PALETTES:
        return palette
    low = str(palette).strip().lower()
    if "qupath" in low:
        return "qupath"
    return "colorblind"


def hex_to_rgb(hex_color: str) -> tuple[int, int, int]:
    h = hex_color.lstrip("#")
    return (int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16))


def get_palette(palette: str = "colorblind") -> dict[str, dict[str, str]]:
    return PALETTES[resolve_palette_key(palette)]


def state_hex(state: str, palette: str = "colorblind") -> str:
    pal = get_palette(palette)["states"]
    return pal.get(state, "#64748B")


def state_rgb(state: str, palette: str = "colorblind") -> tuple[int, int, int]:
    return hex_to_rgb(state_hex(state, palette))


def region_hex(region: str, palette: str = "colorblind") -> str:
    canonical = ZONE_ALIASES.get(region, region)
    pal = get_palette(palette)["regions"]
    return pal.get(canonical, "#64748B")


def region_rgb(region: str, palette: str = "colorblind") -> tuple[int, int, int]:
    return hex_to_rgb(region_hex(region, palette))


def state_marker(state: str) -> str:
    spec = NUCLEAR_STATES.get(state)
    return spec.marker if spec else "circle"


def state_label(state: str, short: bool = False) -> str:
    spec = NUCLEAR_STATES.get(state)
    if spec:
        return spec.short_label if short else spec.label
    return str(state).replace("_", " ").title()


def state_definition(state: str) -> str:
    spec = NUCLEAR_STATES.get(state)
    return spec.definition if spec else ""


def region_label(region: str, short: bool = False) -> str:
    canonical = ZONE_ALIASES.get(region, region)
    if canonical == "no_matrix":
        return "Unsegmented" if short else "Unsegmented Tissue"
    if canonical == "all":
        return "All Tissue"
    spec = TISSUE_REGIONS.get(canonical)
    if spec:
        return spec.short_label if short else spec.label
    return str(region).replace("_", " ").title()


def region_definition(region: str) -> str:
    canonical = ZONE_ALIASES.get(region, region)
    spec = TISSUE_REGIONS.get(canonical)
    return spec.definition if spec else ""


def class_label(name: str, short: bool = False) -> str:
    """Resolve any tissue region, anatomical zone, or nuclear state key to a human label."""
    if name in NUCLEAR_STATES:
        return state_label(name, short=short)
    if name in TISSUE_REGIONS or name in ZONE_ALIASES:
        return region_label(name, short=short)
    return str(name).replace("_", " ").title()


def stain_label(stain: str) -> str:
    return STAIN_LABELS.get(str(stain).lower(), str(stain))


def source_label(source: str) -> str:
    return SOURCE_LABELS.get(str(source).lower(), str(source).replace("_", " ").title())


def norm_label(norm: str) -> str:
    return NORM_LABELS.get(str(norm).lower(), str(norm).replace("_", " ").title())


# ------------------------------------------------------------------------------
# Strict Number & Unit Formatting (Zero NaN / None / 10-digit float leaks)
# ------------------------------------------------------------------------------

MISSING = "—"


def is_missing(val: Any) -> bool:
    if val is None:
        return True
    if isinstance(val, (float, np.floating)):
        return not np.isfinite(val)
    if isinstance(val, str):
        return val.strip() == "" or val.strip().lower() in ("nan", "none", "null")
    try:
        return bool(pd.isna(val))
    except (TypeError, ValueError):
        return False


def format_int(val: Any) -> str:
    if is_missing(val):
        return MISSING
    return f"{int(round(float(val))):,}"


def format_float(val: Any, decimals: int = 1) -> str:
    if is_missing(val):
        return MISSING
    num = float(val)
    if decimals == 0:
        return f"{num:,.0f}"
    return f"{num:,.{decimals}f}"


def format_distance(val: Any, unit: str = "µm", decimals: int = 1) -> str:
    if is_missing(val):
        return MISSING
    return f"{float(val):,.{decimals}f} {unit}"


def format_area_mm2(val_um2: Any, calibrated: bool = True, decimals: int = 2) -> str:
    """Convert raw µm² (or px²) to mm² (or Mpx²) and format cleanly."""
    if is_missing(val_um2):
        return MISSING
    scaled = float(val_um2) / 1e6
    unit = "mm²" if calibrated else "Mpx²"
    if scaled < 0.01 and scaled > 0:
        return f"{scaled:,.3f} {unit}"
    return f"{scaled:,.{decimals}f} {unit}"


def format_area_um2(val: Any, calibrated: bool = True, decimals: int = 1) -> str:
    if is_missing(val):
        return MISSING
    unit = "µm²" if calibrated else "px²"
    return f"{float(val):,.{decimals}f} {unit}"


def format_density(val: Any, calibrated: bool = True) -> str:
    if is_missing(val):
        return MISSING
    unit = "nuclei/mm²" if calibrated else "nuclei/Mpx²"
    return f"{int(round(float(val))):,} {unit}"


def format_pct(val: Any, n: int | None = None, decimals: int = 1) -> str:
    if is_missing(val):
        return MISSING
    base = f"{float(val):.{decimals}f}%"
    if n is not None:
        return f"{base} (n = {int(n):,})"
    return base


def format_median_iqr(
    median: Any,
    q25: Any = None,
    q75: Any = None,
    unit: str = "µm",
    decimals: int = 1,
    missing_text: str = "N/A — no capsule detected",
) -> str:
    if is_missing(median) or float(median) <= 0:
        return missing_text
    med_str = f"{float(median):,.{decimals}f} {unit}"
    if not is_missing(q25) and not is_missing(q75):
        return f"{med_str} (IQR: {float(q25):,.{decimals}f}–{float(q75):,.{decimals}f} {unit})"
    return med_str


def format_value(val: Any, decimals: int = 1, unit: str = "") -> str:
    """General UI-safe formatter returning em-dash '—' for missing values."""
    if is_missing(val):
        return MISSING
    if isinstance(val, (bool, np.bool_)):
        return "Yes" if val else "No"
    if isinstance(val, str):
        if val in STAIN_LABELS:
            return stain_label(val)
        if val in SOURCE_LABELS:
            return source_label(val)
        if val in NORM_LABELS:
            return norm_label(val)
        if val in NUCLEAR_STATES or val in TISSUE_REGIONS or val in ZONE_ALIASES:
            return class_label(val)
        return val
    num = float(val)
    if decimals == 0:
        s = f"{int(round(num)):,}"
    elif abs(num) >= 1e5:
        s = f"{num:,.0f}"
    else:
        s = f"{num:,.{decimals}f}"
    if unit and unit != "count":
        return f"{s}%" if unit == "%" else f"{s} {unit}"
    return s


# ------------------------------------------------------------------------------
# Per-Nucleus Measurement Table Column Schema
# ------------------------------------------------------------------------------


@dataclass(frozen=True)
class ColumnSpec:
    label: str
    help: str
    decimals: int = 1
    kind: str = "number"  # "number" | "text" | "progress"


def cell_column_schema(calibrated: bool = True, stain: str = "he") -> dict[str, ColumnSpec]:
    u = "µm" if calibrated else "px"
    a_u = "µm²" if calibrated else "px²"
    sig_name = "Hematoxylin OD" if stain == "he" else "Nuclear Optical Density"
    return {
        "section_id": ColumnSpec("Section", "Detected tissue section number", 0, "number"),
        "tile": ColumnSpec("Tile #", "Cell-resolution analysis tile index", 0, "number"),
        "label": ColumnSpec("Nucleus ID", "Unique segmented object identifier", 0, "number"),
        "state": ColumnSpec("Nuclear State", "Morphological nuclear classification", 0, "text"),
        "zone": ColumnSpec("Anatomical Zone", "Tissue compartment containing the nucleus", 0, "text"),
        "region": ColumnSpec("Implant Region", "Inside Hydrogel Matrix vs outside", 0, "text"),
        f"x_{'um' if calibrated else 'px'}": ColumnSpec(f"X Position ({u})", f"Horizontal centroid ({u})", 1, "number"),
        f"y_{'um' if calibrated else 'px'}": ColumnSpec(f"Y Position ({u})", f"Vertical centroid ({u})", 1, "number"),
        f"dist_to_matrix_edge_{'um' if calibrated else 'px'}": ColumnSpec(
            f"Distance from Implant Wall ({u})",
            f"Signed distance to hydrogel boundary (< 0 inside Hydrogel Matrix, > 0 outside) in {u}",
            1,
            "number",
        ),
        f"area_{'um2' if calibrated else 'px2'}": ColumnSpec(
            f"Nuclear Area ({a_u})", f"Total segmented nuclear cross-sectional area ({a_u})", 1, "number"
        ),
        f"core_area_{'um2' if calibrated else 'px2'}": ColumnSpec(
            f"Core Nuclear Area ({a_u})", f"Area of nuclear core above 50% peak intensity ({a_u})", 1, "number"
        ),
        f"perimeter_{'um' if calibrated else 'px'}": ColumnSpec(
            f"Perimeter ({u})", f"Nuclear boundary perimeter ({u})", 1, "number"
        ),
        f"major_axis_{'um' if calibrated else 'px'}": ColumnSpec(
            f"Major Axis ({u})", f"Longest nuclear diameter ({u})", 1, "number"
        ),
        f"minor_axis_{'um' if calibrated else 'px'}": ColumnSpec(
            f"Minor Axis ({u})", f"Shortest nuclear diameter ({u})", 1, "number"
        ),
        "circularity": ColumnSpec("Circularity (0–1)", "Shape compactness (1.0 = perfect circle)", 2, "progress"),
        "solidity": ColumnSpec("Solidity (0–1)", "Ratio of nuclear area to convex hull area", 2, "progress"),
        "eccentricity": ColumnSpec("Eccentricity (0–1)", "Elongation (0 = circular, 1 = elongated)", 2, "progress"),
        "rel_area": ColumnSpec(
            "Relative Size (× Median)", "Core nuclear area divided by slide median nucleus", 2, "number"
        ),
        "rel_dark": ColumnSpec(
            "Relative Darkness (× Median)", "Core optical density divided by slide median nucleus", 2, "number"
        ),
        "mean_signal": ColumnSpec(
            f"{sig_name} (Mean)", "Mean nuclear stain optical density across full object", 2, "number"
        ),
        "core_mean_signal": ColumnSpec(
            f"{sig_name} (Core Mean)", "Mean nuclear stain optical density inside half-peak core", 2, "number"
        ),
        "max_signal": ColumnSpec(f"{sig_name} (Peak)", "Maximum nuclear stain optical density", 2, "number"),
        "std_signal": ColumnSpec(
            "Chromatin Texture (SD)", "Standard deviation of optical density inside nucleus", 3, "number"
        ),
        "state_confidence": ColumnSpec(
            "Model Confidence (%)", "Classifier posterior probability for assigned nuclear state", 1, "progress"
        ),
    }


def format_cell_table(
    cells: pd.DataFrame, calibrated: bool = True, stain: str = "he"
) -> tuple[pd.DataFrame, dict[str, ColumnSpec]]:
    """Return a display-ready copy of the per-nucleus table with clean headers and mapped labels."""
    schema = cell_column_schema(calibrated=calibrated, stain=stain)
    if cells is None or cells.empty:
        return pd.DataFrame(), {}

    preferred = [
        "section_id",
        "label",
        "state",
        "zone",
        f"dist_to_matrix_edge_{'um' if calibrated else 'px'}",
        f"area_{'um2' if calibrated else 'px2'}",
        "mean_signal",
        "circularity",
        "solidity",
        "eccentricity",
        "rel_area",
        "rel_dark",
        f"x_{'um' if calibrated else 'px'}",
        f"y_{'um' if calibrated else 'px'}",
        "state_confidence",
    ]
    cols = [c for c in preferred if c in cells.columns]
    if "zone" not in cols and "region" in cells.columns:
        idx = cols.index("state") + 1 if "state" in cols else 0
        cols.insert(idx, "region")

    df = cells[cols].copy()
    if "state" in df.columns:
        df["state"] = df["state"].map(lambda v: state_label(v) if not is_missing(v) else MISSING)
    if "zone" in df.columns:
        df["zone"] = df["zone"].map(lambda v: region_label(v) if not is_missing(v) else MISSING)
    if "region" in df.columns:
        df["region"] = df["region"].map(lambda v: region_label(v) if not is_missing(v) else MISSING)
    if "state_confidence" in df.columns:
        df["state_confidence"] = df["state_confidence"].astype(float) * 100.0

    rename_map = {}
    out_specs: dict[str, ColumnSpec] = {}
    for c in df.columns:
        spec = schema.get(c)
        if spec:
            rename_map[c] = spec.label
            out_specs[spec.label] = spec
        else:
            nice = c.replace("_", " ").title()
            rename_map[c] = nice
            out_specs[nice] = ColumnSpec(nice, "", 2, "number")

    df = df.rename(columns=rename_map)
    return df, out_specs
