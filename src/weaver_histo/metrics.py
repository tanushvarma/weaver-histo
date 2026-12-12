"""Quantification: per-nucleus features, nuclear-state classes, infiltration,
capsule/fibrosis, construct geometry and spatial statistics."""

from __future__ import annotations

from itertools import pairwise

import numpy as np
import pandas as pd
from scipy import ndimage as ndi
from scipy.spatial import cKDTree
from skimage import measure, morphology

CLASSES = ("intact", "pyknotic", "pale", "fragment")


def nucleus_table(labels: np.ndarray, signal: np.ndarray) -> pd.DataFrame:
    cols = [
        "label",
        "cy",
        "cx",
        "area_px",
        "core_area_px",
        "perimeter_px",
        "major_axis_px",
        "minor_axis_px",
        "eccentricity",
        "solidity",
        "circularity",
        "mean_signal",
        "core_mean_signal",
        "max_signal",
        "std_signal",
    ]
    if labels.max() == 0:
        return pd.DataFrame(columns=cols)

    def std_signal(regionmask, intensity) -> float:
        return float(np.std(intensity[regionmask]))

    # "Core" = pixels at >= half of the object's own peak (95th percentile).
    # A fixed global threshold gives very dark small nuclei a wide halo, which
    # inflates their area and dilutes their mean; the core is not affected by it.
    def core_area(regionmask, intensity) -> float:
        v = intensity[regionmask]
        return float((v >= 0.5 * np.percentile(v, 95)).sum())

    def core_mean_signal(regionmask, intensity) -> float:
        v = intensity[regionmask]
        return float(v[v >= 0.5 * np.percentile(v, 95)].mean())

    t = measure.regionprops_table(
        labels,
        intensity_image=signal,
        properties=(
            "label",
            "area",
            "centroid",
            "perimeter",
            "major_axis_length",
            "minor_axis_length",
            "eccentricity",
            "solidity",
            "intensity_mean",
            "intensity_max",
        ),
        extra_properties=(std_signal, core_area, core_mean_signal),
    )
    df = pd.DataFrame(
        {
            "label": t["label"],
            "cy": t["centroid-0"],
            "cx": t["centroid-1"],
            "area_px": t["area"],
            "core_area_px": t["core_area"],
            "perimeter_px": t["perimeter"],
            "major_axis_px": t["major_axis_length"],
            "minor_axis_px": t["minor_axis_length"],
            "eccentricity": t["eccentricity"],
            "solidity": t["solidity"],
            "mean_signal": t["intensity_mean"],
            "core_mean_signal": t["core_mean_signal"],
            "max_signal": t["intensity_max"],
            "std_signal": t["std_signal"],
        }
    )
    per = np.maximum(df["perimeter_px"].to_numpy(), 1e-6)
    df["circularity"] = np.clip(4 * np.pi * df["area_px"].to_numpy() / per**2, 0, 1)
    return df[cols]


def classify_nuclei(df: pd.DataFrame, p, ref_area_px=None) -> tuple[pd.DataFrame, dict]:
    """Classify nuclei as intact, pyknotic, pale or fragment, relative to the image's typical nucleus."""
    # Size and darkness are measured on each nucleus's half-peak core. fragment: much smaller than
    # typical (karyorrhexis proxy); pyknotic: small, dark, round, compact; pale: normal size but
    # faint (karyolysis proxy); intact: everything else.
    df = df.copy()
    if df.empty:
        df["rel_area"] = df["rel_dark"] = []
        df["state"] = []
        return df, {"ref_area_px": np.nan, "ref_signal": np.nan}
    area = df["core_area_px"].to_numpy(float)
    med_all = float(np.median(area))
    ref_area = float(ref_area_px) if ref_area_px else float(np.median(area[area >= 0.5 * med_all]))
    big = area >= 0.5 * ref_area
    sig = df["core_mean_signal"].to_numpy(float)
    ref_sig = float(np.median(sig[big])) if big.any() else float(np.median(sig))
    rel_area, rel_dark = area / ref_area, sig / max(ref_sig, 1e-6)

    state = np.full(len(df), "intact", dtype=object)
    state[(rel_dark < p.pale_rel_dark) & (rel_area >= p.pyknotic_rel_area)] = "pale"
    pyk = (
        (rel_area < p.pyknotic_rel_area)
        & (rel_dark > p.pyknotic_rel_dark)
        & (df["solidity"].to_numpy() > p.pyknotic_min_solidity)
        & (df["eccentricity"].to_numpy() < p.pyknotic_max_ecc)
    )
    state[pyk] = "pyknotic"
    state[rel_area < p.fragment_rel_area] = "fragment"
    df["rel_area"], df["rel_dark"], df["state"] = rel_area, rel_dark, state
    return df, {"ref_area_px": ref_area, "ref_signal": ref_sig}


def state_summary(df: pd.DataFrame, prefix: str = "") -> dict:
    """Counts and indices. Fragments are not whole cells, so they are reported
    per 100 whole nuclei instead of entering the denominator."""
    n = {c: int((df["state"] == c).sum()) for c in CLASSES} if len(df) else {c: 0 for c in CLASSES}
    whole = n["intact"] + n["pyknotic"] + n["pale"]
    nan = float("nan")
    return {
        f"{prefix}n_whole_nuclei": whole,
        f"{prefix}n_intact": n["intact"],
        f"{prefix}n_pyknotic": n["pyknotic"],
        f"{prefix}n_pale": n["pale"],
        f"{prefix}n_fragments": n["fragment"],
        f"{prefix}intact_nuclei_pct": 100 * n["intact"] / whole if whole else nan,
        f"{prefix}pyknosis_index_pct": 100 * n["pyknotic"] / whole if whole else nan,
        f"{prefix}pale_nuclei_pct": 100 * n["pale"] / whole if whole else nan,
        f"{prefix}fragments_per_100_nuclei": 100 * n["fragment"] / whole if whole else nan,
    }


def signed_distance(matrix: np.ndarray) -> np.ndarray | None:
    """Pixels from the matrix edge: positive outside, negative inside."""
    if not matrix.any():
        return None
    return ndi.distance_transform_edt(~matrix) - ndi.distance_transform_edt(matrix)


def sample_at(img: np.ndarray, cy, cx) -> np.ndarray:
    y = np.clip(np.rint(cy).astype(int), 0, img.shape[0] - 1)
    x = np.clip(np.rint(cx).astype(int), 0, img.shape[1] - 1)
    return img[y, x]


def local_thickness(mask: np.ndarray) -> np.ndarray:
    """Local wall thickness (px) = 2 x distance-to-edge along the skeleton."""
    if not mask.any():
        return np.array([])
    edt = ndi.distance_transform_edt(mask)
    return 2.0 * edt[morphology.skeletonize(mask)]


def construct_geometry(matrix: np.ndarray, s: float, U: str) -> dict:
    out = {}
    if not matrix.any():
        return out
    area = float(matrix.sum())
    edge = matrix & ~ndi.binary_erosion(matrix)
    hull = morphology.convex_hull_image(edge)  # hull of the edge == hull of the shape
    hull_area = float(hull.sum())
    thk = local_thickness(matrix) * s
    n_parts = int(measure.label(matrix).max())
    out[f"matrix_area_{U}2"] = area * s * s
    out[f"matrix_perimeter_{U}"] = float(edge.sum()) * s
    out["matrix_n_pieces"] = n_parts
    out["matrix_void_fraction_in_hull_pct"] = 100 * (1 - area / hull_area) if hull_area else float("nan")
    out[f"matrix_wall_thickness_median_{U}"] = float(np.median(thk)) if thk.size else float("nan")
    out[f"matrix_wall_thickness_p90_{U}"] = float(np.percentile(thk, 90)) if thk.size else float("nan")
    return out


def shell_densities(cells, signed, tissue, matrix, s, U, outside_edges, inside_edges) -> dict[str, float]:
    """Nuclei per mm^2 (per Mpx^2 if uncalibrated) in shells outside/inside the matrix."""
    out = {}
    dens_unit = "per_mm2" if U == "um" else "per_Mpx2"
    d_px = cells["dist_to_matrix_edge_px"].to_numpy()
    for lo, hi in pairwise(outside_edges):
        area_px = float(((signed > lo / s) & (signed <= hi / s) & tissue).sum())
        n = int(((d_px > lo / s) & (d_px <= hi / s)).sum())
        out[f"density_outside_{lo}_{hi}{U}_{dens_unit}"] = n / (area_px * s * s) * 1e6 if area_px else float("nan")
    for lo, hi in pairwise(inside_edges):
        area_px = float(((-signed >= lo / s) & (-signed < hi / s) & matrix).sum())
        n = int(((-d_px >= lo / s) & (-d_px < hi / s) & (d_px < 0)).sum())
        out[f"density_inside_{lo}_{hi}{U}_{dens_unit}"] = n / (area_px * s * s) * 1e6 if area_px else float("nan")
    return out


def capsule_mask_and_thickness(
    collagen: np.ndarray | None,
    matrix: np.ndarray,
    signed: np.ndarray | None,
    s: float,
    search_um: float,
    touch_um: float = 3.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (capsule_mask, thickness_samples_in_units) for collagen touching the matrix edge."""
    empty_mask = np.zeros(matrix.shape, dtype=bool)
    empty_thk = np.array([], dtype=float)
    if collagen is None or signed is None or not matrix.any():
        return empty_mask, empty_thk
    touch_px = max(2.0, touch_um / s)
    layer = collagen & (signed > 0) & (signed <= search_um / s)
    lab, n = ndi.label(layer)
    if n == 0:
        return empty_mask, empty_thk
    touching = np.unique(lab[layer & (signed <= touch_px)])
    touching = touching[touching > 0]
    layer = np.isin(lab, touching)
    if not layer.any():
        return empty_mask, empty_thk
    thk = local_thickness(layer) * s
    return layer, thk


def capsule_metrics(
    collagen, matrix, signed, tissue, s, U, search_um, touch_um=3.0, precomputed=None
) -> dict[str, float]:
    """Thickness, coverage and area of the collagen capsule around the matrix."""
    # The capsule is collagen touching the matrix edge within search_um of it. Thickness is the local
    # width of that layer (2 x distance to its edge, sampled along the skeleton), capped at search_um.
    # Coverage is the share of the matrix edge with collagen right against it.
    out = {}
    tissue_area = float(tissue.sum())
    out["collagen_area_pct_of_tissue"] = (
        100 * float((collagen & tissue).sum()) / tissue_area if tissue_area else float("nan")
    )
    if signed is None or not matrix.any():
        return out
    out["collagen_area_pct_inside_matrix"] = 100 * float((collagen & matrix).sum()) / float(matrix.sum())

    touch_px = max(2.0, touch_um / s)
    zero = {
        f"capsule_thickness_median_{U}": 0.0,
        f"capsule_thickness_mean_{U}": 0.0,
        f"capsule_thickness_q25_{U}": 0.0,
        f"capsule_thickness_q75_{U}": 0.0,
        f"capsule_thickness_p90_{U}": 0.0,
        "capsule_coverage_pct": 0.0,
        f"capsule_area_{U}2": 0.0,
        "capsule_area_pct_of_tissue": 0.0,
    }
    # precomputed = (mask, thickness) from capsule_mask_and_thickness with the same inputs (saves a
    # second labelling + skeletonisation of the capsule)
    if precomputed is not None:
        layer, thk = precomputed
    else:
        layer, thk = capsule_mask_and_thickness(collagen, matrix, signed, s, search_um, touch_um)
    if not layer.any() or not thk.size:
        out.update(zero)
        return out

    edge = matrix & ~ndi.binary_erosion(matrix)
    d_layer = ndi.distance_transform_edt(~layer)
    out[f"capsule_thickness_median_{U}"] = float(np.median(thk))
    out[f"capsule_thickness_mean_{U}"] = float(np.mean(thk))
    out[f"capsule_thickness_q25_{U}"] = float(np.percentile(thk, 25))
    out[f"capsule_thickness_q75_{U}"] = float(np.percentile(thk, 75))
    out[f"capsule_thickness_p90_{U}"] = float(np.percentile(thk, 90))
    out["capsule_coverage_pct"] = 100 * float((d_layer[edge] <= touch_px).mean()) if edge.any() else float("nan")
    cap_area_px = float((layer & tissue).sum())
    out[f"capsule_area_{U}2"] = cap_area_px * s * s
    out["capsule_area_pct_of_tissue"] = 100 * cap_area_px / tissue_area if tissue_area else float("nan")
    return out


def assign_anatomical_zones(
    cy,
    cx,
    matrix: np.ndarray,
    capsule: np.ndarray | None = None,
) -> np.ndarray:
    """Assign each nucleus centroid to 'matrix', 'capsule', 'host_tissue', or 'no_matrix'."""
    cy = np.asarray(cy, float)
    cx = np.asarray(cx, float)
    n = len(cy)
    if n == 0:
        return np.array([], dtype=object)
    if not matrix.any():
        return np.full(n, "no_matrix", dtype=object)
    in_mat = sample_at(matrix, cy, cx).astype(bool)
    zones = np.full(n, "host_tissue", dtype=object)
    if capsule is not None and capsule.any():
        in_cap = sample_at(capsule, cy, cx).astype(bool)
        zones[in_cap & ~in_mat] = "capsule"
    zones[in_mat] = "matrix"
    return zones


def tissue_composition(
    tissue: np.ndarray,
    matrix: np.ndarray,
    capsule: np.ndarray | None,
    s: float,
    U: str = "um",
) -> pd.DataFrame:
    """Area and % of tissue for Native Host Tissue, Hydrogel Matrix, and Fibrotic Capsule.

    Slide Background (~tissue) is explicitly excluded from tissue % denominators.
    """
    area_col = "area_mm2" if U == "um" else "area_Mpx2"
    tissue_px = float(tissue.sum())
    mat_mask = matrix & tissue
    cap_mask = (capsule & tissue & ~mat_mask) if (capsule is not None and capsule.any()) else np.zeros_like(tissue)
    host_mask = tissue & ~mat_mask & ~cap_mask

    rows = []
    for key, mask in (
        ("host_tissue", host_mask),
        ("matrix", mat_mask),
        ("capsule", cap_mask),
    ):
        px = float(mask.sum())
        area_scaled = px * s * s / 1e6
        pct = 100.0 * px / tissue_px if tissue_px > 0 else float("nan")
        rows.append({"key": key, area_col: area_scaled, "pct_of_tissue": pct, "area_px": int(px)})
    return pd.DataFrame(rows)


def zone_densities(
    zones,
    states,
    tissue: np.ndarray,
    matrix: np.ndarray,
    capsule: np.ndarray | None,
    s: float,
    U: str = "um",
) -> dict[str, float]:
    """Whole-nuclear density (nuclei/mm² or nuclei/Mpx²) in Hydrogel Matrix, Capsule, and Host Tissue."""
    dens_unit = "per_mm2" if U == "um" else "per_Mpx2"
    nan = float("nan")
    z = np.asarray(zones, dtype=object)
    st = np.asarray(states, dtype=object)
    whole = st != "fragment"

    mat_mask = matrix & tissue
    cap_mask = (capsule & tissue & ~mat_mask) if (capsule is not None and capsule.any()) else np.zeros_like(tissue)
    host_mask = tissue & ~mat_mask & ~cap_mask

    def _dens(zone_key: str, mask: np.ndarray) -> float:
        area_px = float(mask.sum())
        if area_px <= 0:
            return nan
        n_cells = int((whole & (z == zone_key)).sum())
        return n_cells / (area_px * s * s) * 1e6

    out = {
        f"matrix_nuclei_{dens_unit}": _dens("matrix", mat_mask) if mat_mask.any() else nan,
        f"host_nuclei_{dens_unit}": _dens("host_tissue", host_mask) if host_mask.any() else nan,
    }
    if cap_mask.any():
        out[f"capsule_nuclei_{dens_unit}"] = _dens("capsule", cap_mask)
    return out


def clark_evans(cy, cx, area_px) -> tuple[float, float]:
    """Clark-Evans nearest-neighbour ratio: <1 clustered, ~1 random, >1 regular."""
    n = len(cy)
    if n < 5 or area_px <= 0:
        return float("nan"), float("nan")
    pts = np.column_stack([cy, cx])
    d, _ = cKDTree(pts).query(pts, k=2)
    nn = d[:, 1]
    expected = 0.5 / np.sqrt(n / area_px)
    return float(nn.mean() / expected), float(nn.mean())


def local_density(cy, cx, tissue: np.ndarray, s: float, sigma_um: float = 50.0) -> np.ndarray:
    """Local nuclear density at every tissue pixel: nuclei per mm^2 (per Mpx^2 when s == 1).

    Each nucleus is counted once at its centre and spread with a Gaussian of sigma_um. The count is
    divided by the Gaussian-weighted *tissue* area around each pixel (normalised convolution), so
    glass and holes do not dilute the density and tissue edges are not artificially sparse.
    Pixels outside tissue, or with too little tissue around them to judge, are NaN."""
    H, W = tissue.shape
    sig = max(1.0, sigma_um / s)
    pts = np.zeros((H, W), np.float32)
    cy, cx = np.asarray(cy, float), np.asarray(cx, float)
    ok = np.isfinite(cy) & np.isfinite(cx)
    if ok.any():
        y = np.clip(np.rint(cy[ok]).astype(int), 0, H - 1)
        x = np.clip(np.rint(cx[ok]).astype(int), 0, W - 1)
        np.add.at(pts, (y, x), 1.0)
    num = ndi.gaussian_filter(pts, sig, mode="constant")
    den = ndi.gaussian_filter(tissue.astype(np.float32), sig, mode="constant")
    dens = num / np.maximum(den, 1e-6) / (s * s) * 1e6
    dens[~(tissue & (den > 0.15))] = np.nan
    return dens


def density_stats(dens: np.ndarray, unit: str) -> dict[str, float]:
    """Summary of a local-density map: typical, high and peak density and hotspot area."""
    v = dens[np.isfinite(dens)]
    nan = float("nan")
    if v.size == 0:
        return {
            f"local_density_median_{unit}": nan,
            f"local_density_p90_{unit}": nan,
            f"local_density_max_{unit}": nan,
            "hotspot_area_pct_of_tissue": nan,
        }
    med = float(np.median(v))
    ref = med if med > 0 else float(v.mean())
    return {
        f"local_density_median_{unit}": med,
        f"local_density_p90_{unit}": float(np.percentile(v, 90)),
        f"local_density_max_{unit}": float(v.max()),
        "hotspot_area_pct_of_tissue": 100 * float((v >= 2 * ref).mean()) if ref > 0 else 0.0,
    }


def distance_profile(
    d_px, states, signed: np.ndarray, tissue: np.ndarray, s: float, U: str, step_um: float = 25.0, max_um: float = 200.0
) -> pd.DataFrame:
    """Nuclear density and nuclear state fractions in bands of distance from the hydrogel edge.

    Negative distances are inside the hydrogel. Area per band is the tissue in that band, so each
    row is a real density (nuclei per mm^2, per Mpx^2 when uncalibrated). Fragments are excluded
    from whole-nuclear density and reported separately per band."""
    dens_unit = "per_mm2" if U == "um" else "per_Mpx2"
    area_unit = "mm2" if U == "um" else "Mpx2"
    cols = [
        "from",
        "to",
        "zone",
        "n_nuclei",
        "n_intact",
        "n_pyknotic",
        "n_pale",
        "n_fragment",
        f"tissue_area_{area_unit}",
        f"density_{dens_unit}",
        "intact_pct",
        "pyknosis_index_pct",
        "pale_pct",
        "fragments_per_100",
    ]
    if signed is None:
        return pd.DataFrame(columns=cols)
    d = np.asarray(d_px, float) * s
    st = np.asarray(states, dtype=object)
    whole = st != "fragment"
    dist_um = signed * s
    edges = np.arange(-max_um, max_um + step_um / 2, step_um)
    rows = []
    for lo, hi in pairwise(edges):
        band = (dist_um >= lo) & (dist_um < hi) & tissue
        a = float(band.sum()) * s * s / 1e6
        if a <= 0:
            continue
        in_band = (d >= lo) & (d < hi)
        sel = whole & in_band
        n = int(sel.sum())
        n_int = int((sel & (st == "intact")).sum())
        npyk = int((sel & (st == "pyknotic")).sum())
        npale = int((sel & (st == "pale")).sum())
        nfrag = int((in_band & (st == "fragment")).sum())
        rows.append(
            {
                "from": lo,
                "to": hi,
                "zone": "inside hydrogel" if hi <= 0 else "outside hydrogel",
                "n_nuclei": n,
                "n_intact": n_int,
                "n_pyknotic": npyk,
                "n_pale": npale,
                "n_fragment": nfrag,
                f"tissue_area_{area_unit}": a,
                f"density_{dens_unit}": n / a,
                "intact_pct": 100 * n_int / n if n else float("nan"),
                "pyknosis_index_pct": 100 * npyk / n if n else float("nan"),
                "pale_pct": 100 * npale / n if n else float("nan"),
                "fragments_per_100": 100 * nfrag / n if n else float("nan"),
            }
        )
    return pd.DataFrame(rows, columns=cols)
