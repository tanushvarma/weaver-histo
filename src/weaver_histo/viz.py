"""Histology overlays, calibrated scale bars, density maps, and figures."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage as ndi
from skimage import morphology

from . import display_schema as ds

# Backwards-compatible default RGB mapping (QuPath Classic kept as STATE_COLOURS for legacy callers;
# use ds.state_rgb(state, palette) for active palette-aware rendering).
STATE_COLOURS = {  # RGB
    "intact": (0, 200, 0),
    "pyknotic": (255, 0, 0),
    "pale": (0, 120, 255),
    "fragment": (255, 220, 0),
}
STATE_IDS = {name: i for i, name in enumerate(ds.NUCLEAR_STATE_ORDER)}


def _load_font(size: int) -> ImageFont.ImageFont:
    """Load a crisp TrueType font that supports Unicode 'µ', falling back cleanly."""
    candidates = [
        "/System/Library/Fonts/Supplemental/Arial.ttf",
        "/System/Library/Fonts/Helvetica.ttc",
        "/Library/Fonts/Arial.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
    ]
    for path in candidates:
        try:
            return ImageFont.truetype(path, size=size)
        except OSError:
            continue
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def auto_line_width(shape: tuple[int, ...]) -> int:
    """Auto-scale overlay contour width proportionally to image size so borders stay crisp."""
    h, w = int(shape[0]), int(shape[1])
    return max(1, min(4, int(min(h, w) / 500)))


def qc_zoom_crop(
    result_or_section,
    palette: str = "colorblind",
    crop_px: int = 240,
    out_side: int = 560,
) -> tuple[np.ndarray, int, float | None]:
    """Generate a zoomed-in Nucleus Detection QC crop centered on the densest cellular area.

    Marks detected nuclear outlines + centroid markers cleanly and burns a calibrated scale bar.
    Returns (qc_rgb, n_nuclei_in_crop, fov_um_or_None).
    """
    import cv2

    is_section = hasattr(result_or_section, "region_um_per_px")
    rgb = result_or_section.roi_rgb if is_section else result_or_section.rgb
    um_per_px = result_or_section.region_um_per_px if is_section else result_or_section.params.um_per_px
    cal = um_per_px is not None and np.isfinite(um_per_px) and um_per_px > 0
    s = float(um_per_px) if cal else 1.0
    h, w = rgb.shape[:2]
    half = max(32, min(crop_px // 2, h // 2, w // 2))

    # Pick center: densest cellular hotspot, or median nucleus centroid, or image center
    dens = getattr(result_or_section, "density", None)
    cells = getattr(result_or_section, "cells", None)
    if dens is not None and np.isfinite(dens).any():
        yy, xx = np.unravel_index(np.nanargmax(dens), dens.shape)
        cx, cy = float(xx), float(yy)
    elif cells is not None and len(cells):
        if is_section:
            cx = float(np.median((cells["x_um"] - result_or_section.roi_um[0]) / s))
            cy = float(np.median((cells["y_um"] - result_or_section.roi_um[1]) / s))
        else:
            u = "um" if cal else "px"
            cx = float(np.median(cells[f"x_{u}"] / s))
            cy = float(np.median(cells[f"y_{u}"] / s))
    else:
        cx, cy = w / 2.0, h / 2.0

    x0 = int(np.clip(round(cx - half), 0, max(0, w - 2 * half)))
    y0 = int(np.clip(round(cy - half), 0, max(0, h - 2 * half)))
    x1 = min(w, x0 + 2 * half)
    y1 = min(h, y0 + 2 * half)

    # Render crisp thin 1px overlay without scale bar on the full image, then crop & upscale
    if is_section:
        base_ov = section_overlay(
            result_or_section,
            dot_px=2,
            show_tiles=False,
            show_matrix=True,
            show_cells=False,
            show_collagen=True,
            palette=palette,
            layer_mode="combined",
            opacity=0.35,
            add_scale_bar=False,
        )
    else:
        base_ov = make_overlay(
            result_or_section,
            line_width=1,
            show_matrix=True,
            show_collagen=True,
            show_nuclei=True,
            palette=palette,
            layer_mode="combined",
            opacity=0.45,
            add_scale_bar=False,
        )

    crop = base_ov[y0:y1, x0:x1]
    f = out_side / max(1, max(crop.shape[:2]))
    big = cv2.resize(
        crop,
        (max(1, int(round(crop.shape[1] * f))), max(1, int(round(crop.shape[0] * f)))),
        interpolation=cv2.INTER_LINEAR,
    )
    big = np.ascontiguousarray(big)

    n_in_crop = 0
    if cells is not None and len(cells):
        if is_section:
            xs = ((cells["x_um"] - result_or_section.roi_um[0]) / s).to_numpy(float)
            ys = ((cells["y_um"] - result_or_section.roi_um[1]) / s).to_numpy(float)
        else:
            u = "um" if cal else "px"
            xs = (cells[f"x_{u}"] / s).to_numpy(float)
            ys = (cells[f"y_{u}"] / s).to_numpy(float)
        in_box = (xs >= x0) & (xs < x1) & (ys >= y0) & (ys < y1)
        n_in_crop = int(in_box.sum())
        states = cells["state"].to_numpy()
        for px, py, st_key in zip(xs[in_box], ys[in_box], states[in_box], strict=True):
            bx = int(round((px - x0) * f))
            by = int(round((py - y0) * f))
            col = ds.state_rgb(str(st_key), palette)
            # Crisp white halo + palette centroid marker so every counted nucleus is unmistakable
            cv2.circle(big, (bx, by), 4, (255, 255, 255), -1, cv2.LINE_AA)
            cv2.circle(big, (bx, by), 2, col, -1, cv2.LINE_AA)

    eff_um = (s / f) if cal else None
    big = draw_scale_bar(big, eff_um, position="bottom_right")
    fov_um = float((x1 - x0) * s) if cal else None
    return big, n_in_crop, fov_um


def _outline(mask: np.ndarray, width: int) -> np.ndarray:
    edge = mask & ~ndi.binary_erosion(mask)
    if width > 1:
        edge = ndi.binary_dilation(edge, structure=morphology.disk(width - 1))
    return edge


def _nice_length(x: float) -> float:
    if x <= 0:
        return 1.0
    e = 10 ** np.floor(np.log10(x))
    for m in (5, 2, 1):
        if m * e <= x:
            return float(m * e)
    return float(e)


def draw_scale_bar(
    img: np.ndarray,
    um_per_px: float | None,
    position: str = "bottom_right",
) -> np.ndarray:
    """Draw a calibrated physical scale bar (e.g. '100 µm' or '500 µm') onto an RGB image.

    If um_per_px is None or non-positive, renders an unobtrusive pixel scale bar ('100 px')
    so spatial scale is always clear.
    """
    h, w = img.shape[:2]
    if h < 40 or w < 60:
        return img.copy()

    calibrated = um_per_px is not None and np.isfinite(um_per_px) and um_per_px > 0
    s = float(um_per_px) if calibrated else 1.0
    unit = "µm" if calibrated else "px"

    target_phys = _nice_length(w * s * 0.18)
    bar_px = int(round(target_phys / s))
    bar_px = max(24, min(int(w * 0.35), bar_px))
    # Recompute nice label if clamped
    actual_phys = target_phys
    label = f"{actual_phys / 1000:g} mm" if calibrated and actual_phys >= 1000 else f"{actual_phys:g} {unit}"

    font_size = max(12, min(26, int(round(min(h, w) * 0.026))))
    font = _load_font(font_size)
    bar_h = max(3, int(round(font_size * 0.24)))
    pad_x = max(10, int(round(font_size * 0.65)))
    pad_y = max(6, int(round(font_size * 0.42)))
    margin = max(12, int(round(min(h, w) * 0.025)))

    pil_img = Image.fromarray(img).convert("RGBA")
    overlay = Image.new("RGBA", pil_img.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)

    bbox = draw.textbbox((0, 0), label, font=font)
    tw = bbox[2] - bbox[0]
    th = bbox[3] - bbox[1]

    box_w = max(bar_px, tw) + 2 * pad_x
    box_h = bar_h + th + int(pad_y * 2.4)

    x0 = margin if position == "bottom_left" else max(margin, w - margin - box_w)
    y0 = max(margin, h - margin - box_h)
    x1 = min(w - 2, x0 + box_w)
    y1 = min(h - 2, y0 + box_h)

    radius = max(4, int(round(font_size * 0.35)))
    draw.rounded_rectangle(
        [x0, y0, x1, y1], radius=radius, fill=(255, 255, 255, 224), outline=(15, 23, 42, 60), width=1
    )

    bar_x0 = x0 + (box_w - bar_px) // 2
    bar_y0 = y0 + pad_y
    draw.rectangle([bar_x0, bar_y0, bar_x0 + bar_px, bar_y0 + bar_h], fill=(15, 23, 42, 255))

    text_x = x0 + (box_w - tw) // 2 - bbox[0]
    text_y = bar_y0 + bar_h + max(3, int(pad_y * 0.65)) - bbox[1]
    draw.text((text_x, text_y), label, font=font, fill=(15, 23, 42, 255))

    out = Image.alpha_composite(pil_img, overlay).convert("RGB")
    return np.asarray(out)


def _blend_region_masks(
    base: np.ndarray,
    tissue: np.ndarray,
    matrix: np.ndarray,
    capsule: np.ndarray | None,
    collagen: np.ndarray | None,
    opacity: float,
    palette: str,
    show_host: bool = True,
    show_matrix_fill: bool = True,
    show_capsule: bool = True,
) -> np.ndarray:
    """Alpha-blend canonical tissue region masks onto base RGB (float32)."""
    out = base.astype(np.float32).copy()
    alpha = float(np.clip(opacity, 0.0, 1.0))
    if alpha <= 0:
        return out

    mat_mask = matrix & tissue if tissue is not None else matrix
    cap_mask = None
    if show_capsule:
        if capsule is not None and capsule.any():
            cap_mask = capsule & ~mat_mask
        elif collagen is not None and collagen.any():
            cap_mask = collagen & ~mat_mask

    if show_host and tissue is not None:
        host_mask = tissue & ~mat_mask
        if cap_mask is not None:
            host_mask = host_mask & ~cap_mask
        if host_mask.any():
            col = np.array(ds.region_rgb("host_tissue", palette), np.float32)
            out[host_mask] = (1.0 - alpha * 0.45) * out[host_mask] + (alpha * 0.45) * col

    if show_matrix_fill and mat_mask.any():
        col = np.array(ds.region_rgb("matrix", palette), np.float32)
        out[mat_mask] = (1.0 - alpha * 0.55) * out[mat_mask] + (alpha * 0.55) * col

    if cap_mask is not None and cap_mask.any():
        col = np.array(ds.region_rgb("capsule", palette), np.float32)
        out[cap_mask] = (1.0 - alpha * 0.65) * out[cap_mask] + (alpha * 0.65) * col

    return out


def make_overlay(
    result,
    line_width: int = 1,
    show_matrix: bool = True,
    show_collagen: bool = True,
    show_nuclei: bool = True,
    palette: str = "colorblind",
    layer_mode: str = "combined",
    opacity: float = 0.55,
    add_scale_bar: bool = False,
) -> np.ndarray:
    """Render annotated single-image histology overlay with unified palette and optional scale bar.

    layer_mode:
      - "raw": original tissue image only (with optional scale bar)
      - "regions": translucent Native Host Tissue, Hydrogel Matrix, and Fibrotic Capsule fill + outline
      - "nuclei": nuclear state outlines only
      - "combined": capsule/matrix overlay + nuclear state outlines (respects show_* flags)
    """
    um_per_px = getattr(result.params, "um_per_px", None)
    if layer_mode == "raw":
        out = result.rgb.copy()
        return draw_scale_bar(out, um_per_px) if add_scale_bar else out

    capsule = getattr(result, "capsule", None)
    if layer_mode == "regions":
        out_f = _blend_region_masks(
            result.rgb,
            result.tissue,
            result.matrix,
            capsule,
            result.collagen,
            opacity=opacity,
            palette=palette,
            show_host=True,
            show_matrix_fill=show_matrix,
            show_capsule=show_collagen,
        )
        out = np.clip(out_f, 0, 255).astype(np.uint8)
        if show_matrix and result.matrix.any():
            out[_outline(result.matrix, line_width + 1)] = ds.region_rgb("matrix", palette)
        return draw_scale_bar(out, um_per_px) if add_scale_bar else out

    out_f = result.rgb.astype(np.float32).copy()
    if layer_mode == "combined" and show_collagen:
        cap_source = capsule if (capsule is not None and capsule.any()) else result.collagen
        if cap_source is not None and cap_source.any():
            col = np.array(ds.region_rgb("capsule", palette), np.float32)
            blend = float(np.clip(opacity * 0.72, 0.05, 0.85))
            out_f[cap_source] = (1.0 - blend) * out_f[cap_source] + blend * col

    out = np.clip(out_f, 0, 255).astype(np.uint8)

    if layer_mode == "combined" and show_matrix and result.matrix.any():
        edge = _outline(result.matrix, line_width + 1)
        mat_col = np.array(ds.region_rgb("matrix", palette), np.float32)
        edge_alpha = float(np.clip(opacity + 0.35, 0.35, 1.0))
        out[edge] = np.clip((1.0 - edge_alpha) * out[edge] + edge_alpha * mat_col, 0, 255).astype(np.uint8)

    if layer_mode in ("nuclei", "combined") and show_nuclei and result.labels.max() > 0 and len(result.cells):
        lookup = np.full(result.labels.max() + 1, -1, np.int16)
        lookup[result.cells["label"].to_numpy()] = [STATE_IDS.get(s, -1) for s in result.cells["state"]]
        state_img = lookup[result.labels]
        nuc_alpha = float(np.clip(opacity + 0.40, 0.40, 1.0))
        for name, sid in STATE_IDS.items():
            m = state_img == sid
            if m.any():
                ed = _outline(m, line_width)
                c = np.array(ds.state_rgb(name, palette), np.float32)
                out[ed] = np.clip((1.0 - nuc_alpha) * out[ed] + nuc_alpha * c, 0, 255).astype(np.uint8)

    return draw_scale_bar(out, um_per_px) if add_scale_bar else out


# Single-hue sequential ramp (light = low, dark = high). Blue reads clearly on top of pink/purple stain.
DENSITY_RAMP = ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]
INK = (11, 11, 11)
MUTED = "#898781"


def density_cmap():
    from matplotlib.colors import LinearSegmentedColormap

    return LinearSegmentedColormap.from_list("weaver_density", DENSITY_RAMP)


def _grey_base(rgb: np.ndarray, tissue: np.ndarray | None) -> np.ndarray:
    """Tissue as light grey (so the colour scale is the only colour); glass left white."""
    g = rgb.astype(np.float32).mean(axis=2, keepdims=True)
    grey = np.repeat(0.55 * g + 0.45 * 255, 3, axis=2)
    if tissue is None:
        return grey
    out = rgb.astype(np.float32).copy()
    out[tissue] = grey[tissue]
    return out


def density_overlay(
    rgb: np.ndarray,
    density: np.ndarray,
    tissue: np.ndarray | None = None,
    show_from_pct: float = 50.0,
    opacity: float = 0.85,
    hotspot_outline: bool = True,
) -> tuple[np.ndarray, tuple[float, float]]:
    """Colour only the denser part of the tissue."""
    base = _grey_base(rgb, tissue)
    fin = np.isfinite(density)
    v = density[fin]
    if v.size == 0 or float(v.max()) <= 0:
        return base.astype(np.uint8), (0.0, 0.0)
    lo = float(np.percentile(v, show_from_pct))
    hi = float(np.percentile(v, 99.5))
    if hi <= lo:
        hi = lo + max(1e-6, abs(lo) * 0.01)
    d = np.where(fin, density, -np.inf)
    t = np.clip((d - lo) / (hi - lo), 0, 1)
    shown = fin & (d >= lo) & (d > 0)
    colour = density_cmap()(0.12 + 0.88 * t)[..., :3] * 255
    alpha = (opacity * (0.35 + 0.65 * t))[..., None] * shown[..., None]
    out = base * (1 - alpha) + colour * alpha
    out = out.astype(np.uint8)
    if hotspot_outline:
        med = float(np.median(v))
        if med > 0:
            hot = fin & (d >= 2 * med)
            if hot.any():
                out[_outline(hot, 2)] = INK
    return out, (lo, hi)


def density_figure(
    rgb: np.ndarray,
    density: np.ndarray,
    tissue: np.ndarray | None,
    unit_label: str,
    show_from_pct: float = 50.0,
    opacity: float = 0.85,
    title: str | None = None,
    um_per_px: float | None = None,
) -> Figure:
    """Density overlay with a labelled colour bar in real units and calibrated scale bar."""
    from matplotlib.colors import Normalize
    from matplotlib.lines import Line2D

    img, (lo, hi) = density_overlay(rgb, density, tissue, show_from_pct, opacity)
    if um_per_px is not None:
        img = draw_scale_bar(img, um_per_px)
    h, w = img.shape[:2]
    fig_w = 7.5
    fig, ax = plt.subplots(figsize=(fig_w, max(2.5, fig_w * h / w * 0.92)))
    ax.imshow(img)
    ax.set_axis_off()
    if hi > lo:
        from matplotlib.cm import ScalarMappable
        from matplotlib.colors import LinearSegmentedColormap

        cm = LinearSegmentedColormap.from_list("shown", density_cmap()(np.linspace(0.12, 1.0, 256)))
        cb = fig.colorbar(ScalarMappable(Normalize(lo, hi), cm), ax=ax, fraction=0.035, pad=0.02)
        cb.set_label(f"Local Nuclear Density ({unit_label})", color="#334155", fontsize=9)
        cb.ax.tick_params(labelsize=8, colors="#334155")
        cb.outline.set_visible(False)
        ax.legend(
            handles=[
                Line2D([], [], color=np.array(INK) / 255, lw=2, label="Hotspot (\u2265 2\u00d7 median density)"),
                Line2D([], [], color="#bdbdbd", lw=6, label=f"Grey: below {show_from_pct:.0f}th percentile"),
            ],
            loc="upper center",
            bbox_to_anchor=(0.5, -0.01),
            ncol=2,
            frameon=False,
            fontsize=8,
            labelcolor="#334155",
        )
    else:
        ax.set_title("No nuclei to map", fontsize=9, color=MUTED)
    if title:
        ax.set_title(title, fontsize=10, color="#0f172a", loc="left")
    fig.tight_layout()
    return fig


def density_heatmap(result, sigma_px: float | None = None, alpha: float = 0.85, show_from_pct: float = 50.0):
    """Backwards-compatible wrapper: density overlay image for a single-image Result."""
    dens = getattr(result, "density", None)
    if dens is None or sigma_px is not None:
        from . import metrics

        c = result.cells
        s = result.params.um_per_px or 1.0
        unit = "um" if result.params.um_per_px else "px"
        whole = c[c["state"] != "fragment"] if len(c) else c
        cy = whole[f"y_{unit}"] / s if len(whole) else []
        cx = whole[f"x_{unit}"] / s if len(whole) else []
        from .pipeline import density_sigma

        sig_um = (sigma_px * s) if sigma_px is not None else density_sigma(result.params, result.tissue.shape)
        dens = metrics.local_density(cy, cx, result.tissue, s, sig_um)
    return density_overlay(result.rgb, dens, result.tissue, show_from_pct, alpha)[0]


def zoom_box(img: np.ndarray, cx: float, cy: float, half: float, colour=(0, 114, 178), width: int = 3) -> np.ndarray:
    """Draw the magnifier's footprint on an image."""
    import cv2

    out = np.ascontiguousarray(img.copy())
    p0 = (int(max(0, cx - half)), int(max(0, cy - half)))
    p1 = (int(min(img.shape[1] - 1, cx + half)), int(min(img.shape[0] - 1, cy + half)))
    cv2.rectangle(out, p0, p1, (255, 255, 255), width + 2)
    cv2.rectangle(out, p0, p1, colour, width)
    return out


def zoom_view(img: np.ndarray, cx: float, cy: float, half: float, out_side: int = 720, um_per_px=None) -> np.ndarray:
    """Magnified square crop around (cx, cy), enlarged with sharp pixels, with a calibrated scale bar."""
    import cv2

    h, w = img.shape[:2]
    half = max(4, int(round(half)))
    x0, y0 = int(np.clip(cx - half, 0, max(0, w - 2 * half))), int(np.clip(cy - half, 0, max(0, h - 2 * half)))
    crop = img[y0 : y0 + 2 * half, x0 : x0 + 2 * half]
    f = out_side / max(crop.shape[:2])
    size = (max(1, int(crop.shape[1] * f)), max(1, int(crop.shape[0] * f)))
    big = cv2.resize(crop, size, interpolation=cv2.INTER_NEAREST)
    big = np.ascontiguousarray(big)
    eff_um = (um_per_px / f) if um_per_px else None
    return draw_scale_bar(big, eff_um, position="bottom_left")


def profile_plot(profile, dens_col: str, unit: str) -> Figure:
    """Nuclear density by distance from the hydrogel edge (bars), inside shaded."""
    fig, ax = plt.subplots(figsize=(6, 3))
    if profile is None or not len(profile):
        ax.text(0.5, 0.5, "No hydrogel edge found, so no profile", ha="center", va="center", color=MUTED)
        ax.set_axis_off()
        return fig
    mid = (profile["from"] + profile["to"]) / 2
    width = float((profile["to"] - profile["from"]).iloc[0]) - 2
    ax.axvspan(float(profile["from"].min()), 0, color="#f0efec", zorder=0)
    ax.bar(mid, profile[dens_col], width=width, color="#0072B2", zorder=2)
    ax.axvline(0, color="#334155", lw=1, ls="--", zorder=3)
    top = float(np.nanmax(profile[dens_col])) if len(profile) else 1
    tr = ax.get_xaxis_transform()
    ax.text(0, 1.01, "Hydrogel Matrix \u2190  ", transform=tr, ha="right", va="bottom", fontsize=8, color="#334155")
    ax.text(0, 1.01, "  \u2192 Host / Capsule", transform=tr, ha="left", va="bottom", fontsize=8, color="#334155")
    ax.set_ylim(0, top * 1.05 if top > 0 else 1)
    ax.set_xlabel(f"Distance from Implant Wall ({unit})", fontsize=9, color="#334155")
    ylabel = "Nuclear Density (nuclei/mm²)" if "mm2" in dens_col else "Nuclear Density (nuclei/Mpx²)"
    ax.set_ylabel(ylabel, fontsize=9, color="#334155")
    _tidy_axes(ax)
    fig.tight_layout()
    return fig


def _tidy_axes(ax) -> None:
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#cbd5e1")
    ax.tick_params(colors="#334155", labelsize=8)
    ax.grid(axis="y", color="#e2e8f0", lw=0.6, zorder=0)
    ax.set_axisbelow(True)


def channel_image(arr: np.ndarray, tissue: np.ndarray | None = None) -> np.ndarray:
    a = arr.astype(np.float32)
    ref = a[tissue] if tissue is not None and tissue.any() else a
    hi = float(np.percentile(ref, 99.5)) or 1.0
    return (255 * (1 - np.clip(a / hi, 0, 1))).astype(np.uint8)  # dark = strong stain


def distance_histogram(result) -> Figure:
    fig, ax = plt.subplots(figsize=(5, 3))
    cells = result.cells
    unit = "um" if result.params.um_per_px else "px"
    disp_u = "µm" if result.params.um_per_px else "px"
    col = f"dist_to_matrix_edge_{unit}"
    if len(cells) and cells[col].notna().any():
        whole = cells[cells["state"] != "fragment"]
        ax.hist(whole[col].dropna(), bins=40, color="#0072B2")
        ax.axvline(0, color="#882255", lw=1.5, ls="--")
        ax.set_xlabel(f"Distance from Implant Wall ({disp_u}); < 0 = Hydrogel Matrix")
        ax.set_ylabel("Whole Nuclei (n)")
        _tidy_axes(ax)
    else:
        ax.text(0.5, 0.5, "No hydrogel matrix or nuclei detected", ha="center", va="center", color=MUTED)
        ax.set_axis_off()
    fig.tight_layout()
    return fig


def state_bars(result, palette: str = "colorblind") -> Figure:
    fig, ax = plt.subplots(figsize=(4.5, 3))
    counts = result.cells["state"].value_counts() if len(result.cells) else {}
    names = list(ds.NUCLEAR_STATE_ORDER)
    labels = [ds.state_label(n, short=True) for n in names]
    colors = [np.array(ds.state_rgb(n, palette)) / 255 for n in names]
    ax.bar(labels, [int(counts.get(n, 0)) for n in names], color=colors)
    ax.set_ylabel("Detected Objects (n)")
    _tidy_axes(ax)
    fig.tight_layout()
    return fig


def section_overlay(
    sr,
    dot_px: int = 2,
    show_tiles: bool = True,
    show_matrix: bool = True,
    show_cells: bool = True,
    show_collagen: bool = True,
    only_states=None,
    palette: str = "colorblind",
    layer_mode: str = "combined",
    opacity: float = 0.55,
    add_scale_bar: bool = False,
) -> np.ndarray:
    """Coarse section picture with unified palette, layer modes, and optional calibrated scale bar."""
    import cv2

    s = sr.region_um_per_px
    if layer_mode == "raw":
        out = sr.roi_rgb.copy()
        return draw_scale_bar(out, s) if add_scale_bar else out

    capsule = getattr(sr, "capsule", None)
    if layer_mode == "regions":
        out_f = _blend_region_masks(
            sr.roi_rgb,
            sr.tissue,
            sr.matrix,
            capsule,
            sr.collagen,
            opacity=opacity,
            palette=palette,
            show_host=True,
            show_matrix_fill=show_matrix,
            show_capsule=show_collagen,
        )
        out = np.ascontiguousarray(np.clip(out_f, 0, 255).astype(np.uint8))
        if show_matrix and sr.matrix.any():
            out[_outline(sr.matrix, 2)] = ds.region_rgb("matrix", palette)
        return draw_scale_bar(out, s) if add_scale_bar else out

    out_f = sr.roi_rgb.astype(np.float32).copy()
    if layer_mode == "combined" and show_collagen:
        cap_source = capsule if (capsule is not None and capsule.any()) else sr.collagen
        if cap_source is not None and cap_source.any():
            col = np.array(ds.region_rgb("capsule", palette), np.float32)
            blend = float(np.clip(opacity * 0.72, 0.05, 0.85))
            out_f[cap_source] = (1.0 - blend) * out_f[cap_source] + blend * col

    out = np.ascontiguousarray(np.clip(out_f, 0, 255).astype(np.uint8))
    if layer_mode == "combined" and show_matrix and sr.matrix.any():
        out[_outline(sr.matrix, 2)] = ds.region_rgb("matrix", palette)
    if layer_mode == "combined" and show_tiles:
        for tx, ty, w, h in sr.tiles:
            p0 = (int((tx - sr.roi_um[0]) / s), int((ty - sr.roi_um[1]) / s))
            p1 = (int((tx - sr.roi_um[0] + w) / s), int((ty - sr.roi_um[1] + h) / s))
            cv2.rectangle(out, p0, p1, (71, 85, 105), 1)
    if layer_mode in ("nuclei", "combined") and show_cells and len(sr.cells):
        for state in ds.NUCLEAR_STATE_ORDER:
            if only_states is not None and state not in only_states:
                continue
            col = ds.state_rgb(state, palette)
            sub = sr.cells[sr.cells["state"] == state]
            xs = ((sub["x_um"] - sr.roi_um[0]) / s).to_numpy()
            ys = ((sub["y_um"] - sr.roi_um[1]) / s).to_numpy()
            for x, y in zip(xs, ys, strict=True):
                cv2.circle(out, (int(round(x)), int(round(y))), dot_px, col, -1, cv2.LINE_AA)
    return draw_scale_bar(out, s) if add_scale_bar else out


def slide_overview(res, width: int = 2, add_scale_bar: bool = True) -> np.ndarray:
    from .sections import draw_sections

    img = draw_sections(res.overview_rgb, res.section_outlines, width)
    return draw_scale_bar(img, res.overview_um_per_px) if add_scale_bar else img


def section_distance_plot(sr) -> Figure:
    fig, ax = plt.subplots(figsize=(5, 3))
    c = sr.cells
    if len(c) and c["dist_to_matrix_edge_um"].notna().any():
        whole = c[c["state"] != "fragment"]
        ax.hist(whole["dist_to_matrix_edge_um"].dropna(), bins=40, color="#0072B2")
        ax.axvline(0, color="#882255", lw=1.5, ls="--")
        ax.set_xlabel("Distance from Implant Wall (µm); < 0 = Hydrogel Matrix")
        ax.set_ylabel("Whole Nuclei (n)")
        _tidy_axes(ax)
    else:
        ax.text(0.5, 0.5, "No hydrogel matrix or nuclei detected", ha="center", va="center", color=MUTED)
        ax.set_axis_off()
    fig.tight_layout()
    return fig
