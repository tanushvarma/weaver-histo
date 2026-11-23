"""Pre-processing focus: find where the tissue actually is, then zoom in on it.

A scanned image usually holds much more than tissue: glass, a paper label (often with
pink smudges that look like eosin), the black scanner frame, pen marks and coverslip
edges. Analysing all of that wastes the pixel budget and pollutes every measurement
(the frame reads as "very dark tissue", the label as "pale tissue").

This module works on a small preview of the image:

1. Slide area. If the image has a dark scanner frame, it is split into panels by that
   frame. Panels that contain bright glass are kept; the label panel (paper, no glass)
   is dropped. Images without a frame are used whole.
2. Tissue. Inside the slide area, stained tissue is found by colour (pink, purple and,
   for trichrome, blue; saturated; neither black nor glass).
3. Regions. Tissue is grouped into regions: by default one per section, with small
   satellite pieces attached to the nearest large piece, or one region around all
   tissue.

Each region is then cut from the *full-resolution* image, so the analysis spends its
pixels on the tissue instead of the glass, and other sections and the label are
whited out so they do not leak into the crop.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from PIL import Image
from scipy import ndimage as ndi
from skimage import color, morphology

from .sections import tissue_colour_mask

FOCUS_MODES = ("sections", "tissue", "none")


@dataclass
class FocusRegion:
    id: int
    bbox: tuple  # (x0, y0, x1, y1) in full-resolution pixels, x1/y1 exclusive, padding included
    mask: np.ndarray  # bool, preview pixels, same extent as bbox (where this region's tissue is)
    tissue_frac_of_image: float  # share of the whole image covered by this region's tissue

    @property
    def size(self) -> tuple[int, int]:
        return self.bbox[2] - self.bbox[0], self.bbox[3] - self.bbox[1]


@dataclass
class FocusPlan:
    mode: str
    full_shape: tuple  # (H, W) of the full-resolution image
    preview: np.ndarray  # small RGB copy used for detection
    scale: float  # full-resolution px per preview px
    slide_area: np.ndarray  # bool, preview px: glass + tissue, label and frame excluded
    tissue: np.ndarray  # bool, preview px
    regions: list = field(default_factory=list)
    notes: list = field(default_factory=list)
    has_frame: bool = False  # a dark scanner frame / label panel was found

    @property
    def is_overview(self) -> bool:
        """A whole-slide macro photo (frame or label visible, small image): far too coarse for cells."""
        return self.has_frame and max(self.full_shape) <= 6000

    @property
    def zoom(self) -> float:
        """How much larger the tissue appears than in the whole image (long side ratio)."""
        if not self.regions:
            return 1.0
        long_full = max(self.full_shape)
        return long_full / max(max(r.size) for r in self.regions)


def _preview(rgb: np.ndarray, max_side: int) -> tuple[np.ndarray, float]:
    h, w = rgb.shape[:2]
    f = max(h, w) / max_side
    if f <= 1:
        return rgb, 1.0
    small = np.asarray(Image.fromarray(rgb).resize((max(1, round(w / f)), max(1, round(h / f))), Image.BILINEAR))
    return small, w / small.shape[1]


def slide_area(rgb: np.ndarray) -> tuple[np.ndarray, list[str]]:
    """Pixels that belong to the glass slide itself (label panel and scanner frame removed)."""
    notes: list[str] = []
    hsv = color.rgb2hsv(rgb)
    sat, val = hsv[..., 1], hsv[..., 2]
    dark = val < 0.2
    n = dark.size
    if dark.mean() < 0.02:  # no frame: an ordinary micrograph or crop
        return ~dark, notes
    glass = (rgb.min(axis=2) >= 215) & (sat < 0.10)
    panels, k = ndi.label(ndi.binary_opening(~dark, structure=morphology.disk(2)))
    if k == 0:
        return ~dark, notes
    sizes = np.bincount(panels.ravel())
    big = [i for i in range(1, k + 1) if sizes[i] >= 0.02 * n]
    gfrac = {i: float(glass[panels == i].mean()) for i in big}
    best = max(gfrac.values(), default=0.0)
    keep, dropped = [], 0
    for i in big:
        # white label paper can look partly glass-like, so compare with the most glass-like panel
        if gfrac[i] >= max(0.20, 0.5 * best):
            keep.append(i)
        else:
            dropped += 1
    if not keep:  # nothing looks like glass (e.g. a dark-field image): do not throw tissue away
        return ~dark, notes
    area = np.isin(panels, keep)
    area = ndi.binary_fill_holes(area)
    area = ndi.binary_erosion(area, structure=morphology.disk(2))  # drop the panel rim (frame shadow)
    if dropped:
        notes.append(f"Ignored {dropped} panel(s) without glass (slide label / scanner frame).")
    return area, notes


def find_tissue(rgb: np.ndarray, stain: str = "he", area: np.ndarray | None = None) -> np.ndarray:
    """Stained tissue on a preview image (colour-based, so ink, paper and the frame are excluded)."""
    m = tissue_colour_mask(rgb, min_sat=0.06, stain=stain)
    if area is not None:
        m &= area
    m = ndi.binary_opening(m, structure=morphology.disk(1))
    min_px = max(4, int(0.0002 * m.size))
    lab, k = ndi.label(m)
    if k:
        sizes = np.bincount(lab.ravel())
        ok = sizes >= min_px
        ok[0] = False
        m = ok[lab]
    return m


def _group_sections(tissue: np.ndarray, merge_frac: float, attach_frac: float, min_frac: float) -> list[np.ndarray]:
    """One mask per section. Pieces within merge distance are one section; small satellite
    pieces join the nearest large section if they are within attach distance."""
    long_side = max(tissue.shape)
    r = max(2, int(round(merge_frac * long_side)))
    closed = ndi.binary_closing(np.pad(tissue, r), structure=morphology.disk(r))[r:-r, r:-r]
    closed = ndi.binary_fill_holes(closed)
    lab, k = ndi.label(closed)
    if k == 0:
        return []
    area = np.bincount(lab.ravel(), weights=tissue.ravel().astype(float))  # real tissue per piece
    area[0] = 0
    largest = area.max()
    big = [i for i in range(1, k + 1) if area[i] >= 0.2 * largest]
    small = [i for i in range(1, k + 1) if i not in big and area[i] > 0]
    groups = {i: lab == i for i in big}
    if big and small:
        dist = np.stack([ndi.distance_transform_edt(~groups[i]) for i in big])
        nearest = dist.argmin(axis=0)
        mind = dist.min(axis=0)
        for i in small:
            piece = lab == i
            d = float(mind[piece].min())
            if d <= attach_frac * long_side:
                j = big[int(np.bincount(nearest[piece]).argmax())]
                groups[j] |= piece
            elif area[i] >= min_frac * tissue.size:
                groups[i] = piece
    # the closed, hole-filled footprint is kept (not just the coloured pixels): pale hydrogel inside a
    # section can be nearly colourless and must not be whited out later
    min_px = min_frac * tissue.size
    return [g for g in groups.values() if float((g & tissue).sum()) >= min_px]


def _bbox(mask: np.ndarray) -> tuple[int, int, int, int]:
    ys, xs = np.nonzero(mask)
    return int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1


def plan_focus(
    rgb: np.ndarray,
    stain: str = "he",
    mode: str = "sections",
    pad_frac: float = 0.06,
    preview_side: int = 1200,
    merge_frac: float = 0.008,
    attach_frac: float = 0.06,
    min_frac: float = 0.002,
) -> FocusPlan:
    """Decide which part(s) of the image to analyse.

    mode: "sections" = one region per tissue section, "tissue" = one region around all tissue,
    "none" = the whole image. pad_frac is the margin kept around the tissue, as a fraction of the
    region's long side (smaller = tighter zoom)."""
    if mode not in FOCUS_MODES:
        raise ValueError(f"mode must be one of {FOCUS_MODES}")
    H, W = rgb.shape[:2]
    prev, f = _preview(rgb, preview_side)
    area, notes = slide_area(prev)
    tissue = find_tissue(prev, stain, area)
    plan = FocusPlan(
        mode,
        (H, W),
        prev,
        f,
        area,
        tissue,
        notes=notes,
        has_frame=not area.all() and bool((color.rgb2hsv(prev)[..., 2] < 0.2).mean() >= 0.02),
    )
    if plan.is_overview:
        plan.notes.append(
            "This looks like a slide overview (macro) image: the whole slide fits in "
            f"{W}x{H} px, so one nucleus is smaller than a pixel. Tissue area and hydrogel shape can be "
            "measured, but nuclei, cell states and infiltration cannot. Export the sections at 10x-40x "
            "(QuPath: File > Export images, or open the .vsi in whole-slide mode)."
        )
    whole = FocusRegion(1, (0, 0, W, H), np.ones(prev.shape[:2], bool), float(tissue.mean()))

    if mode == "none":
        plan.regions = [whole]
        return plan
    if not tissue.any():
        plan.notes.append("No stained tissue found while focusing; analysing the whole image.")
        plan.regions = [whole]
        return plan
    if tissue.mean() > 0.6:
        plan.notes.append("Tissue fills most of the image; no cropping needed.")
        plan.regions = [whole]
        return plan

    masks = [tissue] if mode == "tissue" else _group_sections(tissue, merge_frac, attach_frac, min_frac)
    if not masks:
        masks = [tissue]
    ph, pw = prev.shape[:2]
    regions = []
    for m in masks:
        x0, y0, x1, y1 = _bbox(m)
        pad = pad_frac * max(x1 - x0, y1 - y0)
        x0, y0 = max(0, int(x0 - pad)), max(0, int(y0 - pad))
        x1, y1 = min(pw, int(np.ceil(x1 + pad))), min(ph, int(np.ceil(y1 + pad)))
        fb = (int(x0 * f), int(y0 * f), min(W, int(np.ceil(x1 * f))), min(H, int(np.ceil(y1 * f))))
        regions.append(FocusRegion(0, fb, m[y0:y1, x0:x1], float(m.sum()) / m.size))
    # reading order: left to right in columns, then top to bottom
    col = max(1, int(0.05 * max(H, W)))
    regions.sort(key=lambda r: (round((r.bbox[0] + r.bbox[2]) / 2 / col), (r.bbox[1] + r.bbox[3]) / 2))
    for k, r in enumerate(regions, start=1):
        r.id = k
    plan.regions = regions
    covered = sum(r.size[0] * r.size[1] for r in regions) / (H * W)
    plan.notes.append(
        f"Focused on {len(regions)} tissue region(s) covering {100 * covered:.0f}% of the image "
        f"(about {plan.zoom:.1f}x zoom on the largest region)."
    )
    return plan


def crop_region(
    rgb: np.ndarray, plan: FocusPlan, region: FocusRegion, max_side: int = 2000, isolate: bool = True
) -> tuple[np.ndarray, float]:
    """Cut a region out of the full-resolution image and fit it to max_side.

    isolate: paint everything that is not this region's tissue (plus a small margin) white,
    so neighbouring sections, the label and the frame cannot enter the analysis.
    Returns (rgb, downscale) where downscale = full-resolution px per returned px."""
    x0, y0, x1, y1 = region.bbox
    crop = rgb[y0:y1, x0:x1]
    if isolate and plan.mode != "none" and not region.mask.all():
        keep = region.mask
        margin = max(2, int(round(0.01 * max(keep.shape))))
        keep = ndi.binary_dilation(keep, structure=morphology.disk(margin))
        keep = ndi.binary_fill_holes(keep)
        keep_full = np.asarray(Image.fromarray(keep.astype(np.uint8) * 255).resize(crop.shape[1::-1], Image.NEAREST))
        keep_full = (keep_full > 127) & (crop.max(axis=2) >= 40)  # also drop coverslip-edge lines and ink
        crop = np.where(keep_full[..., None], crop, np.uint8(255))
    h, w = crop.shape[:2]
    down = 1.0
    if max(h, w) > max_side:
        g = max(h, w) / max_side
        nw, nh = max(1, round(w / g)), max(1, round(h / g))
        crop = np.asarray(Image.fromarray(np.ascontiguousarray(crop)).resize((nw, nh), Image.LANCZOS))
        down = w / nw
    return np.ascontiguousarray(crop), down


def crop_mask(mask: np.ndarray, region: FocusRegion, out_shape: tuple[int, int]) -> np.ndarray:
    """Cut a full-image hand-drawn mask to a region and resize it to the analysed crop."""
    x0, y0, x1, y1 = region.bbox
    m = mask[y0:y1, x0:x1].astype(np.uint8) * 255
    return np.asarray(Image.fromarray(m).resize((out_shape[1], out_shape[0]), Image.NEAREST)) > 127


def draw_plan(plan: FocusPlan, width: int = 2) -> np.ndarray:
    """Preview with ignored areas dimmed, tissue outlined and each region boxed and numbered."""
    import cv2

    out = plan.preview.astype(np.float32).copy()
    out[~plan.slide_area] = 0.35 * out[~plan.slide_area] + 0.65 * 40  # dim label / frame
    out = np.ascontiguousarray(out.astype(np.uint8))
    edge = plan.tissue & ~ndi.binary_erosion(plan.tissue)
    out[edge] = (20, 20, 20)
    f = plan.scale
    scale = max(0.5, min(out.shape[:2]) / 400)
    for r in plan.regions:
        x0, y0, x1, y1 = (int(r.bbox[0] / f), int(r.bbox[1] / f), int(r.bbox[2] / f) - 1, int(r.bbox[3] / f) - 1)
        cv2.rectangle(out, (x0, y0), (x1, y1), (37, 106, 191), width)  # sequential blue 500
        label = f"S{r.id}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, scale, max(1, int(scale * 2)))
        cv2.rectangle(out, (x0, y0), (x0 + tw + 8, y0 + th + 8), (37, 106, 191), -1)
        cv2.putText(
            out,
            label,
            (x0 + 4, y0 + th + 4),
            cv2.FONT_HERSHEY_SIMPLEX,
            scale,
            (255, 255, 255),
            max(1, int(scale * 2)),
            cv2.LINE_AA,
        )
    return out
