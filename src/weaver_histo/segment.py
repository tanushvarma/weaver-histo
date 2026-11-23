"""Masks and nuclei segmentation."""

from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi
from skimage import filters, morphology, segmentation

from .stains import rgb_to_od


def remove_small(mask: np.ndarray, min_px: float) -> np.ndarray:
    lab, n = ndi.label(mask)
    if n == 0:
        return mask
    keep = np.bincount(lab.ravel()) >= min_px
    keep[0] = False
    return keep[lab]


def fill_small_holes(mask: np.ndarray, max_hole_px: float) -> np.ndarray:
    lab, n = ndi.label(~mask)
    if n == 0:
        return mask
    small = np.bincount(lab.ravel()) <= max_hole_px
    small[0] = False  # label 0 = the mask itself
    return mask | small[lab]


def tissue_mask(rgb, threshold=None, s=1.0, min_area_um2=500.0, fill_hole_um2=200.0) -> tuple[np.ndarray, float]:
    """Everything that is not (near-)white background, including pale hydrogel.
    s = um per pixel (1.0 when uncalibrated, i.e. lengths are then pixels)."""
    min_area_px, fill_hole_px = min_area_um2 / (s * s), fill_hole_um2 / (s * s)
    od = filters.gaussian(rgb_to_od(rgb).sum(axis=2), sigma=max(1.0, 1.0 / s), preserve_range=True)
    # near-black pixels (scanner frame, slide holder, black ink) are never stained tissue; even the
    # darkest hematoxylin stays well above this in at least one channel
    black = ndi.binary_dilation(rgb.max(axis=2) < 40, iterations=2)
    if threshold is not None:
        thr = float(threshold)
    else:
        vals = od[~black] if (~black).sum() > 100 else od
        thr = float(np.clip(filters.threshold_triangle(vals), 0.08, 0.6))
    mask = remove_small((od > thr) & ~black, min_area_px)
    mask = fill_small_holes(mask, fill_hole_px)
    return mask, thr


def _split_markers(dist, comp, n, min_dist_px, saddle_px) -> np.ndarray:
    """Watershed seeds for touching nuclei.

    Candidates are local maxima of the smoothed distance map at least min_dist_px apart. Two
    candidates in the same object are then merged unless the distance map dips by at least
    saddle_px on the straight line between them: two touching round nuclei have a neck between
    their domes, while an elongated nucleus is one ridge with no real dip, so it stays whole."""
    from scipy.spatial import cKDTree
    from skimage.feature import peak_local_max

    markers = np.zeros(dist.shape, np.int32)
    coords = peak_local_max(dist, min_distance=max(1, int(round(min_dist_px))), threshold_abs=1.0, labels=comp)
    if len(coords):
        height = dist[coords[:, 0], coords[:, 1]]
        cid = comp[coords[:, 0], coords[:, 1]]
        order = np.argsort(-height)
        coords, height, cid = coords[order], height[order], cid[order]
        alive = np.ones(len(coords), bool)
        tree = cKDTree(coords)
        reach = 4.0 * max(float(height.max()), min_dist_px)  # only neighbours that can share an object
        for i in range(len(coords)):
            if not alive[i]:
                continue
            for j in tree.query_ball_point(coords[i], r=reach):
                if j <= i or not alive[j] or cid[j] != cid[i]:
                    continue
                steps = int(np.ceil(np.hypot(*(coords[j] - coords[i])))) + 1
                yy = np.rint(np.linspace(coords[i][0], coords[j][0], steps)).astype(int)
                xx = np.rint(np.linspace(coords[i][1], coords[j][1], steps)).astype(int)
                if height[j] - float(dist[yy, xx].min()) < saddle_px:
                    alive[j] = False  # no neck between them: same nucleus
        kept = coords[alive]
        markers[kept[:, 0], kept[:, 1]] = np.arange(1, len(kept) + 1, dtype=np.int32)
    # every object must get at least one seed
    has = np.zeros(n + 1, bool)
    has[comp[markers > 0]] = True
    missing = np.flatnonzero(~has[1:]) + 1
    if missing.size:
        nxt = int(markers.max()) + 1
        for y, x in ndi.maximum_position(dist, comp, index=missing):
            markers[y, x] = nxt
            nxt += 1
    return markers


def segment_nuclei(
    signal,
    tissue,
    thresh_scale=1.0,
    floor=0.18,
    s=1.0,
    min_object_um2=6.0,
    max_object_um2=None,
    smooth_um=0.8,
    split=True,
    split_h_um=0.15,
    min_peak_dist_um=2.4,
    fill_hole_um2=30.0,
    threshold=None,
) -> tuple[np.ndarray, float]:
    """Otsu-based nuclear threshold (with percentile and noise guards) and watershed splitting.

    Length-like settings are in um (px when s == 1), so results do not depend on resolution.
    max_object_um2 drops objects larger than any nucleus (folds, ink); leave it None when the image
    is uncalibrated, because then "um" are pixels and a large nucleus can exceed any fixed value.
    Slide mode passes one threshold so every tile uses the same cutoff.
    Returns (labels int32, threshold used); a given threshold is used as-is."""
    sigma = max(0.4, min(1.5, smooth_um / s))
    min_area_px = max(3.0, min_object_um2 / (s * s))
    max_area_px = (max_object_um2 / (s * s)) if max_object_um2 else None
    sm = filters.gaussian(signal, sigma=sigma, preserve_range=True)

    if threshold is not None:
        thr = float(threshold)
    else:
        vals = sm[tissue]
        if vals.size < 100:
            return np.zeros(signal.shape, np.int32), float(floor)
        med = float(np.median(vals))
        p99 = float(np.percentile(vals, 99))
        if float(np.std(vals)) < 0.015 and p99 - med < 0.05:
            # uniform tissue with no nuclear contrast (sparse nuclei would still lift the 99th percentile)
            return np.zeros(signal.shape, np.int32), float(max(floor, float(np.max(vals)) + 0.05))
        try:
            otsu = float(filters.threshold_otsu(vals))
        except ValueError:
            otsu = floor
        # A few very dark artefacts (ink, folds) can drag Otsu above nearly all nuclei; then move
        # the cutoff halfway back toward the tissue's 95th percentile.
        mad = 1.4826 * float(np.median(np.abs(vals - med)))
        p95 = float(np.percentile(vals, 95))
        base_thr = 0.5 * (otsu + p95) if (otsu > p95 > floor) else otsu
        noise_guard = med + 2.0 * min(mad, 0.06)  # stay above the background's own noise
        thr = max(base_thr * thresh_scale, floor, noise_guard)

    binary = (sm > thr) & tissue
    # gentle opening only when pixels are small enough that it cannot erase a nucleus
    if s <= 0.65:
        binary = ndi.binary_opening(binary, structure=morphology.disk(1))
    binary = fill_small_holes(binary, fill_hole_um2 / (s * s))
    binary = remove_small(binary, min_area_px)
    comp, n = ndi.label(binary)
    if n == 0 or not split:
        labels = comp
    else:
        dist = filters.gaussian(
            ndi.distance_transform_edt(binary), sigma=max(0.5, min(1.5, 0.55 / s)), preserve_range=True
        )
        markers = _split_markers(dist, comp, n, max(2.0, min_peak_dist_um / s), max(0.35, split_h_um / s))
        labels = segmentation.watershed(-dist, markers, mask=binary)

    # area filter after splitting, so split clusters survive and only dust / huge artefacts go
    counts = np.bincount(labels.ravel())
    keep = counts >= min_area_px
    if max_area_px is not None:
        keep &= counts <= max(max_area_px, min_area_px * 10.0)
    keep[0] = False
    labels = np.where(keep[labels], labels, 0)
    labels, _, _ = segmentation.relabel_sequential(labels)
    return labels.astype(np.int32), thr


def matrix_from_signal(
    signal, tissue, nuclei, smooth_px, thresh=None, open_px=3, min_area_px=3000, hole_px=600
) -> tuple[np.ndarray, float | None]:
    """Hydrogel mask from stain intensity. Returns (mask, threshold or None)."""
    # Intensity, not cell density, so cells invading the matrix do not erase it: pale, homogeneous
    # material (low signal once nuclei are ignored) is matrix; strongly stained host tissue is not.
    w = (tissue & ~ndi.binary_dilation(nuclei, iterations=1)).astype(np.float32)
    num = filters.gaussian(signal * w, sigma=smooth_px, preserve_range=True)
    den = filters.gaussian(w, sigma=smooth_px, preserve_range=True)
    sm = num / np.maximum(den, 1e-3)
    valid = tissue & (den > 0.02)
    vals = sm[valid]
    if thresh is None:
        if vals.size < 100 or float(vals.std()) < 1e-6:
            return np.zeros(signal.shape, bool), None
        thresh = float(filters.threshold_otsu(vals))
    m = valid & (sm < thresh)
    m = ndi.binary_opening(m, structure=morphology.disk(max(1, int(open_px))))
    m = fill_small_holes(m, hole_px)
    m = remove_small(m, min_area_px)
    return m, float(thresh)


def collagen_mask(
    collagen, tissue, nuclei, thresh_scale=1.0, floor=0.3, s=1.0, smooth_um=1.0, min_area_um2=30.0
) -> tuple[np.ndarray, float]:
    min_area_px = max(3.0, min_area_um2 / (s * s))
    sm = filters.gaussian(collagen, sigma=max(0.5, smooth_um / s), preserve_range=True)
    vals = sm[tissue]
    if vals.size < 100:
        return np.zeros(collagen.shape, bool), float(floor)
    try:
        otsu = float(filters.threshold_otsu(vals))
    except ValueError:
        otsu = floor
    thr = max(otsu * thresh_scale, floor)
    m = (sm > thr) & tissue & ~ndi.binary_dilation(nuclei, iterations=1)
    return remove_small(m, min_area_px), thr


def refine_edge(signal, mask, tissue, nuclei, s, band_um=8.0, smooth_um=1.5, min_area_px=30.0) -> np.ndarray:
    """Move a mask boundary to the half-maximum of the stain signal across its edge."""
    # A trained or smoothed mask is usually a few pixels off because it never saw the boundary itself.
    # Only pixels within band_um of the edge may change and nuclei are ignored. The mask is returned
    # unchanged if the interior or surroundings cannot be measured.
    if not mask.any():
        return mask
    signal = signal.astype(np.float32)
    if nuclei is not None and nuclei.any() and nuclei.mean() < 0.5:
        # nuclei are dark blobs on top of the material being measured: replace their signal by
        # that of their surroundings (normalised convolution) instead of freezing the old decision
        nuc = ndi.binary_dilation(nuclei, iterations=1)
        w = (~nuc).astype(np.float32)
        sg = max(1.5, 4.0 / s)
        fill = ndi.gaussian_filter(signal * w, sg) / np.maximum(ndi.gaussian_filter(w, sg), 1e-3)
        signal = np.where(nuc, fill, signal)
    sm = ndi.gaussian_filter(signal, max(0.7, smooth_um / s))
    d_in = ndi.distance_transform_edt(mask)
    d_out = ndi.distance_transform_edt(~mask)
    band = max(2.0, band_um / s)
    core_in = mask & (d_in > band)
    core_out = tissue & ~mask & (d_out > band) & (d_out < 4 * band)
    if core_in.sum() < 50 or core_out.sum() < 50:
        return mask
    m_in, m_out = float(np.median(sm[core_in])), float(np.median(sm[core_out]))
    if abs(m_in - m_out) < 1e-4:
        return mask
    mid = 0.5 * (m_in + m_out)
    like_inside = (sm < mid) if m_in < m_out else (sm > mid)
    near = (mask & (d_in <= band)) | (~mask & (d_out <= band))  # edt of a mask is 0 outside it
    new = np.where(near, like_inside, mask)
    new = ndi.binary_opening(new, structure=morphology.disk(1))
    return remove_small(new, min_area_px)
