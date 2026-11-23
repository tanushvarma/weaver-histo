"""1-Click Portfolio Demo Mode dataset generator.

Creates realistic synthetic hydrogel-implant histology images (Masson's Trichrome with
variable-thickness collagen fibrotic capsule, and H&E with distinct chromatin states)
for immediate exploration of every chart, overlay, table, and export without local WSI files.
"""

from __future__ import annotations

import cv2
import numpy as np
from scipy import ndimage as ndi

from .pipeline import Params, Result, analyze
from .readers import SceneInfo, SlideReader
from .slide import SlideParams, SlideResult, analyze_slide

DEMO_PRESETS: dict[str, dict] = {
    "trichrome": {
        "name": "Day 28 Hydrogel Implant (Trichrome)",
        "label": "Masson's Trichrome — Day 28 Hydrogel Implant (with Fibrotic Capsule)",
        "stain": "trichrome",
        "um_per_px": 0.5,
        "description": (
            "Bioprinted hydrogel construct explanted at Day 28, Masson's Trichrome stain. "
            "Features a variable-thickness collagen-rich fibrotic capsule, host tissue interface, "
            "cellular infiltration gradient into the hydrogel wall, and all four nuclear states."
        ),
    },
    "he": {
        "name": "Day 14 Hydrogel Implant (H&E)",
        "label": "H&E — Day 14 Hydrogel Implant (Chromatin & Infiltration States)",
        "stain": "he",
        "um_per_px": 0.5,
        "description": (
            "Bioprinted hydrogel construct explanted at Day 14, H&E stain. "
            "Highlights cellular infiltration across the implant wall alongside Intact, Pyknotic, "
            "Karyolytic (Pale), and Nuclear Fragment populations."
        ),
    },
}

_DEMO_COLOURS = {
    "he": dict(
        bg=(247, 244, 247),
        matrix=(234, 204, 226),
        host=(222, 160, 196),
        capsule=None,
        intact=(98, 60, 146),
        pyknotic=(42, 22, 82),
        pale=(166, 118, 186),
        fragment=(58, 34, 98),
    ),
    "trichrome": dict(
        bg=(247, 243, 243),
        matrix=(226, 198, 208),
        host=(204, 92, 112),
        capsule=(80, 118, 192),
        intact=(56, 40, 76),
        pyknotic=(28, 18, 48),
        pale=(140, 112, 142),
        fragment=(36, 26, 54),
    ),
}


def build_demo_scene(
    stain: str = "trichrome",
    size: int = 920,
    seed: int = 7,
) -> tuple[np.ndarray, float]:
    """Build a realistic biomaterial hydrogel-implant histology image at 0.5 µm/px (460 × 460 µm)."""
    rng = np.random.default_rng(seed)
    c = _DEMO_COLOURS[stain]
    H = W = size

    # Open-pitch spiral bioprinted hydrogel construct (~20 µm wall) with generous room for fibrotic capsule
    theta = np.linspace(0, 2.35 * 2 * np.pi, 4500)
    r = 48 + 86 * theta / (2 * np.pi)
    pts = np.column_stack([W / 2 + r * np.cos(theta), H / 2 + r * np.sin(theta)]).astype(np.int32)
    m = np.zeros((H, W), np.uint8)
    cv2.polylines(m, [pts.reshape(-1, 1, 2)], False, 255, thickness=40)
    matrix = m > 0

    edt_out = ndi.distance_transform_edt(~matrix)
    edt_in = ndi.distance_transform_edt(matrix)

    # Variable-thickness collagen fibrotic capsule (~22–56 px = 11–28 µm, modulated smoothly by angle)
    yy, xx = np.mgrid[:H, :W]
    ang = np.arctan2(yy - H / 2, xx - W / 2)
    cap_mod = 38.0 + 14.0 * np.sin(2.0 * ang + 0.6) + 8.0 * np.cos(3.0 * ang - 0.4)
    cap_mod = np.clip(cap_mod, 18.0, 60.0)

    host_zone = edt_out <= 135
    capsule = np.zeros_like(matrix)
    if c["capsule"] is not None:
        capsule = (edt_out <= cap_mod) & ~matrix
    host = host_zone & ~matrix & ~capsule

    img = np.empty((H, W, 3), np.float32)
    img[:] = c["bg"]
    img[host] = c["host"]
    img[matrix] = c["matrix"]
    if c["capsule"] is not None:
        # Subtle fibrous collagen striation inside capsule
        fibers = 6.0 * np.sin(edt_out * 0.75 + 2.0 * ang)
        img[capsule] = np.array(c["capsule"], np.float32) + fibers[capsule, None]

    # Smooth stain variation + subtle microscopic grain
    low = ndi.gaussian_filter(rng.normal(0, 1, (H, W)), 9) * 8.5
    img += low[..., None] + rng.normal(0, 2.0, (H, W, 1))

    nuclei: list[tuple[str, int, int]] = []
    occupied = np.zeros((H, W), bool)

    def place(zone_mask: np.ndarray, n: int, kind_: str, margin: int = 8, min_sep: int = 12):
        eroded = ndi.binary_erosion(zone_mask, iterations=margin) & ~occupied
        ys, xs = np.nonzero(eroded)
        if len(ys) == 0:
            return
        placed = 0
        tries = 0
        while placed < n and tries < n * 2500:
            tries += 1
            i = int(rng.integers(len(ys)))
            y, x = int(ys[i]), int(xs[i])
            if occupied[max(0, y - min_sep) : y + min_sep + 1, max(0, x - min_sep) : x + min_sep + 1].any():
                continue
            occupied[max(0, y - min_sep) : y + min_sep + 1, max(0, x - min_sep) : x + min_sep + 1] = True
            nuclei.append((kind_, y, x))
            placed += 1

    # Realistic FBR spatial distribution:
    # - High cellularity in peri-implant / capsule zone with elevated stress (pyknotic + pale)
    # - Infiltration gradient inside hydrogel wall (more cells near rim than deep core)
    # - Healthy predominantly intact host tissue further out
    mat_rim = matrix & (edt_in <= 14)
    mat_deep = matrix & (edt_in > 10)
    peri = capsule if capsule.any() else (host & (edt_out <= 45))
    far_host = host & (edt_out > 35)

    # Rare/stressed states first so dense intact nuclei don't crowd them out
    place(peri, 18, "pyknotic", margin=5, min_sep=10)
    place(mat_rim, 9, "pyknotic", margin=5, min_sep=10)
    place(far_host, 10, "pyknotic", margin=7, min_sep=12)

    place(peri, 12, "pale", margin=6, min_sep=12)
    place(far_host, 14, "pale", margin=7, min_sep=12)
    place(mat_rim, 5, "pale", margin=5, min_sep=11)

    place(peri, 20, "fragment", margin=4, min_sep=8)
    place(far_host, 14, "fragment", margin=4, min_sep=9)
    place(mat_rim, 8, "fragment", margin=4, min_sep=8)

    # Viable intact nuclei across all zones
    place(mat_rim, 44, "intact", margin=5, min_sep=11)
    place(mat_deep, 14, "intact", margin=4, min_sep=11)
    place(peri, 72, "intact", margin=5, min_sep=11)
    place(far_host, 145, "intact", margin=7, min_sep=12)

    canvas = np.clip(img, 0, 255).astype(np.uint8).copy()
    for kind_, y, x in nuclei:
        col = tuple(int(v) for v in c[kind_])
        if kind_ in ("intact", "pale"):
            axes = (max(5, int(round(8.2 + rng.normal(0, 0.9)))), max(4, int(round(5.8 + rng.normal(0, 0.7)))))
            angle = float(rng.uniform(0, 180))
            cv2.ellipse(canvas, (x, y), axes, angle, 0, 360, col, -1, cv2.LINE_AA)
        elif kind_ == "pyknotic":
            rad = max(3, int(round(4.4 + rng.normal(0, 0.3))))
            cv2.circle(canvas, (x, y), rad, col, -1, cv2.LINE_AA)
        else:
            cv2.circle(canvas, (x, y), 3, col, -1, cv2.LINE_AA)
    canvas = cv2.GaussianBlur(canvas, (0, 0), 0.75)

    return canvas, float(DEMO_PRESETS[stain]["um_per_px"])


def run_demo_image(stain: str = "trichrome") -> tuple[str, Result]:
    """Run full single-region analysis on the bundled synthetic hydrogel-implant demo preset."""
    preset = DEMO_PRESETS[stain]
    rgb, um_per_px = build_demo_scene(stain=stain)
    params = Params(
        stain=stain,
        um_per_px=um_per_px,
        capsule_search_um=120.0,
        profile_step_um=25.0,
        profile_max_um=175.0,
    )
    res = analyze(rgb, params)
    res.summary = {
        "image": f"{preset['name']}.tif",
        "region_id": 1,
        **res.summary,
        "downscale": 1.0,
        "focus_zoom": 1.0,
    }
    return preset["name"], res


class ArraySlideReader(SlideReader):
    """In-memory SlideReader for Demo Whole-Slide mode (supports Zoom to Cells & Model Teaching)."""

    def __init__(self, arr: np.ndarray, name: str, um_per_px: float):
        from pathlib import Path

        from PIL import Image

        self._pil = Image
        self.path = Path(name)
        self.scene_name = name
        self.scene_index = 0
        self._arr = np.ascontiguousarray(arr)
        self.height_px, self.width_px = self._arr.shape[:2]
        self.um_per_px = float(um_per_px)

    def _read_px(self, x, y, w, h, out_w, out_h):
        crop = self._arr[y : y + h, x : x + w]
        if crop.shape[0] == out_h and crop.shape[1] == out_w:
            return crop
        resamp = self._pil.LANCZOS if out_w < w else self._pil.BILINEAR
        return np.asarray(self._pil.fromarray(crop).resize((out_w, out_h), resamp))

    def scenes(self) -> list[SceneInfo]:
        return [SceneInfo(0, self.scene_name, self.width_px, self.height_px, self.um_per_px, magnification=20.0)]


def run_demo_whole_slide(stain: str = "trichrome") -> tuple[ArraySlideReader, SlideParams, SlideResult]:
    """Create a 2-section synthetic whole slide and run the full two-scale analysis pipeline."""
    preset = DEMO_PRESETS[stain]
    s1, um = build_demo_scene(stain=stain, size=900, seed=7)
    s2, _ = build_demo_scene(stain=stain, size=900, seed=19)
    # Upsample slightly to give rich multi-tile sections (~900 x 900 µm each at 0.5 µm/px)
    s1 = cv2.resize(s1, (1400, 1400), interpolation=cv2.INTER_CUBIC)
    s2 = cv2.resize(s2, (1400, 1400), interpolation=cv2.INTER_CUBIC)
    gap = 260
    bg = _DEMO_COLOURS[stain]["bg"]
    canvas = np.full((1400 + 2 * gap, 2800 + 3 * gap, 3), bg, dtype=np.uint8)
    canvas[gap : gap + 1400, gap : gap + 1400] = s1
    canvas[gap : gap + 1400, 2 * gap + 1400 : 2 * gap + 2800] = s2

    reader = ArraySlideReader(canvas, f"{preset['name']}_WholeSlide.tif", um_per_px=um)
    sp = SlideParams(
        stain=stain,
        analysis_um_per_px=0.5,
        region_um_per_px=1.5,
        tile_um=500.0,
        max_tiles_per_section=None,
        section_merge_frac=0.02,
        params=Params(stain=stain, capsule_search_um=120.0, profile_step_um=25.0, profile_max_um=175.0),
    )
    res = analyze_slide(reader, sp)
    return reader, sp, res
