"""Command-line interface: batch analysis without the Streamlit app."""

from __future__ import annotations

import argparse
import logging
import sys
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from . import __version__, focus, ml, report, viz
from .loading import load_image
from .pipeline import Params, analyze
from .readers import open_slide
from .slide import SlideParams, analyze_slide

logger = logging.getLogger("weaver_histo")


def _save_png(arr: np.ndarray, path: Path) -> None:
    Image.fromarray(arr).save(path)


def _load_mask(path: Path, shape: tuple[int, int]) -> np.ndarray:
    mask = Image.open(path).convert("L")
    if mask.size != (shape[1], shape[0]):
        logger.info("Resizing mask %s to %dx%d", path.name, shape[1], shape[0])
        mask = mask.resize((shape[1], shape[0]), Image.NEAREST)
    return np.asarray(mask) > 127


def run_analyze(args: argparse.Namespace) -> None:
    """Analyse images and write report.xlsx, summary.csv, metrics_long.csv, nuclei.csv and images.

    With --focus (default: sections) each tissue section is cut from the full-resolution image and
    analysed on its own; label, frame and glass are ignored."""
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rows, samples = [], []
    state_model = ml.StateClassifier.load(args.state_model) if args.state_model else None
    for image in args.images:
        path = Path(image)
        logger.info("Analysing %s", path.name)
        full, load_down = load_image(path, max_side=12000)
        plan = focus.plan_focus(full, args.stain, args.focus, pad_frac=args.margin)
        for n in plan.notes:
            logger.info("%s: %s", path.name, n)
        if len(plan.regions) > 1 or args.focus != "none":
            _save_png(focus.draw_plan(plan), out / f"{path.stem}_focus.png")
        full_mask = _load_mask(Path(args.mask), full.shape[:2]) if args.mask else None
        for reg in plan.regions:
            crop, crop_down = focus.crop_region(full, plan, reg, max_side=args.max_side)
            down = load_down * crop_down
            um = args.um_per_px * down if args.um_per_px else None
            mask = focus.crop_mask(full_mask, reg, crop.shape[:2]) if full_mask is not None else None
            res = analyze(crop, Params(stain=args.stain, um_per_px=um), matrix_mask=mask, state_model=state_model)
            multi = len(plan.regions) > 1
            name = f"{path.stem}_S{reg.id}" if multi else path.stem
            notes = list(res.notes)
            if plan.is_overview and not (args.um_per_px and args.um_per_px <= 2):
                notes += [n for n in plan.notes if "slide overview" in n]
            for note in notes:
                logger.warning("%s: %s", name, note)
            summary = {"image": path.name, "region_id": reg.id, **res.summary, "downscale": down}
            rows.append(summary)
            samples.append(report.Sample(name, summary, res.cells, notes, res.profile, calibrated=um is not None))
            _save_png(viz.make_overlay(res), out / f"{name}_overlay.png")
            _save_png(viz.density_heatmap(res), out / f"{name}_density.png")
    pd.DataFrame(rows).to_csv(out / "summary.csv", index=False)
    cells = [s.cells.assign(sample=s.name) for s in samples if len(s.cells)]
    (pd.concat(cells, ignore_index=True) if cells else pd.DataFrame()).to_csv(out / "nuclei.csv", index=False)
    report.tidy(samples).to_csv(out / "metrics_long.csv", index=False)
    report.write_excel(samples, out / "report.xlsx")
    for s in samples:
        for level, msg in report.qc_checks(s):
            if level == "bad":
                logger.warning("QUALITY %s: %s", s.name, msg)
    logger.info("Wrote %d result(s) to %s (open report.xlsx first)", len(rows), out)


def run_slide(args: argparse.Namespace) -> None:
    """Analyse a whole slide and write summary.csv, nuclei.csv, an overview and one overlay per section."""
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    reader = open_slide(args.slide, um_per_px=args.um_per_px, scene_index=args.scene)
    try:
        sp = SlideParams(stain=args.stain, params=Params(stain=args.stain))
        res = analyze_slide(
            reader,
            sp,
            region_model=ml.PixelClassifier.load(args.region_model) if args.region_model else None,
            state_model=ml.StateClassifier.load(args.state_model) if args.state_model else None,
            progress=lambda f, msg: logger.info("%3.0f%% %s", 100 * f, msg),
        )
    finally:
        reader.close()
    for note in res.notes:
        logger.warning("%s", note)
    res.summary.to_csv(out / "summary.csv", index=False)
    res.cells.to_csv(out / "nuclei.csv", index=False)
    samples = [report.Sample(f"Section {sr.id}", sr.summary, sr.cells, sr.notes, sr.profile) for sr in res.sections]
    report.tidy(samples).to_csv(out / "metrics_long.csv", index=False)
    report.write_excel(samples, out / "report.xlsx")
    _save_png(viz.slide_overview(res), out / "overview.png")
    for sr in res.sections:
        _save_png(viz.section_overlay(sr), out / f"section_{sr.id}_overlay.png")
        if sr.density is not None:
            _save_png(viz.density_overlay(sr.roi_rgb, sr.density, sr.tissue)[0], out / f"section_{sr.id}_density.png")
    logger.info("Wrote %d section(s) to %s", len(res.sections), out)


def build_parser() -> argparse.ArgumentParser:
    """Argument parser for the weaver-histo command."""
    parser = argparse.ArgumentParser(prog="weaver-histo", description=__doc__)
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    parser.add_argument("-v", "--verbose", action="store_true", help="log progress and per-image notes")
    sub = parser.add_subparsers(dest="command", required=True)

    a = sub.add_parser("analyze", help="analyse PNG, JPG or TIFF images")
    a.add_argument("images", nargs="+", metavar="IMAGE")
    a.add_argument("--stain", choices=["he", "trichrome"], required=True)
    a.add_argument("--um-per-px", type=float, help="microns per pixel of the input images")
    a.add_argument("--mask", help="hand-drawn hydrogel mask (white = matrix) applied to every image")
    a.add_argument("--out", required=True, help="output directory")
    a.add_argument(
        "--focus",
        choices=list(focus.FOCUS_MODES),
        default="sections",
        help="zoom in before analysing: one region per tissue section (default), one region around all "
        "tissue, or none (whole image)",
    )
    a.add_argument("--margin", type=float, default=0.05, help="margin around the tissue, fraction (default 0.05)")
    a.add_argument("--max-side", type=int, default=3000, help="max pixels per region, long side (default 3000)")
    a.add_argument("--state-model", help="trained nuclear-state model (.joblib) instead of the built-in rules")
    a.set_defaults(func=run_analyze)

    s = sub.add_parser("slide", help="analyse a whole slide (.vsi, .svs, large TIFF)")
    s.add_argument("slide", metavar="SLIDE")
    s.add_argument("--out", required=True, help="output directory")
    s.add_argument("--stain", choices=["he", "trichrome"], default="he")
    s.add_argument("--um-per-px", type=float, help="override the pixel size stored in the file")
    s.add_argument("--scene", type=int, help="scene index inside the file (default: largest)")
    s.add_argument("--state-model", help="trained nuclear-state model (.joblib)")
    s.add_argument("--region-model", help="trained hydrogel region model (.joblib)")
    s.set_defaults(func=run_slide)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Entry point for the weaver-histo command. Returns the process exit code."""
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO if args.verbose else logging.WARNING, format="%(levelname)s: %(message)s")
    try:
        args.func(args)
    except (OSError, ValueError, RuntimeError, ImportError) as err:
        logger.error("%s", err, exc_info=args.verbose)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
