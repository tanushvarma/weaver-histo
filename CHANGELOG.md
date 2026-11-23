# Changelog

## Unreleased

- Focus step before analysis: the stained tissue is located (the slide label, the scanner frame, glass, coverslip-edge lines and ink are ignored), each section is cut from the full-resolution image with neighbouring sections whited out, and only those regions are analysed. In the app the zoomed regions are shown before you run, and each can be unticked. Command line: `--focus sections|tissue|none`, `--margin`, `--max-side`.
- Slide overview (macro) images are recognised, and the app says plainly that cell-level numbers cannot come from them.
- Tissue masks no longer count near-black pixels (scanner frame, holder, ink) as tissue.
- Whole-slide mode: the label panel is excluded from section finding; each section is shown zoomed in before analysis; a "Zoom to cells" view re-reads the slide at cell resolution where you click and marks the detected nuclei.
- New nuclear density map: real local density (nuclei/mm², per tissue area, so glass and edges do not dilute it), only the densest part of the tissue is coloured, on a single-hue scale with a labelled colour bar, and hotspots (≥ 2× typical density) are outlined. New metrics: typical, 90th-percentile and peak local density, hotspot area.
- Distance profile: nuclear density and pyknosis in 25 µm bands from the hydrogel edge, inside and outside.
- Readable results: every metric has a plain name, unit, group and definition; key-number cards, grouped tables and quality checks per sample; a cross-sample comparison.
- Nucleus detection: Ruifrok–Johnston H&E vectors; Otsu threshold with percentile and noise guards; touching nuclei are split where the distance map has a real neck between them (`nucleus_split_h_um`, default 0.15 µm), so clustered pairs separate at any angle while elongated nuclei stay whole. The largest-object filter (`max_object_um2`, 600 µm²) applies only to calibrated images.
- Optical density is referenced to the visible glass (`white_reference` = glass) and falls back to pure white when no glass is in view, so a tissue-only crop is not normalised to its own stroma. Whole-slide mode measures one white on the overview and uses it for every tile. After Macenko normalisation, H&E is unmixed with the Macenko reference vectors it was rebuilt from.
- Resolution warnings: an amber banner when nuclei are under ~3 px wide, and a note when they are only 3–6 px wide (counts likely low), including when a region was shrunk to fit "Max Pixels per Region".
- QC zoom on the densest area with the detected nuclei marked; overlay line width scales with image size.
- Local persistence in `.weaver_histo_data/` (or `$WEAVER_HISTO_DATA`; `~/.weaver_histo_data` for an installed package): save, auto-save, reload, rename, delete and compare runs; trained models and manual corrections survive restarts. Saves are atomic; whole-slide runs reload with nuclei placed on the section crop (slide coordinates kept as `slide_x_um` / `slide_y_um`).
- Every chart and widget has a stable, per-sample key (fixes `StreamlitDuplicateElementId` with several samples).
- Excel report (`report.xlsx`) with Read me, Key results, Quality checks, all metrics in long and wide form, nuclear states inside vs outside the hydrogel, distance profile, morphology per state, every nucleus and metric definitions. Also `metrics_long.csv`.

## 0.1.0

- Single-image analysis of H&E and Masson's trichrome images: nuclei, cell-state proxies (intact, pyknotic, pale, fragment), infiltration into the hydrogel, collagen capsule and construct geometry.
- Whole-slide analysis of `.vsi` and other formats through SlideIO, with automatic section detection and two-scale tile sampling.
- Trainable hydrogel pixel classifier and nucleus-state classifier (scikit-learn random forests) that keep earlier examples when retrained.
- Streamlit app for both modes, with CSV and overlay export.
- `weaver-histo` command for batch analysis without the app.
- Regression tests on synthetic slides with planted ground truth.
