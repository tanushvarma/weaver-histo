# Weaver Lab Histology Analyzer (`weaver-histo`)

**Quantitative foreign-body response (FBR) histomorphometry for 3D-bioprinted hydrogel implants** — automated stain deconvolution, calibrated overlays, fibrotic capsule thickness distributions, spatial infiltration gradients, and nuclear chromatin state classification from H&E and Masson's Trichrome slides.

[![CI](https://github.com/tanushvarma/weaver-histo/actions/workflows/ci.yml/badge.svg)](https://github.com/tanushvarma/weaver-histo/actions/workflows/ci.yml) ![Python 3.11 | 3.12](https://img.shields.io/badge/python-3.11%20%7C%203.12-blue) ![Streamlit](https://img.shields.io/badge/UI-Streamlit%20%2B%20Plotly-FF4B4B)

> Developed in the Weaver Lab at Arizona State University. No license is granted yet; contact me before reusing the code.

---

## Interactive App & Visual Highlights

> **1-Click Demo Mode:** Launch the app and click **Load Demo Implant Slide** (Masson's Trichrome or H&E) to immediately explore every KPI card, calibrated histology overlay, interactive Plotly chart, filterable data table, and QuPath-compatible export — no local whole-slide files required.

### Executive KPIs, Context Banner & Key Biological Findings
![Executive KPI strip, Slide Context Banner, and plain-language Key Biological Findings](docs/images/02_executive_kpis_overlay.png)

### Calibrated Histology Overlays & Tissue Composition
Every image renders a **calibrated physical scale bar (`µm`)** and a **colorblind-safe Okabe–Ito / Paul Tol palette** (with a sidebar toggle for **QuPath Classic** colors), synchronized layer toggles (`Combined`, `Tissue Region Overlay`, `Nuclear State Overlay`, `Raw Slide`), opacity slider, and side-by-side comparison.

![Side-by-side Raw vs Annotated Histology Overlay with calibrated scale bar and persistent legend](docs/images/02b_overlay_and_legend.png)

![Tissue Composition Breakdown chart excluding Slide Background from tissue denominators](docs/images/03_tissue_composition.png)

### Spatial Foreign-Body Response & Fibrotic Capsule Analytics
![Spatial Foreign-Body Response Profile across the hydrogel-host interface](docs/images/04_spatial_fbr_profile.png)

![Fibrotic Capsule Thickness Distribution violin/box/strip plot with median and IQR](docs/images/05_capsule_thickness.png)

### Nuclear Chromatin States & Morphology Feature Space
![Nuclear State Distribution by Anatomical Zone](docs/images/06_nuclear_states.png)

![Interactive Nuclear Morphology Feature Space Explorer](docs/images/07_morphology_scatter.png)

---

## Biological Context & What It Measures

Implanted 3D-bioprinted hydrogels elicit a spatially structured **foreign-body response (FBR)** characterized by collagenous encapsulation at the implant wall, cellular migration into the biomaterial scaffold, and localized nuclear stress/degeneration. `weaver-histo` quantifies all four axes in physical units (`µm`, `mm²`, `nuclei/mm²`):

| Compartment / Axis | Canonical Classes & Quantitative Metrics |
|---|---|
| **Tissue Regions** (`PixelClassifier`) | **Native Host Tissue**, **Hydrogel Matrix**, **Fibrotic Capsule** (with **Slide Background** strictly excluded from tissue `%` denominators) |
| **Nuclear States** (`StateClassifier`) | **Intact Nuclei** (viable), **Pyknotic Nuclei** (condensed/stressed), **Karyolytic (Pale) Nuclei** (chromatin lysis), **Nuclear Fragments** (karyorrhectic debris `< 25%` median area) |
| **Spatial Infiltration** | Signed distance (`µm`) from the hydrogel–host interface (`< 0 µm` matrix interior, `0 µm` implant wall, `> 0 µm` capsule/host), median / 90th-percentile / max depth, and Poisson-ribbon density profiles |
| **Fibrotic Encapsulation** (Trichrome) | Local collagen capsule skeleton thickness (`µm`) distribution (median, IQR Q1–Q3, 90th percentile), perimeter coverage (`%`), and capsule area (`mm²`) |
| **Construct Geometry & Spatial Pattern** | Hydrogel wall thickness, area, perimeter, convex-hull void fraction, local tissue-normalized nuclear density heatmaps, hotspot area (`≥ 2×` median), and Clark–Evans `R` |
| **Interactive ML & Transparency** | Trainable Random Forest region and nuclear-state models with out-of-bag / stratified cross-validated **Labeled Confusion Matrices**, per-class Precision/Recall/F1, and `< 10` sample balance alerts |

*Note:* Pyknotic, Karyolytic (Pale), and Nuclear Fragment labels are H&E / Trichrome morphological proxies; confirm definitive apoptosis or necrosis with TUNEL or cleaved caspase-3 immunostaining.

---

## Quickstart

Requires **Python 3.11 or 3.12** (64-bit).

```bash
# 1. Create and activate a virtual environment
python -m venv .venv
source .venv/bin/activate        # Windows PowerShell: .\.venv\Scripts\Activate.ps1

# 2. Install with the interactive Streamlit + Plotly web app (add `all` for SlideIO .vsi support)
pip install -e ".[app]"

# 3. Launch the Streamlit application
streamlit run app/streamlit_app.py
```

Open `http://localhost:8501` and click **Load Demo Implant Slide (Masson's Trichrome)** for an instant interactive walkthrough.

---

## Export Bundle (Publication & QuPath Interoperability)

Every analysis provides 1-click downloads:
- **`summary_metrics.csv`** — publication-ready metrics table with explicit units and human-readable headers.
- **`detection_measurements.tsv`** — QuPath-compatible per-nucleus measurements with micron coordinates.
- **`annotations.geojson`** — QuPath-compatible GeoJSON `FeatureCollection` containing Hydrogel Matrix & Fibrotic Capsule polygons and nuclear detection features.
- **`weaver_histo_report.html`** — self-contained HTML Slide Report embedding KPI cards, Key Biological Findings, calibrated overlay PNG, color legend, and interactive Plotly charts.
- **`weaver_histo_report.xlsx`** — multi-sheet Excel workbook with Quality Checks, grouped tables, spatial profiles, and metric definitions.
- **`annotated_overlays.zip`** — calibrated PNG overlays with burned-in physical scale bars.

---

## Command-Line Interface & Python API

### CLI
```bash
weaver-histo analyze region1.png region2.png --stain trichrome --um-per-px 0.5 --out results
weaver-histo slide "/path/to/construct_04.vsi" --stain he --out results/construct_04
weaver-histo --version
```

### Python API
```python
from weaver_histo import Params, analyze
from weaver_histo.loading import load_image

rgb, downscale = load_image("region.tif")
result = analyze(rgb, Params(stain="trichrome", um_per_px=0.5 * downscale))
print(f"Capsule median: {result.summary['capsule_thickness_median_um']:.1f} µm, Nuclei: {len(result.cells):,}")
```

---

## Tech Stack

- **Web UI & Interactive Visualization:** Streamlit, Plotly (Okabe–Ito / Paul Tol colorblind-safe palettes + distinct marker shapes), Pillow (Unicode scale-bar rendering), Matplotlib
- **Image Processing & Computer Vision:** NumPy, SciPy (`ndimage`, `cKDTree`), scikit-image, OpenCV (`opencv-python-headless`), `tifffile`, SlideIO (optional `.vsi`/WSI reader)
- **Machine Learning & Data Engineering:** scikit-learn (multi-scale Random Forest pixel & nuclear-state classifiers with OOB/CV diagnostics), pandas, OpenPyXL, GeoJSON

---

## Synthetic Ground-Truth Validation

Automated regression tests validate nuclear counts, hydrogel matrix IoU, capsule thickness, resolution invariance (`0.5 µm/px` vs `1.0 µm/px`), tile-seam deduplication, display schema formatting, Plotly figures, and exports:

| Metric (`1.0 µm/px` synthetic benchmark) | H&E Planted | H&E Detected | Trichrome Planted | Trichrome Detected |
|---|---|---|---|---|
| Intact Nuclei | 140 | 143 | 140 | 140 |
| Pyknotic Nuclei | 15 | 15 | 15 | 15 |
| Karyolytic (Pale) Nuclei | 12 | 9 | 0 | 0 |
| Nuclear Fragments | 25 | 25 | 25 | 25 |
| Whole Nuclei Inside Matrix | 25 | 27 | 25 | 25 |
| Hydrogel Matrix IoU | — | 0.891 | — | 0.928 |
| Fibrotic Capsule IoU | — | — | — | 0.985 |

Run tests and linter locally:
```bash
pip install -e ".[app,dev]"
ruff check src/ app/ tests/
pytest -m "not slow" -v
```

The full suite (including slow whole-slide tests) takes about 9 minutes and up to ~2.7 GB of RAM.

---

## Project Layout

```text
app/
  streamlit_app.py        App entry point, 1-click Demo Mode & Palette sidebar
  ui_common.py            Context banner, FBR KPI cards, Key Findings, legends, tables, model diagnostics
  image_mode.py           Single-image / region analysis mode & interactive chart tabs
  slide_mode.py           Whole-slide two-scale mode, click-to-zoom & interactive ML teaching
src/weaver_histo/
  display_schema.py       Single source of truth: canonical labels, definitions, palettes, strict formatters
  charts.py               Publication-grade interactive Plotly charts (Charts 1–5 + Confusion Matrix)
  demo.py                 Bundled synthetic hydrogel-implant demo generator (Trichrome & H&E)
  exports.py              Summary CSV, QuPath TSV/GeoJSON & self-contained HTML Slide Report
  viz.py                  Calibrated scale bars, multi-layer overlays, local density heatmaps
  metrics.py              Nuclear states, infiltration, capsule thickness IQR, tissue composition, spatial profiles
  pipeline.py / slide.py  Single-region & whole-slide two-scale analysis pipelines
  ml.py                   Trainable PixelClassifier & StateClassifier with OOB/CV evaluation metrics
  report.py               Metric catalog, quality checks & multi-sheet Excel report
  focus.py / sections.py  Tissue localization & slide-overview section detection
  stains.py / segment.py  Macenko/Reinhard normalization, stain deconvolution & watershed segmentation
  readers.py / cli.py     SlideIO/Flat image readers & CLI entry point
tests/
  test_display_and_exports.py  Schema, palette, spatial metric, Plotly chart & export tests
  test_pipeline.py / test_slide.py / test_focus_report.py / test_cli.py / test_inputs.py
```

## Citation

See [CITATION.cff](CITATION.cff).
