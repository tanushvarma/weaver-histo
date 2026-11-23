# Biomaterial FBR Histology

Quantitative histological assessment of the foreign-body response (FBR) around implanted bioprinted hydrogel constructs on H&E and Masson's trichrome slides.

## Language

### Tissue Compartments

**Slide Background**:
Empty glass and non-tissue area on a slide, excluded from all tissue area denominators.
_Avoid_: Glass, empty space, `background` (in user-facing text)

**Native Host Tissue**:
Surrounding native host muscle, adipose, and stromal tissue outside the implant and its encapsulation rim.
_Avoid_: Tissue, host, `host_tissue` (in user-facing text)

**Hydrogel Matrix**:
The implanted biomaterial hydrogel construct wall and interior scaffold material.
_Avoid_: Construct, gel, implant body, `matrix` (in user-facing text)

**Fibrotic Capsule**:
The collagen-rich foreign-body encapsulation rim formed around the perimeter of the implanted hydrogel.
_Avoid_: Rim, scar, collagen band, `capsule` (in user-facing text)

**Tissue Section**:
One physically separate histological slice present on a multi-section glass slide, analyzed independently.
_Avoid_: Piece, island, blob, ROI

### Nuclear States

**Intact Nucleus**:
A morphologically normal round or oval nucleus with smooth chromatin, serving as the morphological proxy for a viable cell.
_Avoid_: Live cell, healthy nucleus, normal cell, `intact` (in user-facing text)

**Pyknotic Nucleus**:
A shrunken, condensed, hyperchromatic nucleus indicative of cellular stress or apoptosis.
_Avoid_: Dead cell, dark nucleus, `pyknotic` (in user-facing text)

**Karyolytic (Pale) Nucleus**:
A normal-sized, faint, washed-out nucleus indicative of chromatin lysis.
_Avoid_: Ghost nucleus, faint cell, `pale` (in user-facing text)

**Nuclear Fragment**:
Small karyorrhectic nuclear debris measuring less than a quarter of a normal nuclear area.
_Avoid_: Speck, debris particle, `fragment` (in user-facing text)

**Reference Nucleus**:
The slide-wide median intact nucleus (area and chromatin optical density) against which every detected nucleus on that slide is normalized.
_Avoid_: Baseline cell, average nucleus

### Spatial & Quantitative Concepts

**Signed Distance**:
The distance in micrometers (`µm`) from a point or nucleus to the Hydrogel Matrix boundary: negative inside the matrix (infiltration depth), zero at the interface, and positive outward through the Fibrotic Capsule into Native Host Tissue.
_Avoid_: Boundary offset, radial coordinate

**Capsule Thickness**:
The local radial width of the Fibrotic Capsule in micrometers (`µm`), summarized across the implant perimeter by median and interquartile range (IQR).
_Avoid_: Collagen thickness, rim width

**Half-Peak Core**:
The interior sub-region of a detected nucleus whose hematoxylin optical density exceeds half of that nucleus's peak intensity, used for magnification-robust size and chromatin measurements.
_Avoid_: Inner mask, threshold core

**Local Nuclear Density**:
Spatial concentration of detected nuclei expressed in `nuclei / mm²`, evaluated across distance shells or on a smoothed 2D grid.
_Avoid_: Cell count per pixel, cellularity score

**Hotspot**:
A spatially contiguous region where Local Nuclear Density exceeds a high-percentile threshold on the slide, highlighting focal inflammatory or infiltrative clusters.
_Avoid_: Cluster, dense patch

**Clark–Evans R**:
Nearest-neighbor spatial aggregation index comparing observed nuclear spacing to complete spatial randomness (`R < 1` clustered, `R ≈ 1` random, `R > 1` regular).
_Avoid_: Dispersion score, clustering ratio

**Calibration (MPP)**:
Physical pixel size in micrometers per pixel (`µm/px`), converting image pixel measurements to physical lengths and areas.
_Avoid_: Resolution, zoom factor, scale

**Analysis Run**:
A persisted snapshot of one completed slide or image analysis—inputs, parameters, compartment masks, nuclear table, annotations, and summary metrics—reloadable for inspection or cross-run comparison.
_Avoid_: Session, job, export
