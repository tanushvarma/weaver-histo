---
status: accepted
---

# Two-Scale Tiled Whole-Slide Analysis

Whole-slide `.vsi` images are gigapixels wide and cannot be segmented in RAM at full magnification. We segment Tissue Compartments on a coarse downsampled overview (~2 µm/px) to establish Tissue Sections, Signed Distance fields, and Capsule Thickness, then detect and classify nuclei across overlapping high-resolution tiles (~0.5 µm/px) normalized against one global slide-wide Reference Nucleus.

## Considered Options

- **Full-resolution whole-slide loading**: Blows past workstation memory on multi-section `.vsi` slides.
- **Per-tile independent normalization**: Introduces tile-boundary artifacts in Nuclear State proportions because dense inflammatory tiles shift local medians relative to sparse host tiles.

## Consequences

- Compartment masks and nuclear coordinates live at different pixel resolutions and must always be projected through physical `µm` / Calibration (MPP) coordinates.
- Nuclear detection requires two passes over high-resolution tiles (or cached features) so every nucleus is scored against the slide-wide Reference Nucleus.
