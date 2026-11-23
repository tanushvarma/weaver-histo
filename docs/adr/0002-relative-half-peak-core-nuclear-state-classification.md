---
status: accepted
---

# Relative Half-Peak Core Nuclear State Classification

We classify Nuclear States using each nucleus's Half-Peak Core area and chromatin intensity divided by the slide's Reference Nucleus, rather than absolute `µm²` or raw optical density thresholds. Stain batch variations, section thickness, and microscope illumination shift absolute hematoxylin OD by >2× across slides, which breaks fixed cutoffs; relative half-peak core ratios remain stable across both H&E and Masson's trichrome batches.

## Consequences

- Classification reports morphological proxies (Intact, Pyknotic, Karyolytic (Pale), Nuclear Fragment) rather than biochemical viability assays, and UI tooltips must state this explicitly.
- Slides with very few intact nuclei can skew the Reference Nucleus and warrant manual review or a trained `StateClassifier` model.
