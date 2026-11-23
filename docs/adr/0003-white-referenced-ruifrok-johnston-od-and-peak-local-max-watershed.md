---
status: accepted
---

# White-Referenced Ruifrok–Johnston OD and Peak-Local-Max Watershed

Hematoxylin optical density is computed with Ruifrok–Johnston stain deconvolution normalized to each image's 99th-percentile white-glass background (rather than a hardcoded `255`), thresholded adaptively with Otsu/percentile guidance, and split via distance-transform `peak_local_max` watershed (rather than `h_maxima`). Hardcoded `255` white references and fixed high OD thresholds caused severe nuclear under-counting on dim or warm-lit images, while `h_maxima` merged dense inflammatory nuclei into oversized blobs subsequently dropped by `max_area`.

## Consequences

- Detection sensitivity is exposed as a single sidebar slider adjusting the adaptive threshold while preserving watershed splitting.
- Low-resolution overview images where individual nuclei span `< ~3 px` cannot be rescued algorithmically; the UI surfaces an explicit resolution guardrail warning instead of presenting an underestimated count as ground truth.
