---
status: accepted
---

# Single Display Schema and Colorblind-Safe Default Palette

All user-facing class names, biological definitions, unit formatters, and class colors are centralized in `src/weaver_histo/display_schema.py`, defaulting to an Okabe–Ito colorblind-safe palette (with an optional QuPath Classic toggle). Scattering labels and hex colors across Plotly charts, OpenCV overlays, and Streamlit tables previously leaked snake_case field names (`host_tissue`, `pyknotic`) and produced red–green collisions between compartments and overlays.

## Consequences

- Every new chart, table, overlay, or exported figure must read labels, units, and colors from `display_schema.py` rather than hardcoding display strings or RGB tuples.
- Missing metrics render as `—` through shared formatters rather than `NaN`, `None`, or unrounded floats.
