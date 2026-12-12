---
status: accepted
---

# Local SQLite and Per-Run Folder Persistence

Completed Analysis Runs are stored locally inside a gitignored `.weaver_histo_data/` directory using a lightweight SQLite index (`runs.db`) paired with per-run folders holding metadata JSON, summary metrics, nuclear tables, GeoJSON annotations, and compressed overlays/masks. This survives browser refreshes and Streamlit restarts and enables multi-run comparison without requiring users to run an external database server or upload unpublished lab microscopy data to the cloud.

## Considered Options

- **Streamlit session state only**: Every page refresh or server restart wiped out finished runs and user corrections.
- **External Postgres / cloud object store**: Unnecessary operational overhead and data-privacy friction for a local lab workstation tool.
