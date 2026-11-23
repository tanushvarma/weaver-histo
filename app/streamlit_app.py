"""Weaver Lab Histology Analyzer (Streamlit).

Run from the project root:
    streamlit run app/streamlit_app.py
"""

import streamlit as st
import ui_common as ui

from weaver_histo import display_schema as ds
from weaver_histo.storage import default_store

st.set_page_config(
    page_title="Weaver Lab Histology Analyzer",
    page_icon=":material/biotech:",
    layout="wide",
    initial_sidebar_state="expanded",
)
ui.inject_styles()

MODES = [
    "Single Image / Region (PNG, JPG, TIFF)",
    "Whole Slide (VSI or Large Scan)",
    "Saved Runs & Comparison",
]

# Allow Saved Runs 1-click Reload to jump cleanly back to the active dashboard mode
if st.session_state.get("switch_to_mode") in MODES:
    st.session_state["app_mode"] = st.session_state.pop("switch_to_mode")

st.title("Weaver Lab Histology Analyzer")
st.caption(
    "Quantitative foreign-body response (FBR) histomorphometry for 3D-bioprinted hydrogel implants — "
    "fibrotic encapsulation, spatial infiltration gradients, and nuclear chromatin states."
)

store = default_store()
saved_df = store.list_runs()
n_saved = len(saved_df)

with st.sidebar:
    st.markdown("### Quick Start")
    st.caption("Explore every chart, overlay, and export immediately with a bundled implant dataset.")
    demo_preset = st.selectbox(
        "Demo Slide Preset",
        options=["trichrome", "he"],
        format_func=lambda k: "Masson's Trichrome (Capsule)" if k == "trichrome" else "H&E (Chromatin States)",
        key="demo_preset_select",
    )
    if st.button(
        "Load Demo Implant Slide",
        type="primary",
        width="stretch",
        icon=":material/science:",
        key="sidebar_demo_btn",
    ):
        st.session_state["trigger_demo"] = demo_preset
        if st.session_state.get("app_mode") == MODES[2]:
            st.session_state["app_mode"] = MODES[0]

    st.divider()
    mode = st.radio(
        "Workspace",
        MODES,
        format_func=lambda m: f"{m} ({n_saved})" if m == MODES[2] and n_saved else m,
        key="app_mode",
    )

    st.radio(
        "Color Palette",
        options=list(ds.PALETTE_NAMES.keys()),
        format_func=lambda k: ds.PALETTE_NAMES[k],
        key="palette",
        help="Colorblind-Safe uses Okabe–Ito / Paul Tol high-contrast hues paired with distinct marker shapes.",
    )
    st.checkbox(
        "Auto-save completed runs",
        value=False,
        key="auto_save_runs",
        help="Automatically persist each new analysis run into `.weaver_histo_data/`.",
    )
    st.divider()

if mode == MODES[0]:
    import image_mode

    image_mode.render()
elif mode == MODES[1]:
    import slide_mode

    slide_mode.render()
else:
    import saved_runs_view

    saved_runs_view.render()
