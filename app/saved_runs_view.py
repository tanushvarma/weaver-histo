"""Saved Runs History, 1-Click Reload, Rename/Delete, and Multi-Run Comparison View."""

from __future__ import annotations

import pandas as pd
import streamlit as st
import ui_common as ui

from weaver_histo import charts
from weaver_histo import display_schema as ds
from weaver_histo.storage import default_store


def render() -> None:
    store = default_store()
    palette = ui.active_palette()
    runs_df = store.list_runs()

    st.subheader("Saved Local Runs & Multi-Run Comparison")
    st.caption(
        "All saved analysis runs, trained classifiers, and manual label corrections persist locally inside "
        "`.weaver_histo_data/` across browser refreshes and app restarts."
    )

    if runs_df.empty:
        st.info(
            "No runs saved locally yet. Analyze an image (or load a Demo Implant Slide) and click "
            "**Save Run Locally** — or enable **Auto-save runs** in the sidebar.",
            icon=":material/bookmark:",
        )
        return

    # 1. Clean Summary Table of Saved Runs
    disp = pd.DataFrame(
        {
            "Run Label": runs_df["label"],
            "Saved On": runs_df["created_at"],
            "Slide / Image": runs_df["slide_name"],
            "Stain": runs_df["stain"].map(ds.stain_label),
            "Whole Nuclei (n)": runs_df["n_whole_nuclei"].astype(int),
            "Intact Nuclei (%)": runs_df["intact_pct"],
            "Capsule Thickness (µm)": runs_df["capsule_thickness_median_um"],
            "Hydrogel Matrix (%)": runs_df["matrix_pct"],
            "Notes": runs_df["notes"].fillna(""),
        }
    )
    st.dataframe(
        disp,
        hide_index=True,
        width="stretch",
        key=ui.widget_key("saved_runs", "history_table"),
        column_config={
            "Whole Nuclei (n)": st.column_config.NumberColumn(format="%d"),
            "Intact Nuclei (%)": st.column_config.ProgressColumn(min_value=0, max_value=100, format="%.1f%%"),
            "Capsule Thickness (µm)": st.column_config.NumberColumn(format="%.1f"),
            "Hydrogel Matrix (%)": st.column_config.ProgressColumn(min_value=0, max_value=100, format="%.1f%%"),
        },
    )

    st.divider()

    # 2. Reload, Rename, or Delete a Saved Run
    st.markdown("#### Manage or Reload a Saved Run")
    run_options = runs_df["run_id"].tolist()
    run_labels = {
        r["run_id"]: (
            f"{r['label']} — {ds.stain_label(r['stain'])} · n = {int(r['n_whole_nuclei']):,} ({r['created_at']})"
        )
        for _, r in runs_df.iterrows()
    }
    selected_id = st.selectbox(
        "Select Saved Run",
        options=run_options,
        format_func=lambda rid: run_labels[rid],
        key=ui.widget_key("saved_runs", "manage_select"),
    )
    sel_row = runs_df[runs_df["run_id"] == selected_id].iloc[0]

    c_prev, c_actions = st.columns([1.05, 1.35])
    with c_prev:
        ov_bytes = store.get_overlay_bytes(selected_id)
        if ov_bytes:
            st.image(ov_bytes, caption=f"Saved Overlay — {sel_row['label']}", width="stretch")

    with c_actions:
        if st.button(
            "Reload into Full Dashboard",
            type="primary",
            width="stretch",
            icon=":material/restore:",
            key=ui.widget_key("saved_runs", f"reload_{selected_id}"),
        ):
            meta, samples, views = store.load_run(selected_id)
            st.session_state["img_samples"] = samples
            st.session_state["img_views"] = views
            st.session_state["img_is_demo"] = False
            st.session_state["reloaded_run_meta"] = meta
            st.session_state["switch_to_mode"] = "Single Image / Region (PNG, JPG, TIFF)"
            st.rerun()

        st.markdown("**Rename Run / Update Notes**")
        new_lbl = st.text_input(
            "New Label",
            value=str(sel_row["label"]),
            key=ui.widget_key("saved_runs", f"rename_lbl_{selected_id}"),
        )
        new_notes = st.text_input(
            "Notes",
            value=str(sel_row["notes"] or ""),
            key=ui.widget_key("saved_runs", f"rename_notes_{selected_id}"),
        )
        if st.button(
            "Save Changes",
            width="stretch",
            key=ui.widget_key("saved_runs", f"rename_btn_{selected_id}"),
        ):
            try:
                store.rename_run(selected_id, new_lbl, new_notes)
                st.success(f"Updated label to **{new_lbl}**.")
                st.rerun()
            except ValueError as e:
                st.error(str(e))

        st.markdown("**Delete Run**")
        confirm_del = st.checkbox(
            f"Confirm permanent deletion of '{sel_row['label']}'",
            value=False,
            key=ui.widget_key("saved_runs", f"del_confirm_{selected_id}"),
        )
        if st.button(
            "Delete Saved Run",
            disabled=not confirm_del,
            icon=":material/delete:",
            key=ui.widget_key("saved_runs", f"del_btn_{selected_id}"),
        ):
            store.delete_run(selected_id)
            st.success("Deleted saved run.")
            st.rerun()

    # 3. Multi-Run Comparison Panel
    st.divider()
    st.markdown("#### Multi-Run Comparison")
    if len(runs_df) < 2:
        st.info("Save at least 2 runs to unlock side-by-side KPI comparison and grouped comparison charts.")
        return

    default_pick = run_options[: min(4, len(run_options))]
    cmp_ids = st.multiselect(
        "Choose 2 or More Runs to Compare",
        options=run_options,
        default=default_pick,
        format_func=lambda rid: str(runs_df.loc[runs_df["run_id"] == rid, "label"].iloc[0]),
        key=ui.widget_key("saved_runs", "cmp_multi"),
    )
    if len(cmp_ids) < 2:
        st.caption("Select at least 2 saved runs above.")
        return

    sub = runs_df[runs_df["run_id"].isin(cmp_ids)].copy()
    cmp_table = pd.DataFrame(
        {
            "Run Label": sub["label"],
            "Stain": sub["stain"].map(ds.stain_label),
            "Whole Nuclei (n)": sub["n_whole_nuclei"].astype(int),
            "Intact Nuclei (%)": sub["intact_pct"],
            "Capsule Thickness (µm)": sub["capsule_thickness_median_um"],
            "Hydrogel Matrix (%)": sub["matrix_pct"],
            "Matrix Density (nuclei/mm²)": sub["matrix_nuclei_per_mm2"],
        }
    )
    st.dataframe(
        cmp_table,
        hide_index=True,
        width="stretch",
        key=ui.widget_key("saved_runs", "cmp_table_df"),
        column_config={
            "Whole Nuclei (n)": st.column_config.NumberColumn(format="%d"),
            "Intact Nuclei (%)": st.column_config.ProgressColumn(min_value=0, max_value=100, format="%.1f%%"),
            "Capsule Thickness (µm)": st.column_config.NumberColumn(format="%.1f"),
            "Hydrogel Matrix (%)": st.column_config.ProgressColumn(min_value=0, max_value=100, format="%.1f%%"),
            "Matrix Density (nuclei/mm²)": st.column_config.NumberColumn(format="%.0f"),
        },
    )

    metric_choices = {
        "n_whole_nuclei": ("Whole Nuclei Detected", "nuclei"),
        "intact_pct": ("Intact Nuclear Fraction", "%"),
        "capsule_thickness_median_um": ("Fibrotic Capsule Thickness", "µm"),
        "matrix_pct": ("Hydrogel Matrix Share", "%"),
        "matrix_nuclei_per_mm2": ("Matrix Infiltration Density", "nuclei/mm²"),
    }
    pick_m = st.selectbox(
        "Comparison Metric",
        options=list(metric_choices.keys()),
        format_func=lambda k: metric_choices[k][0],
        key=ui.widget_key("saved_runs", "cmp_metric_select"),
    )
    m_label, m_unit = metric_choices[pick_m]
    fig_cmp = charts.multi_run_comparison_chart(sub, pick_m, m_label, unit=m_unit, palette=palette)
    st.plotly_chart(fig_cmp, width="stretch", key=ui.widget_key("saved_runs", f"cmp_chart_{pick_m}"))
