"""Lightweight local persistence store under `.weaver_histo_data/` (SQLite index + per-run folder).

Stores:
- `runs.db`               SQLite index of all saved analysis runs
- `runs/<run_id>/`        metadata.json, summary_metrics.json, nuclei.tsv, profile.tsv,
                          annotations.geojson, raw.png, overlay.png, arrays.npz
- `models/`               persisted trained PixelClassifier and StateClassifier `.joblib` models
- `annotations/`          persisted manual user clicks and nuclear-state corrections (.json / .geojson)
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import os
import re
import shutil
import sqlite3
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from PIL import Image

from .. import exports, viz
from ..pipeline import Params
from ..report import Sample


def _default_base_dir() -> Path:
    """Where local data lives: $WEAVER_HISTO_DATA, else `.weaver_histo_data/` in the source checkout
    (next to pyproject.toml), else `~/.weaver_histo_data` for a pip-installed package."""
    env = os.environ.get("WEAVER_HISTO_DATA")
    if env:
        return Path(env).expanduser()
    repo = Path(__file__).resolve().parents[3]
    if (repo / "pyproject.toml").is_file() and (repo / "src" / "weaver_histo").is_dir():
        return repo / ".weaver_histo_data"
    return Path.home() / ".weaver_histo_data"


def _json_safe(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        v = float(obj)
        return None if not np.isfinite(v) else v
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    return obj


def _slug(text: str) -> str:
    clean = re.sub(r"[^A-Za-z0-9_-]+", "_", text.strip())[:40].strip("_")
    return clean or "run"


def _key_slug(text: str) -> str:
    """Readable but collision-free file stem for a slide key ("a b.svs" and "a_b.svs" differ)."""
    return f"{_slug(text)}_{hashlib.sha1(text.encode('utf-8')).hexdigest()[:8]}"


@dataclass
class RestoredResult:
    """Drop-in restored analysis result loaded from `.weaver_histo_data/runs/<run_id>/`.

    Compatible with `viz.make_overlay`, `viz.qc_zoom_crop`, `viz.density_heatmap`,
    `metrics.tissue_composition`, `exports.annotations_geojson`, and all UI tabs.
    """

    params: Params
    summary: dict
    cells: pd.DataFrame
    rgb: np.ndarray
    tissue: np.ndarray
    labels: np.ndarray
    matrix: np.ndarray
    collagen: np.ndarray | None
    signal: np.ndarray
    second: np.ndarray
    signed: np.ndarray | None
    notes: list = field(default_factory=list)
    density: np.ndarray | None = None
    profile: pd.DataFrame | None = None
    capsule: np.ndarray | None = None
    capsule_thickness: np.ndarray | None = None


class LocalStore:
    """Self-contained SQLite + filesystem local store for histology runs, models, and annotations."""

    def __init__(self, base_dir: str | Path | None = None):
        self.base_dir = Path(base_dir) if base_dir is not None else _default_base_dir()
        self.runs_dir = self.base_dir / "runs"
        self.models_dir = self.base_dir / "models"
        self.annotations_dir = self.base_dir / "annotations"
        self.db_path = self.base_dir / "runs.db"
        self._init_dirs_and_db()

    def _init_dirs_and_db(self) -> None:
        self.runs_dir.mkdir(parents=True, exist_ok=True)
        self.models_dir.mkdir(parents=True, exist_ok=True)
        self.annotations_dir.mkdir(parents=True, exist_ok=True)
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS runs (
                    run_id TEXT PRIMARY KEY,
                    label TEXT NOT NULL,
                    notes TEXT DEFAULT '',
                    created_at TEXT NOT NULL,
                    slide_name TEXT NOT NULL,
                    stain TEXT NOT NULL,
                    mode TEXT NOT NULL,
                    calibrated INTEGER NOT NULL,
                    um_per_px REAL,
                    width_px INTEGER,
                    height_px INTEGER,
                    n_sections INTEGER NOT NULL,
                    n_whole_nuclei INTEGER NOT NULL,
                    n_objects INTEGER NOT NULL,
                    intact_pct REAL,
                    capsule_thickness_median_um REAL,
                    matrix_pct REAL,
                    matrix_nuclei_per_mm2 REAL,
                    folder_name TEXT NOT NULL
                )
                """
            )
            conn.commit()

    # ------------------------------------------------------------------ Runs CRUD

    def save_run(
        self,
        samples: list[Sample],
        views: dict[str, Any],
        label: str,
        notes: str = "",
        mode: str = "image",
        palette: str = "colorblind",
    ) -> str:
        """Persist one or more analysed sections/samples as a local run record. Returns run_id."""
        if not samples:
            raise ValueError("Cannot save an empty analysis run.")

        now = dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        short_id = uuid.uuid4().hex[:8]
        stamp = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
        run_id = f"{stamp}_{short_id}"
        folder_name = f"{run_id}_{_slug(label)}"
        final_dir = self.runs_dir / folder_name
        # write everything into a hidden temp folder first, so a failure never leaves a half-saved run
        run_dir = self.runs_dir / f".tmp_{folder_name}"
        run_dir.mkdir(parents=True, exist_ok=False)
        try:
            return self._write_run(
                samples, views, label, notes, mode, palette, now, run_id, folder_name, run_dir, final_dir
            )
        except BaseException:
            shutil.rmtree(run_dir, ignore_errors=True)
            raise

    def _write_run(self, samples, views, label, notes, mode, palette, now, run_id, folder_name, run_dir, final_dir):

        first = samples[0]
        first_obj = views[first.name]
        is_section = hasattr(first_obj, "region_um_per_px")
        first_rgb = first_obj.roi_rgb if is_section else first_obj.rgb
        h_px, w_px = int(first_rgb.shape[0]), int(first_rgb.shape[1])
        um_per_px = (
            float(first_obj.region_um_per_px)
            if is_section
            else (float(first_obj.params.um_per_px) if first_obj.params.um_per_px is not None else None)
        )
        stain = str(first.summary.get("stain", "he"))
        slide_name = first.image_name or first.name

        # Aggregate headline metrics for SQLite index
        total_whole = sum(int(s.summary.get("n_whole_nuclei", 0) or 0) for s in samples)
        total_obj = sum(int(s.summary.get("n_objects", 0) or 0) for s in samples)
        intact_vals = [
            float(s.summary["intact_nuclei_pct"])
            for s in samples
            if s.summary.get("intact_nuclei_pct") is not None and np.isfinite(s.summary["intact_nuclei_pct"])
        ]
        cap_vals = [
            float(s.summary["capsule_thickness_median_um"])
            for s in samples
            if s.summary.get("capsule_thickness_median_um") is not None
            and np.isfinite(s.summary["capsule_thickness_median_um"])
            and float(s.summary["capsule_thickness_median_um"]) > 0
        ]
        mat_vals = [
            float(s.summary["matrix_area_pct_of_tissue"])
            for s in samples
            if s.summary.get("matrix_area_pct_of_tissue") is not None
            and np.isfinite(s.summary["matrix_area_pct_of_tissue"])
        ]
        mat_dens_vals = [
            float(s.summary["matrix_nuclei_per_mm2"])
            for s in samples
            if s.summary.get("matrix_nuclei_per_mm2") is not None and np.isfinite(s.summary["matrix_nuclei_per_mm2"])
        ]

        sections_meta = []
        for idx, smp in enumerate(samples):
            obj = views[smp.name]
            sec_is_slide = hasattr(obj, "region_um_per_px")
            sec_rgb = obj.roi_rgb if sec_is_slide else obj.rgb
            sec_um = (
                float(obj.region_um_per_px)
                if sec_is_slide
                else (float(obj.params.um_per_px) if obj.params.um_per_px is not None else None)
            )
            prefix = f"sec_{idx}"
            Image.fromarray(sec_rgb).save(run_dir / f"{prefix}_raw.png", format="PNG", optimize=True)
            lw = viz.auto_line_width(sec_rgb.shape)
            ov = (
                viz.section_overlay(obj, palette=palette, add_scale_bar=True)
                if sec_is_slide
                else viz.make_overlay(obj, line_width=lw, palette=palette, add_scale_bar=True)
            )
            Image.fromarray(ov).save(run_dir / f"{prefix}_overlay.png", format="PNG", optimize=True)

            # Save top-level primary overlay.png & raw.png for convenience
            if idx == 0:
                shutil.copy2(run_dir / f"{prefix}_overlay.png", run_dir / "overlay.png")
                shutil.copy2(run_dir / f"{prefix}_raw.png", run_dir / "raw.png")

            # Save nuclei TSV & spatial profile TSV
            cells_df = smp.cells if smp.cells is not None else pd.DataFrame()
            cells_df.to_csv(run_dir / f"{prefix}_nuclei.tsv", sep="\t", index=False)
            if idx == 0:
                cells_df.to_csv(run_dir / "nuclei.tsv", sep="\t", index=False)

            if smp.profile is not None and len(smp.profile):
                smp.profile.to_csv(run_dir / f"{prefix}_profile.tsv", sep="\t", index=False)

            # Save compressed numpy arrays so full interactive overlays, charts, & density map restore
            arrays: dict[str, np.ndarray] = {
                "tissue": np.asarray(obj.tissue, dtype=bool),
                "matrix": np.asarray(obj.matrix, dtype=bool),
            }
            if getattr(obj, "labels", None) is not None:
                arrays["labels"] = np.asarray(obj.labels, dtype=np.int32)
            if getattr(obj, "capsule", None) is not None:
                arrays["capsule"] = np.asarray(obj.capsule, dtype=bool)
            if getattr(obj, "collagen", None) is not None:
                arrays["collagen"] = np.asarray(obj.collagen, dtype=bool)
            if getattr(obj, "density", None) is not None:
                arrays["density"] = np.asarray(obj.density, dtype=np.float32)
            if getattr(obj, "capsule_thickness", None) is not None:
                arrays["capsule_thickness"] = np.asarray(obj.capsule_thickness, dtype=np.float32)
            if getattr(obj, "second", None) is not None:
                arrays["second"] = np.asarray(obj.second, dtype=np.float32)
            if getattr(obj, "signed", None) is not None:
                arrays["signed"] = np.asarray(obj.signed, dtype=np.float32)
            np.savez_compressed(run_dir / f"{prefix}_arrays.npz", **arrays)

            sections_meta.append(
                {
                    "index": idx,
                    "name": smp.name,
                    "image_name": smp.image_name or slide_name,
                    "region_id": smp.region_id,
                    "calibrated": bool(smp.calibrated),
                    "um_per_px": sec_um,
                    "stain": str(smp.summary.get("stain", stain)),
                    "notes": list(smp.notes),
                    "summary": _json_safe(smp.summary),
                    "has_profile": bool(smp.profile is not None and len(smp.profile)),
                    # whole-slide cells are in slide microns; the section crop starts at roi_um[0:2]
                    "roi_um": [float(v) for v in obj.roi_um] if sec_is_slide else None,
                }
            )

        # Save QuPath annotations GeoJSON for the primary section
        geo_bytes = exports.annotations_geojson(first_obj, palette=palette)
        (run_dir / "annotations.geojson").write_bytes(geo_bytes)

        # Save summary_metrics.json & metadata.json
        (run_dir / "summary_metrics.json").write_text(
            json.dumps([s["summary"] for s in sections_meta], indent=2),
            encoding="utf-8",
        )
        metadata = {
            "run_id": run_id,
            "label": label.strip() or slide_name,
            "notes": notes.strip(),
            "created_at": now,
            "slide_name": slide_name,
            "stain": stain,
            "mode": mode,
            "calibrated": bool(first.calibrated),
            "um_per_px": um_per_px,
            "width_px": w_px,
            "height_px": h_px,
            "n_sections": len(samples),
            "sections": sections_meta,
        }
        (run_dir / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")

        run_dir.rename(final_dir)
        row = (
            run_id,
            metadata["label"],
            metadata["notes"],
            now,
            slide_name,
            stain,
            mode,
            int(first.calibrated),
            um_per_px,
            w_px,
            h_px,
            len(samples),
            total_whole,
            total_obj,
            float(np.mean(intact_vals)) if intact_vals else None,
            float(np.mean(cap_vals)) if cap_vals else None,
            float(np.mean(mat_vals)) if mat_vals else None,
            float(np.mean(mat_dens_vals)) if mat_dens_vals else None,
            folder_name,
        )
        try:
            self._insert_row(row)
        except BaseException:
            shutil.rmtree(final_dir, ignore_errors=True)
            raise
        return run_id

    def _insert_row(self, row: tuple) -> None:
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                """
                INSERT INTO runs (
                    run_id, label, notes, created_at, slide_name, stain, mode,
                    calibrated, um_per_px, width_px, height_px, n_sections,
                    n_whole_nuclei, n_objects, intact_pct, capsule_thickness_median_um,
                    matrix_pct, matrix_nuclei_per_mm2, folder_name
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                row,
            )
            conn.commit()

    def list_runs(self) -> pd.DataFrame:
        """Return a DataFrame of all saved runs ordered newest-first."""
        with sqlite3.connect(self.db_path) as conn:
            df = pd.read_sql_query("SELECT * FROM runs ORDER BY created_at DESC", conn)
        return df

    def load_run(self, run_id: str) -> tuple[dict, list[Sample], dict[str, RestoredResult]]:
        """Reload a saved run into (metadata, samples, views) ready for the full dashboard."""
        with sqlite3.connect(self.db_path) as conn:
            row = conn.execute("SELECT folder_name FROM runs WHERE run_id = ?", (run_id,)).fetchone()
        if row is None:
            raise KeyError(f"Saved run '{run_id}' not found.")
        run_dir = self.runs_dir / row[0]
        if not run_dir.exists():
            raise FileNotFoundError(f"Run folder missing on disk: {run_dir}")

        meta = json.loads((run_dir / "metadata.json").read_text(encoding="utf-8"))
        samples: list[Sample] = []
        views: dict[str, RestoredResult] = {}

        for sec in meta["sections"]:
            idx = sec["index"]
            prefix = f"sec_{idx}"
            rgb = np.asarray(Image.open(run_dir / f"{prefix}_raw.png").convert("RGB"))
            cells_path = run_dir / f"{prefix}_nuclei.tsv"
            cells = (
                pd.read_csv(cells_path, sep="\t")
                if cells_path.exists() and cells_path.stat().st_size > 1
                else pd.DataFrame()
            )
            prof_path = run_dir / f"{prefix}_profile.tsv"
            prof = pd.read_csv(prof_path, sep="\t") if sec.get("has_profile") and prof_path.exists() else None

            with np.load(run_dir / f"{prefix}_arrays.npz") as arrs:
                tissue = arrs["tissue"].astype(bool)
                matrix = arrs["matrix"].astype(bool)
                labels = arrs["labels"].astype(np.int32) if "labels" in arrs else np.zeros(tissue.shape, np.int32)
                capsule = arrs["capsule"].astype(bool) if "capsule" in arrs else None
                collagen = arrs["collagen"].astype(bool) if "collagen" in arrs else None
                density = arrs["density"].astype(np.float32) if "density" in arrs else None
                cap_thk = arrs["capsule_thickness"].astype(np.float32) if "capsule_thickness" in arrs else None
                second = arrs["second"].astype(np.float32) if "second" in arrs else np.zeros(tissue.shape, np.float32)
                signed = arrs["signed"].astype(np.float32) if "signed" in arrs else None

            sec_notes = list(sec.get("notes", []))
            roi = sec.get("roi_um")
            if roi is not None and len(cells) and {"x_um", "y_um"} <= set(cells.columns):
                # whole-slide run: the dashboard draws on the section crop, so make x/y crop-relative
                # and keep the slide coordinates alongside
                cells = cells.copy()
                cells["slide_x_um"], cells["slide_y_um"] = cells["x_um"], cells["y_um"]
                cells["x_um"] = cells["x_um"] - roi[0]
                cells["y_um"] = cells["y_um"] - roi[1]
                sec_notes.append(
                    "Reloaded from a whole-slide run: x/y are relative to this section's crop; "
                    "slide coordinates are in slide_x_um / slide_y_um."
                )

            summary = {k: (float("nan") if v is None else v) for k, v in sec["summary"].items()}
            p = Params(stain=sec["stain"], um_per_px=sec.get("um_per_px"))
            restored = RestoredResult(
                params=p,
                summary=summary,
                cells=cells,
                rgb=rgb,
                tissue=tissue,
                labels=labels,
                matrix=matrix,
                collagen=collagen,
                signal=np.zeros(tissue.shape, dtype=np.float32),
                second=second,
                signed=signed,
                notes=sec_notes,
                density=density,
                profile=prof,
                capsule=capsule,
                capsule_thickness=cap_thk,
            )
            smp = Sample(
                name=sec["name"],
                summary=summary,
                cells=cells,
                notes=sec_notes,
                profile=prof,
                calibrated=bool(sec.get("calibrated", True)),
                image_name=sec.get("image_name", meta["slide_name"]),
                region_id=sec.get("region_id"),
            )
            samples.append(smp)
            views[smp.name] = restored

        return meta, samples, views

    def rename_run(self, run_id: str, new_label: str, new_notes: str | None = None) -> None:
        clean_label = new_label.strip()
        if not clean_label:
            raise ValueError("Run label cannot be empty.")
        with sqlite3.connect(self.db_path) as conn:
            row = conn.execute("SELECT folder_name, notes FROM runs WHERE run_id = ?", (run_id,)).fetchone()
            if row is None:
                raise KeyError(f"Saved run '{run_id}' not found.")
            folder_name, cur_notes = row
            notes_val = cur_notes if new_notes is None else new_notes.strip()
            conn.execute(
                "UPDATE runs SET label = ?, notes = ? WHERE run_id = ?",
                (clean_label, notes_val, run_id),
            )
            conn.commit()
        meta_path = self.runs_dir / folder_name / "metadata.json"
        if meta_path.exists():
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            meta["label"] = clean_label
            meta["notes"] = notes_val
            meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    def delete_run(self, run_id: str) -> None:
        with sqlite3.connect(self.db_path) as conn:
            row = conn.execute("SELECT folder_name FROM runs WHERE run_id = ?", (run_id,)).fetchone()
            if row is None:
                return
            folder_name = row[0]
            conn.execute("DELETE FROM runs WHERE run_id = ?", (run_id,))
            conn.commit()
        run_dir = self.runs_dir / folder_name
        if run_dir.exists():
            shutil.rmtree(run_dir)

    def get_overlay_bytes(self, run_id: str) -> bytes | None:
        with sqlite3.connect(self.db_path) as conn:
            row = conn.execute("SELECT folder_name FROM runs WHERE run_id = ?", (run_id,)).fetchone()
        if row is None:
            return None
        p = self.runs_dir / row[0] / "overlay.png"
        return p.read_bytes() if p.exists() else None

    # ------------------------------------------------- Persisted Models & Corrections

    def list_models(self, prefix: str, extra_dirs: list[Path] | None = None) -> list[tuple[str, Path]]:
        """List saved `.joblib` models matching `prefix_*`, searching `.weaver_histo_data/models/` first."""
        found: dict[str, Path] = {}
        search_dirs = [self.models_dir, *(extra_dirs or [])]
        for d in search_dirs:
            if not d.exists():
                continue
            for p in sorted(d.glob(f"{prefix}_*.joblib")):
                found.setdefault(p.name, p)
        return sorted(found.items(), key=lambda kv: kv[0])

    def _annotation_path(self, kind: str, slide_key: str) -> Path:
        """Corrections file for a slide; falls back to the older name that had no hash suffix."""
        p = self.annotations_dir / f"{kind}_{_key_slug(slide_key)}.json"
        legacy = self.annotations_dir / f"{kind}_{_slug(slide_key)}.json"
        return p if p.exists() or not legacy.exists() else legacy

    def save_region_corrections(self, slide_key: str, points: list[tuple], classes: list[str]) -> Path:
        """Persist manual tissue-region point annotations as JSON + GeoJSON."""
        safe = _key_slug(slide_key)
        payload = {
            "slide_key": slide_key,
            "updated_at": dt.datetime.now().isoformat(timespec="seconds"),
            "classes": list(classes),
            "points": [[int(s), float(x), float(y), int(k)] for s, x, y, k in points],
        }
        json_path = self.annotations_dir / f"region_points_{safe}.json"
        json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

        features = [
            {
                "type": "Feature",
                "geometry": {"type": "Point", "coordinates": [round(float(x), 2), round(float(y), 2)]},
                "properties": {
                    "objectType": "annotation",
                    "section_id": int(s),
                    "classification": {"name": classes[int(k) - 1] if 1 <= int(k) <= len(classes) else str(k)},
                },
            }
            for s, x, y, k in points
        ]
        geo = {"type": "FeatureCollection", "features": features}
        (self.annotations_dir / f"region_points_{safe}.geojson").write_text(json.dumps(geo, indent=2), encoding="utf-8")
        return json_path

    def load_region_corrections(self, slide_key: str) -> list[tuple]:
        p = self._annotation_path("region_points", slide_key)
        if not p.exists():
            return []
        data = json.loads(p.read_text(encoding="utf-8"))
        return [tuple(pt) for pt in data.get("points", [])]

    def save_state_corrections(self, slide_key: str, records: list[dict[str, Any]]) -> Path:
        """Persist manual nuclear-state label corrections as JSON + GeoJSON."""
        safe = _key_slug(slide_key)
        payload = {
            "slide_key": slide_key,
            "updated_at": dt.datetime.now().isoformat(timespec="seconds"),
            "corrections": _json_safe(records),
        }
        json_path = self.annotations_dir / f"state_corrections_{safe}.json"
        json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return json_path

    def load_state_corrections(self, slide_key: str) -> list[dict[str, Any]]:
        p = self._annotation_path("state_corrections", slide_key)
        if not p.exists():
            return []
        return json.loads(p.read_text(encoding="utf-8")).get("corrections", [])


def default_store() -> LocalStore:
    return LocalStore()
