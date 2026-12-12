"""Train (or extend) a nuclear-state model from a nuclei table you labelled yourself.

Workflow (details in docs/TRAINING.md):

1. Run an analysis and download the per-nucleus table (nuclei.csv, or the Nuclei sheet of report.xlsx).
2. Add a column, e.g. ``my_label``, and fill it in for the nuclei you checked: intact, pyknotic,
   pale or fragment (any names work; leave rows you did not check empty).
3. Run:

       python -m scripts.train_states nuclei.csv --label-column my_label --out models/state_lab.joblib

The script holds back part of your labels (whole samples, if a sample column exists, so the test is
on images the model has not seen), reports accuracy on them, then trains on everything and saves.
Use ``--base models/state_lab.joblib`` to add new labels to an existing model instead of starting over.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from weaver_histo import ml


def _read(path: Path) -> pd.DataFrame:
    if path.suffix.lower() in (".xlsx", ".xls"):
        return pd.read_excel(path, sheet_name="Nuclei")
    return pd.read_csv(path)


def _split(df: pd.DataFrame, group_col: str | None, test_frac: float, seed: int):
    rng = np.random.default_rng(seed)
    if group_col and group_col in df and df[group_col].nunique() >= 3:
        groups = df[group_col].unique()
        rng.shuffle(groups)
        n_test = max(1, round(test_frac * len(groups)))
        test = df[group_col].isin(groups[:n_test]).to_numpy()
        how = f"held out {n_test} of {len(groups)} samples ({', '.join(map(str, groups[:n_test]))})"
    else:
        test = rng.random(len(df)) < test_frac
        how = f"held out a random {100 * test_frac:.0f}% of labelled nuclei"
    return ~test, test, how


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("table", help="nuclei.csv or report.xlsx with a label column added")
    ap.add_argument("--label-column", default="my_label", help="column with your labels (default: my_label)")
    ap.add_argument("--out", required=True, help="where to save the model, e.g. models/state_lab.joblib")
    ap.add_argument("--base", help="existing model to add these labels to")
    ap.add_argument("--group-column", default="sample", help="hold out whole samples by this column")
    ap.add_argument("--test-frac", type=float, default=0.25, help="share held out for testing (default 0.25)")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)

    df = _read(Path(args.table))
    if args.label_column not in df:
        print(f"No column '{args.label_column}'. Columns are: {', '.join(df.columns)}", file=sys.stderr)
        return 1
    lab = df[args.label_column].astype("string").str.strip().str.lower()
    df = df[lab.notna() & (lab != "")].copy()
    df["_y"] = lab[df.index]
    if len(df) < 10:
        print(f"Only {len(df)} labelled nuclei; label at least ~30 (more for rare states).", file=sys.stderr)
        return 1

    print(f"Labelled nuclei: {len(df)}")
    counts = df["_y"].value_counts()
    print(counts.to_string())
    if "state" in df:
        agree = (df["state"].str.lower() == df["_y"]).mean()
        print(f"\nThe app's current guess agrees with your labels on {100 * agree:.1f}% of them.")
    thin = counts[counts < 10]
    if len(thin):
        print(f"\nWarning: few examples of {', '.join(thin.index)}. Aim for 20+ per state.")

    train, test, how = _split(df, args.group_column, args.test_frac, args.seed)
    if test.sum() >= 5 and df.loc[train, "_y"].nunique() >= 2:
        from sklearn.metrics import classification_report, confusion_matrix

        held = ml.StateClassifier().fit(df[train], df.loc[train, "_y"].to_numpy(), keep_previous=False)
        pred, _conf = held.predict(df[test])
        y = df.loc[test, "_y"].to_numpy()
        print(f"\nHonest test: {how}.")
        print(f"Accuracy on held-out nuclei: {100 * (pred == y).mean():.1f}%  (n = {len(y)})")
        if "state" in df:
            print(f"Rules on the same nuclei:    {100 * (df.loc[test, 'state'].str.lower() == y).mean():.1f}%")
        labels = sorted(set(y) | set(pred))
        print("\nConfusion matrix (rows = your label, columns = model):")
        print(pd.DataFrame(confusion_matrix(y, pred, labels=labels), index=labels, columns=labels).to_string())
        print("\n" + classification_report(y, pred, zero_division=0))
    else:
        print("\nToo few labels to hold some back; skipping the held-out test.")

    model = ml.StateClassifier.load(args.base) if args.base else ml.StateClassifier()
    model.fit(df, df["_y"].to_numpy())
    imp = pd.Series(model.model.feature_importances_, index=ml.STATE_FEATURES).sort_values(ascending=False)
    print("What the model relies on most:")
    print((100 * imp).round(1).astype(str).add(" %").to_string())
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    model.save(args.out)
    cv = f"{100 * model.cv_accuracy_:.1f}%" if model.cv_accuracy_ is not None else "n/a"
    print(f"\nSaved {args.out}: {len(model.train_y)} labelled nuclei in total, cross-validated accuracy {cv}.")
    print("Pick it under 'Nuclear-state model' in the app, or pass --state-model to weaver-histo.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
