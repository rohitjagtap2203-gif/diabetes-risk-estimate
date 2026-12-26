"""Phase 1 Audit Script: Inspect diabetes.csv and reproduce original app.py model logic unchanged.

This script is strictly read-only with respect to app.py and diabetes.csv.
"""

from __future__ import annotations

import hashlib
import platform
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import scipy
import sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    brier_score_loss,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_ROOT / "diabetes.csv"
APP_PATH = PROJECT_ROOT / "app.py"

APP_FEATURES = [
    "Glucose",
    "BloodPressure",
    "SkinThickness",
    "Insulin",
    "BMI",
    "DiabetesPedigreeFunction",
    "Age",
]
INVALID_ZERO_COLS = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    print("=== LIBRARY & ENVIRONMENT VERSIONS ===")
    print(f"python: {sys.version.split()[0]} ({platform.platform()})")
    print(f"numpy: {np.__version__}")
    print(f"pandas: {pd.__version__}")
    print(f"scikit-learn: {sklearn.__version__}")
    print(f"scipy: {scipy.__version__}")
    print(f"joblib: {joblib.__version__}")

    print("\n=== FILE INTEGRITY (SHA-256) ===")
    print(f"app.py:       {sha256_file(APP_PATH)} ({APP_PATH.stat().st_size} bytes)")
    print(f"diabetes.csv: {sha256_file(DATA_PATH)} ({DATA_PATH.stat().st_size} bytes)")

    df = pd.read_csv(DATA_PATH)
    print("\n=== DATASET OVERVIEW ===")
    print(f"Shape: {df.shape[0]} rows x {df.shape[1]} columns")
    print(f"Columns & dtypes:\n{df.dtypes.to_string()}")
    print(f"\nLiteral NaN count per column:\n{df.isna().sum().to_string()}")
    print(f"\nDuplicate rows: {int(df.duplicated().sum())}")

    vc = df["Outcome"].value_counts().sort_index()
    print("\nClass distribution (Outcome):")
    for cls, count in vc.items():
        print(f"  {cls}: {count} ({count / len(df) * 100:.2f}%)")

    print("\n=== ZERO VALUES AUDIT ===")
    for col in df.columns:
        if col == "Outcome":
            continue
        zeros = int((df[col] == 0).sum())
        pct = zeros / len(df) * 100
        note = "physiologically invalid (missing)" if col in INVALID_ZERO_COLS else "valid"
        print(f"  {col:26s}: {zeros:3d} ({pct:5.2f}%)  [{note}]")

    rows_with_any_invalid_zero = int((df[INVALID_ZERO_COLS] == 0).any(axis=1).sum())
    print(
        f"  Rows with >=1 invalid zero: {rows_with_any_invalid_zero} / {len(df)} "
        f"({rows_with_any_invalid_zero / len(df) * 100:.2f}%)"
    )

    print("\n=== RAW SUMMARY STATISTICS ===")
    print(df.describe().T[["min", "25%", "50%", "75%", "max", "mean", "std"]].round(3).to_string())

    print("\n=== NON-ZERO SUMMARY STATISTICS (INVALID-ZERO COLUMNS) ===")
    df_nz = df.copy()
    df_nz[INVALID_ZERO_COLS] = df_nz[INVALID_ZERO_COLS].replace(0, np.nan)
    print(
        df_nz[INVALID_ZERO_COLS]
        .describe()
        .T[["count", "min", "25%", "50%", "75%", "max", "mean", "std"]]
        .round(3)
        .to_string()
    )

    print("\n=== CORRELATION WITH OUTCOME (RAW vs ZERO-AS-NAN) ===")
    raw_corr = df.corr(numeric_only=True)["Outcome"].drop("Outcome")
    nz_corr = df_nz.corr(numeric_only=True)["Outcome"].drop("Outcome")
    corr_tbl = pd.DataFrame({"raw_r": raw_corr, "zero_as_nan_r": nz_corr}).round(4)
    print(corr_tbl.to_string())

    # ------------------------------------------------------------------
    # Reproduce exact original app.py logic unchanged (7 features, 70/30
    # stratified split, RandomForestClassifier(n_estimators=200, random_state=5))
    # ------------------------------------------------------------------
    df_std = df[APP_FEATURES + ["Outcome"]].dropna(subset=APP_FEATURES + ["Outcome"])
    X = df_std.drop("Outcome", axis=1)
    y = df_std["Outcome"].astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=5, stratify=y
    )
    model = RandomForestClassifier(n_estimators=200, random_state=5)
    model.fit(X_train, y_train)

    y_train_pred = model.predict(X_train)
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    print("\n=== ORIGINAL app.py MODEL LOGIC (UNCHANGED) ===")
    print(f"Features ({len(APP_FEATURES)}): {APP_FEATURES}")
    print(f"Split: stratified 70/30 (train={len(X_train)}, test={len(X_test)}, random_state=5)")
    print(
        f"Train class counts: {y_train.value_counts().sort_index().to_dict()} | "
        f"Test class counts: {y_test.value_counts().sort_index().to_dict()}"
    )
    print(f"Model: RandomForestClassifier(n_estimators=200, random_state=5)")
    print(f"Train accuracy: {accuracy_score(y_train, y_train_pred):.6f}")
    print(f"Test accuracy:  {accuracy_score(y_test, y_pred):.6f}")
    print(f"Precision (pos=1): {precision_score(y_test, y_pred):.6f}")
    print(f"Recall (pos=1):    {recall_score(y_test, y_pred):.6f}")
    print(f"F1 (pos=1):        {f1_score(y_test, y_pred):.6f}")
    print(f"ROC-AUC:           {roc_auc_score(y_test, y_prob):.6f}")
    print(f"Brier score:       {brier_score_loss(y_test, y_prob):.6f}")
    print("\nConfusion matrix (rows=true [0,1], cols=pred [0,1]):")
    cm = confusion_matrix(y_test, y_pred)
    print(cm)
    print("\nClassification report:")
    print(classification_report(y_test, y_pred, digits=4))


if __name__ == "__main__":
    main()
