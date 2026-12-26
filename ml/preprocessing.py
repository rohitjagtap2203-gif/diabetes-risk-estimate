"""Reusable, leak-free preprocessing utilities and verified dataset metadata."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_ROOT / "diabetes.csv"
APP_PATH = PROJECT_ROOT / "app.py"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"

TARGET_COL = "Outcome"

FEATURES_7 = [
    "Glucose",
    "BloodPressure",
    "SkinThickness",
    "Insulin",
    "BMI",
    "DiabetesPedigreeFunction",
    "Age",
]

FEATURES_8 = ["Pregnancies", *FEATURES_7]

INVALID_ZERO_COLS = [
    "Glucose",
    "BloodPressure",
    "SkinThickness",
    "Insulin",
    "BMI",
]

# Verified against original NIDDK / UCI pima-indians-diabetes.names & Smith et al. (1988)
DATASET_DOCUMENTATION = {
    "name": "Pima Indians Diabetes Database",
    "source": "National Institute of Diabetes and Digestive and Kidney Diseases (NIDDK); Smith et al. (1988)",
    "population": "Adult females aged 21 or older of Akimel O'odham (Pima) heritage living near Phoenix, Arizona, USA.",
    "target_definition": (
        "Binary indicator (0/1) of whether the individual tested positive for or developed "
        "signs of diabetes mellitus within 5 years of the examination according to WHO criteria "
        "(e.g., 2-hour post-load plasma glucose >= 200 mg/dL)."
    ),
    "ogtt_verified": True,
    "outcome_5yr_verified": True,
    "limitations": [
        "Trained exclusively on adult females (age >= 21) of Pima Indian heritage; does not generalize to males, children, or broader multi-ethnic populations.",
        "Cohort has a very high diabetes prevalence (34.9%), so predicted probabilities may overestimate risk in lower-prevalence populations.",
        "Substantial missingness encoded as zeros: Insulin (48.7%), SkinThickness (29.6%), BloodPressure (4.6%), BMI (1.4%), and Glucose (0.7%).",
        "Cross-sectional snapshot of 768 records without HbA1c, fasting glucose, lifestyle factors, or medication history.",
        "Outputs are educational risk estimates only and must never be used as a medical diagnosis.",
    ],
}

FEATURE_METADATA = {
    "Pregnancies": {
        "label": "Pregnancies",
        "unit": "count",
        "description": "Number of times pregnant (0 is a valid value).",
        "zero_is_missing": False,
        "input_type": "int",
        "hard_min": 0,
        "hard_max": 25,
    },
    "Glucose": {
        "label": "Glucose (2-hr OGTT)",
        "unit": "mg/dL",
        "description": "Plasma glucose concentration at 2 hours in an oral glucose tolerance test (OGTT). Not a fasting glucose reading.",
        "zero_is_missing": True,
        "input_type": "float",
        "hard_min": 20.0,
        "hard_max": 500.0,
    },
    "BloodPressure": {
        "label": "Blood Pressure (Diastolic)",
        "unit": "mm Hg",
        "description": "Diastolic blood pressure.",
        "zero_is_missing": True,
        "input_type": "float",
        "hard_min": 20.0,
        "hard_max": 200.0,
    },
    "SkinThickness": {
        "label": "Skin Thickness (Triceps)",
        "unit": "mm",
        "description": "Triceps skin fold thickness.",
        "zero_is_missing": True,
        "input_type": "float",
        "hard_min": 1.0,
        "hard_max": 120.0,
    },
    "Insulin": {
        "label": "Insulin (2-hr OGTT)",
        "unit": "µU/mL",
        "description": "2-hour serum insulin measured during an oral glucose tolerance test (OGTT).",
        "zero_is_missing": True,
        "input_type": "float",
        "hard_min": 1.0,
        "hard_max": 1500.0,
    },
    "BMI": {
        "label": "BMI",
        "unit": "kg/m²",
        "description": "Body mass index (weight in kg / [height in m]²).",
        "zero_is_missing": True,
        "input_type": "float",
        "hard_min": 10.0,
        "hard_max": 80.0,
    },
    "DiabetesPedigreeFunction": {
        "label": "Diabetes Pedigree Function",
        "unit": "score",
        "description": "Genetic/family-history diabetes likelihood score calculated in the NIDDK dataset.",
        "zero_is_missing": False,
        "input_type": "float",
        "hard_min": 0.01,
        "hard_max": 5.0,
    },
    "Age": {
        "label": "Age",
        "unit": "years",
        "description": "Age in years (training dataset includes only ages 21–81).",
        "zero_is_missing": False,
        "input_type": "int",
        "hard_min": 1,
        "hard_max": 120,
    },
}


class ZeroToNaNTransformer(BaseEstimator, TransformerMixin):
    """Replace physiologically invalid zero values with NaN in specified columns.

    Stateless transformer safe for use inside scikit-learn Pipelines and CV loops.
    Works with both pandas DataFrames and NumPy arrays (via feature indices).
    """

    def __init__(self, columns: Iterable[str] = INVALID_ZERO_COLS) -> None:
        self.columns = tuple(columns)

    def fit(self, X, y=None):
        if isinstance(X, pd.DataFrame):
            self.feature_names_in_ = np.asarray(X.columns, dtype=object)
            self.n_features_in_ = X.shape[1]
            self._col_indices_ = [i for i, col in enumerate(X.columns) if col in self.columns]
            self._target_cols_ = [col for col in X.columns if col in self.columns]
        else:
            arr = np.asarray(X)
            self.n_features_in_ = arr.shape[1]
            self._col_indices_ = list(range(arr.shape[1]))
            self._target_cols_ = []
        return self

    def transform(self, X):
        if isinstance(X, pd.DataFrame):
            out = X.copy()
            for col in self._target_cols_:
                if col in out.columns:
                    out[col] = out[col].astype(float).mask(out[col] == 0, np.nan)
            return out

        arr = np.asarray(X, dtype=float).copy()
        for idx in self._col_indices_:
            arr[arr[:, idx] == 0, idx] = np.nan
        return arr

    def get_feature_names_out(self, input_features=None):
        if input_features is not None:
            return np.asarray(input_features, dtype=object)
        if hasattr(self, "feature_names_in_"):
            return self.feature_names_in_
        return np.asarray([f"x{i}" for i in range(self.n_features_in_)], dtype=object)


def load_dataset(path: Path = DATA_PATH) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series]:
    """Load diabetes.csv and return (full_df, features_8_df, target_series)."""
    df = pd.read_csv(path)
    required = set(FEATURES_8 + [TARGET_COL])
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Dataset is missing required columns: {sorted(missing)}")
    df = df.dropna(subset=FEATURES_8 + [TARGET_COL]).copy()
    X = df[FEATURES_8].copy()
    y = df[TARGET_COL].astype(int).copy()
    return df, X, y
