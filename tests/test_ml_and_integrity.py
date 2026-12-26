"""Unit tests for preprocessing, imputation, data leakage, and original file integrity."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.model_selection import train_test_split

from ml.preprocessing import (
    APP_PATH,
    ARTIFACTS_DIR,
    DATA_PATH,
    FEATURES_7,
    FEATURES_8,
    INVALID_ZERO_COLS,
    ZeroToNaNTransformer,
    load_dataset,
)

EXPECTED_APP_SHA256 = "7c1f4ab170d479e4f86683b27fcd8080036860385da6a286f4a0cc9a3c56afcf"
EXPECTED_DATA_SHA256 = "698c203a14aa31941d2251175330c9199f3ccdb31597abbba2a3e35416257a72"


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


class TestOriginalFileIntegrity:
    def test_app_py_unchanged(self):
        assert APP_PATH.exists()
        assert _sha256(APP_PATH) == EXPECTED_APP_SHA256

    def test_diabetes_csv_unchanged(self):
        assert DATA_PATH.exists()
        assert _sha256(DATA_PATH) == EXPECTED_DATA_SHA256

    def test_metadata_records_matching_hashes(self):
        meta = json.loads((ARTIFACTS_DIR / "model_metadata.json").read_text(encoding="utf-8"))
        assert meta["source_sha256"]["app.py"] == EXPECTED_APP_SHA256
        assert meta["source_sha256"]["diabetes.csv"] == EXPECTED_DATA_SHA256


class TestZeroToNaNPreprocessing:
    def test_replaces_invalid_zeros_and_preserves_pregnancies_zero(self):
        df = pd.DataFrame(
            [
                {
                    "Pregnancies": 0,
                    "Glucose": 0,
                    "BloodPressure": 0,
                    "SkinThickness": 0,
                    "Insulin": 0,
                    "BMI": 0.0,
                    "DiabetesPedigreeFunction": 0.5,
                    "Age": 25,
                },
                {
                    "Pregnancies": 3,
                    "Glucose": 120,
                    "BloodPressure": 70,
                    "SkinThickness": 20,
                    "Insulin": 85,
                    "BMI": 28.4,
                    "DiabetesPedigreeFunction": 0.4,
                    "Age": 34,
                },
            ]
        )
        original = df.copy()
        tf = ZeroToNaNTransformer(columns=INVALID_ZERO_COLS)
        out = tf.fit_transform(df)

        # Input must not be mutated
        pd.testing.assert_frame_equal(df, original)

        # Pregnancies=0 must stay 0 (valid)
        assert out.loc[0, "Pregnancies"] == 0
        # Invalid zero cols in row 0 must become NaN
        for col in INVALID_ZERO_COLS:
            assert pd.isna(out.loc[0, col]), f"{col} should be NaN"
        # Non-zero values in row 1 must stay intact
        for col in FEATURES_8:
            assert out.loc[1, col] == pytest.approx(df.loc[1, col])

    def test_works_with_7_features_subset(self):
        df = pd.DataFrame(
            [
                {
                    "Glucose": 0,
                    "BloodPressure": 70,
                    "SkinThickness": 0,
                    "Insulin": 0,
                    "BMI": 25.0,
                    "DiabetesPedigreeFunction": 0.3,
                    "Age": 30,
                }
            ]
        )
        tf = ZeroToNaNTransformer(columns=INVALID_ZERO_COLS)
        out = tf.fit_transform(df[FEATURES_7])
        assert list(out.columns) == FEATURES_7
        assert pd.isna(out.loc[0, "Glucose"])
        assert pd.isna(out.loc[0, "SkinThickness"])
        assert pd.isna(out.loc[0, "Insulin"])
        assert out.loc[0, "BloodPressure"] == pytest.approx(70.0)

    def test_works_with_numpy_array(self):
        arr = np.array([[0.0, 120.0], [80.0, 0.0]])
        tf = ZeroToNaNTransformer()
        out = tf.fit_transform(arr)
        assert np.isnan(out[0, 0])
        assert np.isnan(out[1, 1])
        assert out[0, 1] == 120.0
        assert out[1, 0] == 80.0


class TestLeakageAndPipeline:
    def test_pipeline_contains_stateful_steps_in_order(self):
        model = joblib.load(ARTIFACTS_DIR / "model.joblib")
        assert list(model.named_steps.keys()) == [
            "zero_to_nan",
            "imputer",
            "scaler",
            "clf",
        ]

    def test_imputer_and_scaler_fit_strictly_on_training_split(self):
        _, X_all, y_all = load_dataset(DATA_PATH)
        X_train, X_test, y_train, y_test = train_test_split(
            X_all, y_all, test_size=0.20, random_state=42, stratify=y_all
        )

        # Ensure zero overlap between train and test indices
        assert len(set(X_train.index) & set(X_test.index)) == 0
        assert len(X_train) == 614
        assert len(X_test) == 154

        model = joblib.load(ARTIFACTS_DIR / "model.joblib")
        X_tr_nz = ZeroToNaNTransformer(columns=INVALID_ZERO_COLS).fit_transform(X_train[FEATURES_8])
        expected_medians = X_tr_nz.median().to_numpy()
        np.testing.assert_allclose(
            model.named_steps["imputer"].statistics_,
            expected_medians,
            rtol=1e-7,
            atol=1e-7,
        )

        # Verify imputer medians differ from full-dataset medians on at least one column
        # (proving full dataset was not leaked into the imputer)
        X_full_nz = ZeroToNaNTransformer(columns=INVALID_ZERO_COLS).fit_transform(X_all[FEATURES_8])
        full_medians = X_full_nz.median().to_numpy()
        assert not np.allclose(model.named_steps["imputer"].statistics_, full_medians)

        # Verify scaler mean matches imputed training data mean (not full data)
        X_tr_imp = model.named_steps["imputer"].transform(X_tr_nz)
        np.testing.assert_allclose(
            model.named_steps["scaler"].mean_,
            np.mean(X_tr_imp, axis=0),
            rtol=1e-7,
            atol=1e-7,
        )

    def test_post_test_amendment_recorded(self):
        metrics = json.loads((ARTIFACTS_DIR / "metrics.json").read_text(encoding="utf-8"))
        assert metrics["post_test_amendment"]["amended"] is True
        assert metrics["post_test_amendment"]["made_after_test_set_viewed"] is True
        assert "phase2_original_test_evaluation" in metrics
        assert (
            metrics["phase2_original_test_evaluation"]["model_name"]
            == "LogisticRegression__8_with_preg__balanced"
        )
