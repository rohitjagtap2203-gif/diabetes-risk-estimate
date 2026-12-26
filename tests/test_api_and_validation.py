"""API endpoint, validation, warning, and direct-pipeline parity tests."""

from __future__ import annotations

import json

import joblib
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from backend.main import create_app, parse_allowed_origins
from ml.preprocessing import ARTIFACTS_DIR


@pytest.fixture(scope="module")
def client() -> TestClient:
    app = create_app(artifacts_dir=ARTIFACTS_DIR)
    with TestClient(app) as c:
        yield c


class TestReadOnlyEndpoints:
    def test_health(self, client: TestClient):
        r = client.get("/health")
        assert r.status_code == 200
        body = r.json()
        assert body["status"] == "ok"
        assert body["model_name"] == "LogisticRegression__8_with_preg__none"
        assert "not a medical diagnosis" in body["disclaimer"].lower()

    def test_metadata(self, client: TestClient):
        r = client.get("/metadata")
        assert r.status_code == 200
        body = r.json()
        assert len(body["features"]) == 8
        assert body["dataset_documentation"]["ogtt_verified"] is True
        assert body["dataset_documentation"]["outcome_5yr_verified"] is True
        assert body["post_test_amendment"]["made_after_test_set_viewed"] is True

    def test_metrics(self, client: TestClient):
        r = client.get("/metrics")
        assert r.status_code == 200
        body = r.json()
        assert len(body["cv_comparison"]) == 12
        assert "baseline_cv" in body
        assert "deployed_at_selected_threshold" in body["test_evaluation"]
        assert "baseline_at_05" in body["test_evaluation"]
        assert "deployed_curves" in body["test_evaluation"]
        assert "calibration_curve" in body["test_evaluation"]["deployed_curves"]

    def test_dataset_stats(self, client: TestClient):
        r = client.get("/dataset/stats")
        assert r.status_code == 200
        body = r.json()
        assert body["n_rows"] == 768
        assert body["class_balance"]["0"]["count"] == 500
        assert body["class_balance"]["1"]["count"] == 268
        assert len(body["missingness"]) == 8

    def test_feature_importance(self, client: TestClient):
        r = client.get("/feature-importance")
        assert r.status_code == 200
        body = r.json()
        assert body["method"] == "permutation_importance"
        assert len(body["importances"]) == 8
        assert body["importances"][0]["feature"] == "Glucose"


class TestPredictEndpointAndParity:
    @pytest.mark.parametrize(
        "payload",
        [
            {
                "Pregnancies": 2,
                "Glucose": 148,
                "BloodPressure": 72,
                "SkinThickness": 35,
                "Insulin": 125,
                "BMI": 33.6,
                "DiabetesPedigreeFunction": 0.627,
                "Age": 50,
            },
            {
                "Pregnancies": 0,
                "Glucose": 95,
                "BloodPressure": 64,
                "SkinThickness": 18,
                "Insulin": 60,
                "BMI": 22.1,
                "DiabetesPedigreeFunction": 0.25,
                "Age": 23,
            },
            {
                "Pregnancies": 4,
                "Glucose": None,
                "BloodPressure": None,
                "SkinThickness": 0,
                "Insulin": None,
                "BMI": 29.0,
                "DiabetesPedigreeFunction": 0.45,
                "Age": 36,
            },
        ],
    )
    def test_predict_matches_direct_pipeline(self, client: TestClient, payload: dict):
        meta = json.loads((ARTIFACTS_DIR / "model_metadata.json").read_text(encoding="utf-8"))
        model = joblib.load(ARTIFACTS_DIR / "model.joblib")
        features = meta["features"]
        threshold = float(meta["threshold"])

        # Call API
        r = client.post("/predict", json=payload)
        assert r.status_code == 200
        body = r.json()

        # Call saved pipeline directly (converting None -> np.nan)
        row = {col: (np.nan if payload[col] is None else float(payload[col])) for col in features}
        direct_df = pd.DataFrame([row], columns=features)
        direct_prob = float(model.predict_proba(direct_df)[0][1])
        direct_pred = int(direct_prob >= threshold)

        assert body["probability"] == pytest.approx(round(direct_prob, 6), abs=1e-6)
        assert body["probability_pct"] == pytest.approx(round(direct_prob * 100, 2), abs=1e-2)
        assert body["prediction"] == direct_pred
        assert body["threshold"] == pytest.approx(threshold, abs=1e-6)
        assert "within 5 years" in body["estimate_statement"].lower()
        assert "2-hour" in body["ogtt_note"].lower()
        assert "pima" in body["population_note"].lower()

    def test_blank_glucose_triggers_high_severity_warning_and_imputation(self, client: TestClient):
        payload = {
            "Pregnancies": 1,
            "Glucose": None,
            "BloodPressure": None,
            "SkinThickness": None,
            "Insulin": None,
            "BMI": None,
            "DiabetesPedigreeFunction": 0.35,
            "Age": 30,
        }
        r = client.post("/predict", json=payload)
        assert r.status_code == 200
        body = r.json()
        imputed_names = [item["feature"] for item in body["imputed_features"]]
        assert set(imputed_names) == {
            "Glucose",
            "BloodPressure",
            "SkinThickness",
            "Insulin",
            "BMI",
        }
        glucose_warnings = [w for w in body["warnings"] if w["code"] == "missing_glucose"]
        assert len(glucose_warnings) == 1
        assert glucose_warnings[0]["severity"] == "high"
        assert "much less reliable" in glucose_warnings[0]["message"].lower()

    def test_out_of_training_range_age_below_21_warns(self, client: TestClient):
        payload = {
            "Pregnancies": 0,
            "Glucose": 115,
            "BloodPressure": 70,
            "SkinThickness": 22,
            "Insulin": 90,
            "BMI": 24.5,
            "DiabetesPedigreeFunction": 0.3,
            "Age": 18,
        }
        r = client.post("/predict", json=payload)
        assert r.status_code == 200
        body = r.json()
        assert "Age" in body["out_of_range_features"]
        age_warn = [w for w in body["warnings"] if w["feature"] == "Age"]
        assert len(age_warn) == 1
        assert age_warn[0]["severity"] == "medium"
        assert "21" in age_warn[0]["message"]


class TestValidationErrors:
    @pytest.mark.parametrize(
        "bad_payload,expected_field",
        [
            (
                {
                    "Pregnancies": -1,
                    "Glucose": 120,
                    "DiabetesPedigreeFunction": 0.4,
                    "Age": 30,
                },
                "Pregnancies",
            ),
            (
                {
                    "Pregnancies": 1,
                    "Glucose": -5,
                    "DiabetesPedigreeFunction": 0.4,
                    "Age": 30,
                },
                "Glucose",
            ),
            (
                {
                    "Pregnancies": 1,
                    "Glucose": 10,
                    "DiabetesPedigreeFunction": 0.4,
                    "Age": 30,
                },
                "Glucose",
            ),
            (
                {
                    "Pregnancies": 1,
                    "Glucose": 120,
                    "DiabetesPedigreeFunction": 0.0,
                    "Age": 30,
                },
                "DiabetesPedigreeFunction",
            ),
            (
                {
                    "Pregnancies": 1,
                    "Glucose": 120,
                    "DiabetesPedigreeFunction": 0.4,
                },
                "Age",
            ),
            (
                {
                    "Pregnancies": 1,
                    "Glucose": 120,
                    "DiabetesPedigreeFunction": 0.4,
                    "Age": 30,
                    "UnexpectedField": 99,
                },
                "UnexpectedField",
            ),
            (
                {
                    "Pregnancies": 1,
                    "Glucose": "not-a-number",
                    "DiabetesPedigreeFunction": 0.4,
                    "Age": 30,
                },
                "Glucose",
            ),
        ],
    )
    def test_invalid_inputs_return_422(self, client: TestClient, bad_payload: dict, expected_field: str):
        r = client.post("/predict", json=bad_payload)
        assert r.status_code == 422
        body = r.json()
        assert body["error"] == "Validation failed"
        fields = [f["field"] for f in body["fields"]]
        assert expected_field in fields


class TestProductionCors:
    def test_parse_allowed_origins_defaults_to_localhost(self):
        origins = parse_allowed_origins("")
        assert "http://localhost:5173" in origins
        assert "*" not in origins

    def test_parse_allowed_origins_strips_slashes_and_rejects_wildcard(self):
        origins = parse_allowed_origins(" https://app.example.com/ , https://alt.example.com ")
        assert origins == ["https://app.example.com", "https://alt.example.com"]
        with pytest.raises(ValueError, match="explicit origin"):
            parse_allowed_origins("*")

    def test_cors_allows_only_configured_deployed_origin(self, monkeypatch):
        monkeypatch.setenv("ALLOWED_ORIGINS", "https://app.example.com/")
        prod_app = create_app(artifacts_dir=ARTIFACTS_DIR)
        with TestClient(prod_app) as c:
            ok = c.get("/health", headers={"Origin": "https://app.example.com"})
            assert ok.status_code == 200
            assert ok.headers.get("access-control-allow-origin") == "https://app.example.com"

            blocked_external = c.get("/health", headers={"Origin": "https://evil.example.com"})
            assert blocked_external.headers.get("access-control-allow-origin") is None

            blocked_local = c.get("/health", headers={"Origin": "http://localhost:5173"})
            assert blocked_local.headers.get("access-control-allow-origin") is None
