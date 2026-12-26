"""FastAPI backend serving the Diabetes Risk Estimate ML pipeline and artifacts."""

from __future__ import annotations

import json
import logging
import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from backend.schemas import (
    ImputedFeatureInfo,
    PredictionRequest,
    PredictionResponse,
    PredictionWarning,
)
from ml.preprocessing import ARTIFACTS_DIR, INVALID_ZERO_COLS

logger = logging.getLogger(__name__)


class ArtifactStore:
    def __init__(self, artifacts_dir: Path = ARTIFACTS_DIR) -> None:
        self.artifacts_dir = artifacts_dir
        self.model: Any = None
        self.metadata: dict[str, Any] = {}
        self.metrics: dict[str, Any] = {}
        self.feature_importance: dict[str, Any] = {}
        self.dataset_stats: dict[str, Any] = {}

    def load(self) -> None:
        model_path = self.artifacts_dir / "model.joblib"
        meta_path = self.artifacts_dir / "model_metadata.json"
        metrics_path = self.artifacts_dir / "metrics.json"
        fi_path = self.artifacts_dir / "feature_importance.json"
        stats_path = self.artifacts_dir / "dataset_stats.json"

        for p in [model_path, meta_path, metrics_path, fi_path, stats_path]:
            if not p.exists():
                raise FileNotFoundError(f"Required artifact not found: {p}")

        self.model = joblib.load(model_path)
        self.metadata = json.loads(meta_path.read_text(encoding="utf-8"))
        self.metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
        self.feature_importance = json.loads(fi_path.read_text(encoding="utf-8"))
        self.dataset_stats = json.loads(stats_path.read_text(encoding="utf-8"))


store = ArtifactStore()


@asynccontextmanager
async def lifespan(_app: FastAPI):
    store.load()
    logger.info("Loaded model artifact: %s", store.metadata.get("model_name"))
    yield


DEFAULT_DEV_ORIGINS = [
    "http://localhost:5173",
    "http://127.0.0.1:5173",
    "http://localhost:4173",
    "http://127.0.0.1:4173",
]


def parse_allowed_origins(raw: str | None = None) -> list[str]:
    """Return allowed CORS origins from ALLOWED_ORIGINS, or localhost defaults for dev.

    Wildcard '*' is rejected so production deployments stay restricted to explicit origins.
    """
    value = os.getenv("ALLOWED_ORIGINS") if raw is None else raw
    if not value or not value.strip():
        return list(DEFAULT_DEV_ORIGINS)

    origins = [item.strip().rstrip("/") for item in value.split(",") if item.strip()]
    if "*" in origins:
        raise ValueError("ALLOWED_ORIGINS must list explicit origin URLs and cannot contain '*'.")
    if not origins:
        return list(DEFAULT_DEV_ORIGINS)
    return origins


def create_app(
    artifacts_dir: Path | None = None,
    allowed_origins: list[str] | None = None,
) -> FastAPI:
    if artifacts_dir is not None:
        store.artifacts_dir = artifacts_dir

    cors_origins = parse_allowed_origins() if allowed_origins is None else allowed_origins
    if "*" in cors_origins:
        raise ValueError("allowed_origins must list explicit origin URLs and cannot contain '*'.")

    app = FastAPI(
        title="Diabetes Risk Estimate API (Educational)",
        description=(
            "Educational estimate of diabetes onset within 5 years based on the NIDDK "
            "Pima Indians Diabetes cohort (adult females aged 21+). Glucose and Insulin "
            "are 2-hour OGTT values, not fasting values. NOT a medical diagnosis."
        ),
        version="1.0.0",
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=cors_origins,
        allow_credentials=False,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["Content-Type"],
    )

    @app.exception_handler(RequestValidationError)
    async def validation_exception_handler(_request: Request, exc: RequestValidationError):
        friendly = []
        for err in exc.errors():
            loc = ".".join(str(part) for part in err.get("loc", []) if part != "body")
            friendly.append(
                {
                    "field": loc or "request",
                    "message": err.get("msg", "Invalid value"),
                    "type": err.get("type", "value_error"),
                }
            )
        return JSONResponse(
            status_code=422,
            content={
                "error": "Validation failed",
                "detail": "Please correct the highlighted input fields and try again.",
                "fields": friendly,
            },
        )

    def _ensure_loaded() -> None:
        if store.model is None:
            try:
                store.load()
            except FileNotFoundError as exc:
                raise HTTPException(status_code=503, detail=str(exc)) from exc

    @app.get("/health")
    def health() -> dict[str, Any]:
        _ensure_loaded()
        return {
            "status": "ok",
            "model_name": store.metadata["model_name"],
            "threshold": store.metadata["threshold"],
            "disclaimer": store.metadata["disclaimer"],
        }

    @app.get("/metadata")
    def get_metadata() -> dict[str, Any]:
        _ensure_loaded()
        return store.metadata

    @app.get("/metrics")
    def get_metrics() -> dict[str, Any]:
        _ensure_loaded()
        return store.metrics

    @app.get("/dataset/stats")
    def get_dataset_stats() -> dict[str, Any]:
        _ensure_loaded()
        return store.dataset_stats

    @app.get("/feature-importance")
    def get_feature_importance() -> dict[str, Any]:
        _ensure_loaded()
        return store.feature_importance

    @app.post("/predict", response_model=PredictionResponse)
    def predict(payload: PredictionRequest) -> PredictionResponse:
        _ensure_loaded()

        features: list[str] = store.metadata["features"]
        feat_meta: dict[str, Any] = store.metadata["feature_metadata"]
        ranges: dict[str, dict[str, float]] = store.metadata["training_feature_ranges"]
        invalid_zero_cols: list[str] = store.metadata.get("invalid_zero_cols", INVALID_ZERO_COLS)
        threshold: float = float(store.metadata["threshold"])

        # Extract imputer medians straight from the loaded fitted pipeline
        imputer_stats = store.model.named_steps["imputer"].statistics_
        imputer_medians = {col: float(val) for col, val in zip(features, imputer_stats)}

        raw_input = payload.model_dump()
        row: dict[str, float] = {}
        imputed_features: list[ImputedFeatureInfo] = []
        out_of_range_features: list[str] = []
        warnings: list[PredictionWarning] = []

        for col in features:
            val = raw_input.get(col)
            meta = feat_meta[col]

            if col in invalid_zero_cols and (val is None or val == 0):
                reason = "left blank" if val is None else "entered as 0 (missing placeholder)"
                row[col] = np.nan
                imputed_features.append(
                    ImputedFeatureInfo(
                        feature=col,
                        label=meta["label"],
                        reason=reason,
                        imputed_value=round(imputer_medians[col], 4),
                        unit=meta["unit"],
                    )
                )
                if col == "Glucose":
                    warnings.append(
                        PredictionWarning(
                            code="missing_glucose",
                            severity="high",
                            feature="Glucose",
                            message=(
                                "Glucose (2-hr OGTT) was left blank/missing and imputed with the "
                                f"training median ({imputer_medians[col]:.1f} mg/dL). Because Glucose is "
                                "by far the strongest predictor in this model, this estimate is much less reliable."
                            ),
                        )
                    )
                else:
                    warnings.append(
                        PredictionWarning(
                            code=f"imputed_{col.lower()}",
                            severity="info",
                            feature=col,
                            message=(
                                f"{meta['label']} was {reason} and imputed with the training median "
                                f"({imputer_medians[col]:.2f} {meta['unit']})."
                            ),
                        )
                    )
            else:
                if val is None:
                    raise HTTPException(status_code=422, detail=f"Field '{col}' is required.")
                fval = float(val)
                row[col] = fval
                col_range = ranges.get(col)
                if col_range is not None:
                    lo, hi = float(col_range["min"]), float(col_range["max"])
                    if fval < lo or fval > hi:
                        out_of_range_features.append(col)
                        if col == "Age" and fval < 21:
                            msg = (
                                f"Age ({fval:g} yrs) is below the training cohort minimum ({lo:g} yrs). "
                                "This dataset includes only adult women aged 21–81, so extrapolating below 21 is unreliable."
                            )
                        else:
                            msg = (
                                f"{meta['label']} ({fval:g} {meta['unit']}) is outside the range observed in "
                                f"the training data ({lo:g}–{hi:g} {meta['unit']}). Extrapolation may reduce reliability."
                            )
                        warnings.append(
                            PredictionWarning(
                                code=f"out_of_range_{col.lower()}",
                                severity="medium",
                                feature=col,
                                message=msg,
                            )
                        )

        input_df = pd.DataFrame([row], columns=features)
        try:
            prob = float(store.model.predict_proba(input_df)[0][1])
        except Exception as exc:
            logger.exception("Prediction failed")
            raise HTTPException(status_code=500, detail=f"Model inference failed: {exc}") from exc

        pred = int(prob >= threshold)
        risk_label = (
            "Elevated 5-Year Risk Estimate"
            if pred == 1
            else "Lower 5-Year Risk Estimate"
        )

        amendment = store.metadata.get("post_test_amendment", {})
        amendment_note = amendment.get("caveat") if amendment.get("amended") else None

        return PredictionResponse(
            model_name=store.metadata["model_name"],
            prediction=pred,
            risk_label=risk_label,
            probability=round(prob, 6),
            probability_pct=round(prob * 100, 2),
            threshold=threshold,
            imputed_features=imputed_features,
            out_of_range_features=out_of_range_features,
            warnings=warnings,
            estimate_statement=(
                "Educational estimate of diabetes onset within 5 years in this study population "
                "(not a medical diagnosis)."
            ),
            population_note=(
                "The training data covers only adult females aged 21–81 of Akimel O'odham (Pima) "
                "heritage (NIDDK cohort, 34.9% 5-year diabetes rate). Results may not generalize to other populations."
            ),
            ogtt_note=(
                "Glucose and Insulin values represent 2-hour oral glucose tolerance test (OGTT) "
                "measurements, not fasting blood values."
            ),
            disclaimer=store.metadata["disclaimer"],
            post_test_amendment_note=amendment_note,
            input_used={k: (None if pd.isna(v) else v) for k, v in row.items()},
        )

    return app


app = create_app()
