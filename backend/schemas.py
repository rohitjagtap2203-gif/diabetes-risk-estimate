"""Pydantic request and response schemas for the Diabetes Prediction API."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator


class PredictionRequest(BaseModel):
    """Patient measurements for an educational 5-year diabetes onset estimate.

    Glucose, BloodPressure, SkinThickness, Insulin, and BMI may be omitted or null;
    the pipeline will impute them using the training-set median.
    """

    model_config = ConfigDict(extra="forbid")

    Pregnancies: int = Field(
        ...,
        ge=0,
        le=25,
        description="Number of times pregnant (0 is valid).",
    )
    Glucose: float | None = Field(
        default=None,
        ge=0,
        le=500,
        description="2-hour OGTT plasma glucose concentration (mg/dL). Leave blank/null or 0 to impute.",
    )
    BloodPressure: float | None = Field(
        default=None,
        ge=0,
        le=200,
        description="Diastolic blood pressure (mm Hg). Leave blank/null or 0 to impute.",
    )
    SkinThickness: float | None = Field(
        default=None,
        ge=0,
        le=120,
        description="Triceps skin fold thickness (mm). Leave blank/null or 0 to impute.",
    )
    Insulin: float | None = Field(
        default=None,
        ge=0,
        le=1500,
        description="2-hour OGTT serum insulin (µU/mL). Leave blank/null or 0 to impute.",
    )
    BMI: float | None = Field(
        default=None,
        ge=0,
        le=80,
        description="Body mass index (kg/m²). Leave blank/null or 0 to impute.",
    )
    DiabetesPedigreeFunction: float = Field(
        ...,
        gt=0,
        le=5.0,
        description="Diabetes pedigree function (family-history genetic likelihood score).",
    )
    Age: int = Field(
        ...,
        ge=1,
        le=120,
        description="Age in years (training cohort includes only ages 21–81).",
    )

    @field_validator("Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI")
    @classmethod
    def check_positive_or_zero_missing(cls, v: float | None, info) -> float | None:
        if v is None or v == 0:
            return v
        hard_mins = {
            "Glucose": 20.0,
            "BloodPressure": 20.0,
            "SkinThickness": 1.0,
            "Insulin": 1.0,
            "BMI": 10.0,
        }
        min_val = hard_mins[info.field_name]
        if v < min_val:
            raise ValueError(
                f"{info.field_name} must be at least {min_val:g} (or leave blank/null to impute with training median)."
            )
        return v


class ImputedFeatureInfo(BaseModel):
    feature: str
    label: str
    reason: str
    imputed_value: float
    unit: str


class PredictionWarning(BaseModel):
    code: str
    severity: str  # "high" | "medium" | "info"
    feature: str | None = None
    message: str


class PredictionResponse(BaseModel):
    model_name: str
    prediction: int
    risk_label: str
    probability: float
    probability_pct: float
    threshold: float
    imputed_features: list[ImputedFeatureInfo]
    out_of_range_features: list[str]
    warnings: list[PredictionWarning]
    estimate_statement: str
    population_note: str
    ogtt_note: str
    disclaimer: str
    post_test_amendment_note: str | None = None
    input_used: dict[str, Any]
