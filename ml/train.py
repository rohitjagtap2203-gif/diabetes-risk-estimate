"""Phase 2 ML Training, Selection, Calibration, and Artifact Export Pipeline.

Strict leakage-free protocol:
1. Stratified 80/20 split BEFORE any model selection, tuning, or threshold choice.
2. Shared Stratified 5-fold outer CV on the 80% training set across all 12 candidates
   and the fair-comparison original 7-feature Random Forest baseline.
3. Hyperparameter grids tuned inside each outer training fold (inner 3-fold CV).
4. Logistic Regression preferred if within 1 outer-CV SD of the best mean ROC-AUC.
5. Decision threshold chosen strictly by maximizing F1 on outer out-of-fold predictions.
6. Final winning pipeline evaluated ONCE on the untouched 20% test set, with
   95% bootstrap confidence intervals, Brier score, calibration curve, ROC curve,
   and permutation feature importance.
"""

from __future__ import annotations

import hashlib
import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import scipy
import sklearn
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from ml.preprocessing import (
    APP_PATH,
    ARTIFACTS_DIR,
    DATA_PATH,
    DATASET_DOCUMENTATION,
    FEATURE_METADATA,
    FEATURES_7,
    FEATURES_8,
    INVALID_ZERO_COLS,
    TARGET_COL,
    ZeroToNaNTransformer,
    load_dataset,
)

RANDOM_STATE = 42
TEST_SIZE = 0.20
OUTER_SPLITS = 5
INNER_SPLITS = 3
N_BOOTSTRAP = 2000
CALIBRATION_BINS = 8


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def build_candidate_spec(
    family: str,
    class_weight: str | None,
    use_pregnancies: bool,
) -> dict[str, Any]:
    features = FEATURES_8 if use_pregnancies else FEATURES_7
    feat_label = "8_with_preg" if use_pregnancies else "7_no_preg"
    cw_label = "balanced" if class_weight == "balanced" else "none"
    name = f"{family}__{feat_label}__{cw_label}"

    zero_cols = [c for c in INVALID_ZERO_COLS if c in features]

    if family == "RandomForest":
        pipe = Pipeline(
            [
                ("zero_to_nan", ZeroToNaNTransformer(columns=zero_cols)),
                ("imputer", SimpleImputer(strategy="median")),
                (
                    "clf",
                    RandomForestClassifier(
                        random_state=RANDOM_STATE,
                        class_weight=class_weight,
                        n_jobs=1,
                    ),
                ),
            ]
        )
        grid = {
            "clf__n_estimators": [200, 300],
            "clf__max_depth": [5, 8, None],
            "clf__min_samples_leaf": [2, 5],
        }
    elif family == "LogisticRegression":
        pipe = Pipeline(
            [
                ("zero_to_nan", ZeroToNaNTransformer(columns=zero_cols)),
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                (
                    "clf",
                    LogisticRegression(
                        max_iter=2000,
                        random_state=RANDOM_STATE,
                        class_weight=class_weight,
                    ),
                ),
            ]
        )
        grid = {
            "clf__C": [0.01, 0.1, 0.5, 1.0, 5.0, 10.0],
        }
    elif family == "SVM":
        base_svc = SVC(
            kernel="rbf",
            class_weight=class_weight,
            random_state=RANDOM_STATE,
        )
        pipe = Pipeline(
            [
                ("zero_to_nan", ZeroToNaNTransformer(columns=zero_cols)),
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                (
                    "clf",
                    CalibratedClassifierCV(
                        estimator=base_svc,
                        method="sigmoid",
                        cv=3,
                        ensemble=False,
                    ),
                ),
            ]
        )
        grid = {
            "clf__estimator__C": [0.1, 0.5, 1.0, 5.0],
            "clf__estimator__gamma": ["scale", 0.05, 0.1],
        }
    else:
        raise ValueError(f"Unknown model family: {family}")

    return {
        "name": name,
        "family": family,
        "class_weight": class_weight,
        "use_pregnancies": use_pregnancies,
        "features": features,
        "pipeline": pipe,
        "param_grid": grid,
    }


def evaluate_nested_cv(
    spec: dict[str, Any],
    X_train_full: pd.DataFrame,
    y_train_full: pd.Series,
    outer_splits: list[tuple[np.ndarray, np.ndarray]],
) -> dict[str, Any]:
    """Run leak-free nested CV (outer 5-fold, inner 3-fold GridSearchCV)."""
    X_feat = X_train_full[spec["features"]].reset_index(drop=True)
    y_arr = y_train_full.to_numpy()
    oof_probs = np.zeros(len(y_arr), dtype=float)
    fold_aucs: list[float] = []
    fold_briers: list[float] = []
    fold_f1_05: list[float] = []
    fold_acc_05: list[float] = []
    fold_best_params: list[dict[str, Any]] = []

    for fold_idx, (tr_idx, val_idx) in enumerate(outer_splits):
        X_tr, y_tr = X_feat.iloc[tr_idx], y_arr[tr_idx]
        X_val, y_val = X_feat.iloc[val_idx], y_arr[val_idx]

        inner_cv = StratifiedKFold(
            n_splits=INNER_SPLITS,
            shuffle=True,
            random_state=RANDOM_STATE + fold_idx,
        )
        search = GridSearchCV(
            estimator=spec["pipeline"],
            param_grid=spec["param_grid"],
            scoring="roc_auc",
            cv=inner_cv,
            n_jobs=-1,
            refit=True,
        )
        search.fit(X_tr, y_tr)
        val_prob = search.best_estimator_.predict_proba(X_val)[:, 1]
        val_pred = (val_prob >= 0.5).astype(int)

        oof_probs[val_idx] = val_prob
        fold_aucs.append(float(roc_auc_score(y_val, val_prob)))
        fold_briers.append(float(brier_score_loss(y_val, val_prob)))
        fold_f1_05.append(float(f1_score(y_val, val_pred, zero_division=0)))
        fold_acc_05.append(float(accuracy_score(y_val, val_pred)))
        fold_best_params.append({k: _jsonable(v) for k, v in search.best_params_.items()})

    return {
        "name": spec["name"],
        "family": spec["family"],
        "class_weight": spec["class_weight"] or "none",
        "use_pregnancies": spec["use_pregnancies"],
        "n_features": len(spec["features"]),
        "features": spec["features"],
        "cv_roc_auc_mean": float(np.mean(fold_aucs)),
        "cv_roc_auc_std": float(np.std(fold_aucs, ddof=1)),
        "cv_roc_auc_folds": [round(x, 6) for x in fold_aucs],
        "cv_brier_mean": float(np.mean(fold_briers)),
        "cv_brier_std": float(np.std(fold_briers, ddof=1)),
        "cv_f1_at_05_mean": float(np.mean(fold_f1_05)),
        "cv_accuracy_at_05_mean": float(np.mean(fold_acc_05)),
        "oof_roc_auc": float(roc_auc_score(y_arr, oof_probs)),
        "oof_brier": float(brier_score_loss(y_arr, oof_probs)),
        "fold_best_params": fold_best_params,
        "oof_probs": oof_probs,
    }


def evaluate_baseline_cv(
    X_train_full: pd.DataFrame,
    y_train_full: pd.Series,
    outer_splits: list[tuple[np.ndarray, np.ndarray]],
) -> dict[str, Any]:
    """Evaluate original app.py 7-feature RF (no zero imputation, random_state=5) on exact same CV folds."""
    X_feat = X_train_full[FEATURES_7].reset_index(drop=True)
    y_arr = y_train_full.to_numpy()
    oof_probs = np.zeros(len(y_arr), dtype=float)
    fold_aucs, fold_briers, fold_f1_05, fold_acc_05 = [], [], [], []

    for tr_idx, val_idx in outer_splits:
        X_tr, y_tr = X_feat.iloc[tr_idx], y_arr[tr_idx]
        X_val, y_val = X_feat.iloc[val_idx], y_arr[val_idx]

        clf = RandomForestClassifier(n_estimators=200, random_state=5)
        clf.fit(X_tr, y_tr)
        val_prob = clf.predict_proba(X_val)[:, 1]
        val_pred = (val_prob >= 0.5).astype(int)

        oof_probs[val_idx] = val_prob
        fold_aucs.append(float(roc_auc_score(y_val, val_prob)))
        fold_briers.append(float(brier_score_loss(y_val, val_prob)))
        fold_f1_05.append(float(f1_score(y_val, val_pred, zero_division=0)))
        fold_acc_05.append(float(accuracy_score(y_val, val_pred)))

    return {
        "name": "Original_RF_Baseline__7_no_preg__none",
        "family": "OriginalRF",
        "class_weight": "none",
        "use_pregnancies": False,
        "n_features": len(FEATURES_7),
        "features": FEATURES_7,
        "cv_roc_auc_mean": float(np.mean(fold_aucs)),
        "cv_roc_auc_std": float(np.std(fold_aucs, ddof=1)),
        "cv_roc_auc_folds": [round(x, 6) for x in fold_aucs],
        "cv_brier_mean": float(np.mean(fold_briers)),
        "cv_brier_std": float(np.std(fold_briers, ddof=1)),
        "cv_f1_at_05_mean": float(np.mean(fold_f1_05)),
        "cv_accuracy_at_05_mean": float(np.mean(fold_acc_05)),
        "oof_roc_auc": float(roc_auc_score(y_arr, oof_probs)),
        "oof_brier": float(brier_score_loss(y_arr, oof_probs)),
        "oof_probs": oof_probs,
    }


def select_best_f1_threshold(y_true: np.ndarray, oof_probs: np.ndarray) -> dict[str, Any]:
    """Choose classification threshold strictly by maximizing F1 on out-of-fold CV predictions."""
    precisions, recalls, thresholds = precision_recall_curve(y_true, oof_probs)
    # precision_recall_curve returns len(thresholds) + 1 precision/recall entries
    p = precisions[:-1]
    r = recalls[:-1]
    denom = p + r
    f1s = np.where(denom > 0, 2 * p * r / denom, 0.0)

    best_idx = int(np.argmax(f1s))
    best_thresh = float(thresholds[best_idx])
    best_f1 = float(f1s[best_idx])

    preds_at_05 = (oof_probs >= 0.5).astype(int)
    f1_at_05 = float(f1_score(y_true, preds_at_05, zero_division=0))

    return {
        "criterion": "Maximize F1 score on outer out-of-fold CV predicted probabilities",
        "threshold": round(best_thresh, 6),
        "oof_f1_at_threshold": round(best_f1, 6),
        "oof_precision_at_threshold": round(float(p[best_idx]), 6),
        "oof_recall_at_threshold": round(float(r[best_idx]), 6),
        "oof_f1_at_05": round(f1_at_05, 6),
    }


def compute_metrics_at_threshold(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float,
) -> dict[str, Any]:
    y_pred = (y_prob >= threshold).astype(int)
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    return {
        "threshold": round(float(threshold), 6),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, y_prob)),
        "brier_score": float(brier_score_loss(y_true, y_prob)),
        "confusion_matrix": cm.tolist(),
    }


def bootstrap_test_cis(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float,
    n_bootstrap: int = N_BOOTSTRAP,
    seed: int = RANDOM_STATE,
) -> dict[str, dict[str, float]]:
    """Compute 95% percentile bootstrap CIs on the held-out test set."""
    rng = np.random.default_rng(seed)
    n = len(y_true)
    y_pred = (y_prob >= threshold).astype(int)

    stats: dict[str, list[float]] = {
        "accuracy": [],
        "precision": [],
        "recall": [],
        "f1": [],
        "roc_auc": [],
        "brier_score": [],
    }

    for _ in range(n_bootstrap):
        idx = rng.integers(0, n, size=n)
        yt = y_true[idx]
        yp = y_pred[idx]
        pr = y_prob[idx]
        stats["accuracy"].append(float(accuracy_score(yt, yp)))
        stats["precision"].append(float(precision_score(yt, yp, zero_division=0)))
        stats["recall"].append(float(recall_score(yt, yp, zero_division=0)))
        stats["f1"].append(float(f1_score(yt, yp, zero_division=0)))
        stats["brier_score"].append(float(brier_score_loss(yt, pr)))
        if len(np.unique(yt)) == 2:
            stats["roc_auc"].append(float(roc_auc_score(yt, pr)))

    cis: dict[str, dict[str, float]] = {}
    for metric, vals in stats.items():
        lo, hi = np.percentile(vals, [2.5, 97.5])
        cis[metric] = {
            "lower": round(float(lo), 4),
            "upper": round(float(hi), 4),
            "n_samples": len(vals),
        }
    return cis


def compute_curve_data(y_true: np.ndarray, y_prob: np.ndarray) -> dict[str, Any]:
    fpr, tpr, roc_thresholds = roc_curve(y_true, y_prob)
    prob_true_q, prob_pred_q = calibration_curve(
        y_true, y_prob, n_bins=CALIBRATION_BINS, strategy="quantile"
    )
    return {
        "roc_curve": {
            "fpr": [round(float(x), 6) for x in fpr],
            "tpr": [round(float(x), 6) for x in tpr],
            "thresholds": [
                round(float(x), 6) if np.isfinite(x) else None for x in roc_thresholds
            ],
        },
        "calibration_curve": {
            "strategy": "quantile",
            "n_bins_requested": CALIBRATION_BINS,
            "prob_true": [round(float(x), 6) for x in prob_true_q],
            "prob_pred": [round(float(x), 6) for x in prob_pred_q],
        },
    }


def compute_dataset_stats(df: pd.DataFrame) -> dict[str, Any]:
    """Compute full dataset analytics JSON for Phase 3 dashboard (no hardcoded values)."""
    df_nz = df.copy()
    for col in INVALID_ZERO_COLS:
        df_nz[col] = df_nz[col].replace(0, np.nan)

    vc = df[TARGET_COL].value_counts().sort_index()
    class_balance = {
        "0": {"label": "No Diabetes (5-yr)", "count": int(vc.get(0, 0)), "pct": round(float(vc.get(0, 0) / len(df) * 100), 2)},
        "1": {"label": "Diabetes (5-yr)", "count": int(vc.get(1, 0)), "pct": round(float(vc.get(1, 0) / len(df) * 100), 2)},
    }

    missingness = []
    for col in FEATURES_8:
        zeros = int((df[col] == 0).sum())
        is_missing = col in INVALID_ZERO_COLS
        missingness.append(
            {
                "feature": col,
                "label": FEATURE_METADATA[col]["label"],
                "zero_count": zeros,
                "zero_pct": round(zeros / len(df) * 100, 2),
                "zero_means_missing": is_missing,
                "valid_count": int(len(df) - zeros) if is_missing else int(len(df)),
            }
        )

    summary_stats = {}
    distributions = {}
    for col in FEATURES_8:
        raw_s = df[col]
        clean_s = df_nz[col].dropna() if col in INVALID_ZERO_COLS else raw_s
        summary_stats[col] = {
            "label": FEATURE_METADATA[col]["label"],
            "unit": FEATURE_METADATA[col]["unit"],
            "raw": {
                "min": round(float(raw_s.min()), 4),
                "q1": round(float(raw_s.quantile(0.25)), 4),
                "median": round(float(raw_s.median()), 4),
                "mean": round(float(raw_s.mean()), 4),
                "q3": round(float(raw_s.quantile(0.75)), 4),
                "max": round(float(raw_s.max()), 4),
                "std": round(float(raw_s.std()), 4),
            },
            "cleaned": {
                "count": int(clean_s.count()),
                "min": round(float(clean_s.min()), 4),
                "q1": round(float(clean_s.quantile(0.25)), 4),
                "median": round(float(clean_s.median()), 4),
                "mean": round(float(clean_s.mean()), 4),
                "q3": round(float(clean_s.quantile(0.75)), 4),
                "max": round(float(clean_s.max()), 4),
                "std": round(float(clean_s.std()), 4),
            },
        }

        # Histogram bins grouped by Outcome using cleaned (zero-as-NaN) values
        edges = np.histogram_bin_edges(clean_s.to_numpy(), bins=12)
        c0_vals = (df_nz.loc[df_nz[TARGET_COL] == 0, col] if col in INVALID_ZERO_COLS else df.loc[df[TARGET_COL] == 0, col]).dropna().to_numpy()
        c1_vals = (df_nz.loc[df_nz[TARGET_COL] == 1, col] if col in INVALID_ZERO_COLS else df.loc[df[TARGET_COL] == 1, col]).dropna().to_numpy()
        h0, _ = np.histogram(c0_vals, bins=edges)
        h1, _ = np.histogram(c1_vals, bins=edges)
        distributions[col] = {
            "label": FEATURE_METADATA[col]["label"],
            "unit": FEATURE_METADATA[col]["unit"],
            "zero_excluded": col in INVALID_ZERO_COLS,
            "bins": [
                {
                    "range": f"{edges[i]:.1f}–{edges[i + 1]:.1f}" if col in ("BMI", "DiabetesPedigreeFunction") else f"{edges[i]:.0f}–{edges[i + 1]:.0f}",
                    "bin_start": round(float(edges[i]), 3),
                    "bin_end": round(float(edges[i + 1]), 3),
                    "outcome_0": int(h0[i]),
                    "outcome_1": int(h1[i]),
                }
                for i in range(len(edges) - 1)
            ],
        }

    corr_cols = FEATURES_8 + [TARGET_COL]
    corr_clean = df_nz[corr_cols].corr(numeric_only=True).round(4)
    corr_matrix = {
        "columns": corr_cols,
        "values": corr_clean.to_numpy().tolist(),
    }

    rows_with_any_invalid_zero = int((df[INVALID_ZERO_COLS] == 0).any(axis=1).sum())

    return {
        "n_rows": int(len(df)),
        "n_columns": int(df.shape[1]),
        "n_duplicates": int(df.duplicated().sum()),
        "rows_with_any_invalid_zero": rows_with_any_invalid_zero,
        "rows_with_any_invalid_zero_pct": round(rows_with_any_invalid_zero / len(df) * 100, 2),
        "class_balance": class_balance,
        "missingness": missingness,
        "summary_stats": summary_stats,
        "distributions": distributions,
        "correlation_matrix_zero_as_nan": corr_matrix,
        "documentation": DATASET_DOCUMENTATION,
    }


def compute_training_ranges(X_train: pd.DataFrame, features: list[str]) -> dict[str, dict[str, Any]]:
    """Compute observed min/max/median ranges strictly on training data for out-of-range warnings."""
    ranges: dict[str, dict[str, Any]] = {}
    for col in features:
        s = X_train[col].copy()
        if col in INVALID_ZERO_COLS:
            s_valid = s.replace(0, np.nan).dropna()
        else:
            s_valid = s.dropna()
        ranges[col] = {
            "min": round(float(s_valid.min()), 4),
            "max": round(float(s_valid.max()), 4),
            "median": round(float(s_valid.median()), 4),
            "q1": round(float(s_valid.quantile(0.25)), 4),
            "q3": round(float(s_valid.quantile(0.75)), 4),
        }
    return ranges


def _jsonable(val: Any) -> Any:
    if isinstance(val, (np.integer,)):
        return int(val)
    if isinstance(val, (np.floating,)):
        return float(val)
    return val


def main() -> None:
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    df, X_all, y_all = load_dataset(DATA_PATH)

    # 1. Stratified 80/20 split BEFORE any exploration/tuning/selection
    X_train, X_test, y_train, y_test = train_test_split(
        X_all,
        y_all,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y_all,
    )
    print(f"Split: stratified 80/20 (train={len(X_train)}, test={len(X_test)}, seed={RANDOM_STATE})")
    print(
        f"Train class counts: {y_train.value_counts().sort_index().to_dict()} | "
        f"Test class counts: {y_test.value_counts().sort_index().to_dict()}"
    )

    # 2. Shared outer stratified 5-fold CV splits
    outer_cv = StratifiedKFold(
        n_splits=OUTER_SPLITS,
        shuffle=True,
        random_state=RANDOM_STATE,
    )
    outer_splits = list(outer_cv.split(X_train, y_train))

    # 3. Evaluate all 12 candidate configs via nested CV
    specs: list[dict[str, Any]] = []
    for family in ["RandomForest", "LogisticRegression", "SVM"]:
        for cw in [None, "balanced"]:
            for use_preg in [False, True]:
                specs.append(build_candidate_spec(family, cw, use_preg))

    print(f"\nRunning nested {OUTER_SPLITS}x{INNER_SPLITS}-fold CV for {len(specs)} candidates + original RF baseline...")
    cv_results: list[dict[str, Any]] = []
    for spec in specs:
        res = evaluate_nested_cv(spec, X_train, y_train, outer_splits)
        cv_results.append(res)
        print(
            f"  {res['name']:38s} | CV ROC-AUC: {res['cv_roc_auc_mean']:.4f} ± {res['cv_roc_auc_std']:.4f} "
            f"| Brier: {res['cv_brier_mean']:.4f} | F1@0.5: {res['cv_f1_at_05_mean']:.4f}",
            flush=True,
        )

    baseline_cv = evaluate_baseline_cv(X_train, y_train, outer_splits)
    print(
        f"  {baseline_cv['name']:38s} | CV ROC-AUC: {baseline_cv['cv_roc_auc_mean']:.4f} ± {baseline_cv['cv_roc_auc_std']:.4f} "
        f"| Brier: {baseline_cv['cv_brier_mean']:.4f} | F1@0.5: {baseline_cv['cv_f1_at_05_mean']:.4f}"
    )

    # 4. Model selection strictly on outer-CV ROC-AUC (with simplicity rule for LR)
    ranked = sorted(cv_results, key=lambda r: r["cv_roc_auc_mean"], reverse=True)
    top_candidate = ranked[0]
    cutoff = top_candidate["cv_roc_auc_mean"] - top_candidate["cv_roc_auc_std"]
    lr_candidates = [r for r in ranked if r["family"] == "LogisticRegression"]
    best_lr = lr_candidates[0]

    if best_lr["cv_roc_auc_mean"] >= cutoff and top_candidate["family"] != "LogisticRegression":
        selected = best_lr
        selection_reason = (
            f"Selected {best_lr['name']} under simplicity rule: Logistic Regression "
            f"CV ROC-AUC ({best_lr['cv_roc_auc_mean']:.4f}) is within 1 CV SD "
            f"({top_candidate['cv_roc_auc_std']:.4f}) of top candidate {top_candidate['name']} "
            f"({top_candidate['cv_roc_auc_mean']:.4f}; cutoff={cutoff:.4f})."
        )
    else:
        selected = top_candidate
        selection_reason = (
            f"Selected top candidate {top_candidate['name']} by outer-CV mean ROC-AUC "
            f"({top_candidate['cv_roc_auc_mean']:.4f} ± {top_candidate['cv_roc_auc_std']:.4f})."
        )

    print(f"\nSELECTION: {selection_reason}")

    # 5. Select threshold strictly from outer out-of-fold CV predictions
    threshold_info = select_best_f1_threshold(y_train.to_numpy(), selected["oof_probs"])
    chosen_threshold = threshold_info["threshold"]
    print(
        f"THRESHOLD (OOF max-F1): {chosen_threshold:.4f} "
        f"(OOF F1={threshold_info['oof_f1_at_threshold']:.4f}, "
        f"P={threshold_info['oof_precision_at_threshold']:.4f}, "
        f"R={threshold_info['oof_recall_at_threshold']:.4f}, "
        f"vs F1@0.5={threshold_info['oof_f1_at_05']:.4f})"
    )

    # 6. Refit winning candidate pipeline on full 80% train set using 5-fold CV for final hyperparams
    selected_spec = next(s for s in specs if s["name"] == selected["name"])
    final_search = GridSearchCV(
        estimator=selected_spec["pipeline"],
        param_grid=selected_spec["param_grid"],
        scoring="roc_auc",
        cv=outer_cv,
        n_jobs=-1,
        refit=True,
    )
    final_search.fit(X_train[selected["features"]], y_train)
    final_model = final_search.best_estimator_
    final_best_params = {k: _jsonable(v) for k, v in final_search.best_params_.items()}
    print(f"Final refit best params (on 80% train CV): {final_best_params}")

    # Fit original 7-feature RF baseline on exact same 80% train set
    baseline_model = RandomForestClassifier(n_estimators=200, random_state=5)
    baseline_model.fit(X_train[FEATURES_7], y_train)

    # 7. SINGLE evaluation on the untouched 20% test set (NEVER tune after this!)
    y_test_arr = y_test.to_numpy()
    win_test_prob = final_model.predict_proba(X_test[selected["features"]])[:, 1]
    base_test_prob = baseline_model.predict_proba(X_test[FEATURES_7])[:, 1]

    win_test_metrics_opt = compute_metrics_at_threshold(y_test_arr, win_test_prob, chosen_threshold)
    win_test_cis_opt = bootstrap_test_cis(y_test_arr, win_test_prob, chosen_threshold)
    win_test_metrics_05 = compute_metrics_at_threshold(y_test_arr, win_test_prob, 0.5)
    win_test_cis_05 = bootstrap_test_cis(y_test_arr, win_test_prob, 0.5)
    win_curves = compute_curve_data(y_test_arr, win_test_prob)

    base_test_metrics_05 = compute_metrics_at_threshold(y_test_arr, base_test_prob, 0.5)
    base_test_cis_05 = bootstrap_test_cis(y_test_arr, base_test_prob, 0.5)
    base_curves = compute_curve_data(y_test_arr, base_test_prob)

    # Permutation feature importance on held-out test set
    perm = permutation_importance(
        final_model,
        X_test[selected["features"]],
        y_test_arr,
        n_repeats=30,
        random_state=RANDOM_STATE,
        scoring="roc_auc",
    )
    perm_items = sorted(
        [
            {
                "feature": col,
                "label": FEATURE_METADATA[col]["label"],
                "importance_mean": round(float(perm.importances_mean[i]), 6),
                "importance_std": round(float(perm.importances_std[i]), 6),
            }
            for i, col in enumerate(selected["features"])
        ],
        key=lambda d: d["importance_mean"],
        reverse=True,
    )

    print("\n=== HELD-OUT TEST SET (n=154) — WINNER vs ORIGINAL 7-FEATURE RF ===")
    for label, m, cis in [
        (f"Winner ({selected['name']}) @ thr={chosen_threshold:.4f}", win_test_metrics_opt, win_test_cis_opt),
        (f"Winner ({selected['name']}) @ thr=0.5000", win_test_metrics_05, win_test_cis_05),
        ("Original RF Baseline (7 feat, raw) @ thr=0.5000", base_test_metrics_05, base_test_cis_05),
    ]:
        print(f"\n{label}")
        for k in ["accuracy", "precision", "recall", "f1", "roc_auc", "brier_score"]:
            ci = cis[k]
            print(f"  {k:12s}: {m[k]:.4f}  (95% CI: {ci['lower']:.4f} – {ci['upper']:.4f})")
        print(f"  confusion_matrix: {m['confusion_matrix']}")

    print("\n=== PERMUTATION FEATURE IMPORTANCE (Test ROC-AUC drop, 30 repeats) ===")
    for item in perm_items:
        print(f"  {item['feature']:26s}: {item['importance_mean']:+.4f} ± {item['importance_std']:.4f}")

    # 8. Save artifacts
    joblib.dump(final_model, ARTIFACTS_DIR / "model.joblib")
    joblib.dump(baseline_model, ARTIFACTS_DIR / "baseline_model.joblib")

    # Strip large raw OOF arrays before writing JSON
    cv_table_json = []
    for r in ranked:
        cv_table_json.append({k: v for k, v in r.items() if k != "oof_probs"})
    baseline_cv_json = {k: v for k, v in baseline_cv.items() if k != "oof_probs"}

    # Save OOF calibration curve for selected model (useful for checking class_weight effect)
    oof_cal_true, oof_cal_pred = calibration_curve(
        y_train.to_numpy(), selected["oof_probs"], n_bins=CALIBRATION_BINS, strategy="quantile"
    )

    metrics_payload = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "split": {
            "strategy": "stratified_80_20",
            "random_state": RANDOM_STATE,
            "n_total": int(len(df)),
            "n_train": int(len(X_train)),
            "n_test": int(len(X_test)),
            "train_class_counts": {str(k): int(v) for k, v in y_train.value_counts().sort_index().items()},
            "test_class_counts": {str(k): int(v) for k, v in y_test.value_counts().sort_index().items()},
            "outer_cv_folds": OUTER_SPLITS,
            "inner_cv_folds": INNER_SPLITS,
        },
        "selection": {
            "rule": "Highest outer-CV mean ROC-AUC; prefer LogisticRegression if within 1 CV SD of top candidate.",
            "top_candidate": top_candidate["name"],
            "top_cv_roc_auc_mean": round(top_candidate["cv_roc_auc_mean"], 6),
            "top_cv_roc_auc_std": round(top_candidate["cv_roc_auc_std"], 6),
            "simplicity_cutoff": round(cutoff, 6),
            "best_lr_candidate": best_lr["name"],
            "best_lr_cv_roc_auc_mean": round(best_lr["cv_roc_auc_mean"], 6),
            "selected_model": selected["name"],
            "reason": selection_reason,
            "final_best_params": final_best_params,
        },
        "threshold_selection": threshold_info,
        "cv_comparison": cv_table_json,
        "baseline_cv": baseline_cv_json,
        "test_evaluation": {
            "bootstrap_iterations": N_BOOTSTRAP,
            "winner_at_selected_threshold": {
                **win_test_metrics_opt,
                "bootstrap_95_ci": win_test_cis_opt,
            },
            "winner_at_05": {
                **win_test_metrics_05,
                "bootstrap_95_ci": win_test_cis_05,
            },
            "winner_oof_calibration_curve": {
                "strategy": "quantile",
                "n_bins_requested": CALIBRATION_BINS,
                "prob_true": [round(float(x), 6) for x in oof_cal_true],
                "prob_pred": [round(float(x), 6) for x in oof_cal_pred],
            },
            "winner_curves": win_curves,
            "baseline_at_05": {
                **base_test_metrics_05,
                "bootstrap_95_ci": base_test_cis_05,
            },
            "baseline_curves": base_curves,
        },
        "calibration_note": (
            "If class_weight='balanced' is used, raw predicted probabilities are shifted upward "
            "relative to empirical prevalence. Always review the Brier score and calibration curve "
            "before interpreting probabilities as estimated risk."
        ),
    }

    training_ranges = compute_training_ranges(X_train, selected["features"])
    metadata_payload = {
        "model_name": selected["name"],
        "model_family": selected["family"],
        "class_weight": selected["class_weight"],
        "use_pregnancies": selected["use_pregnancies"],
        "features": selected["features"],
        "invalid_zero_cols": [c for c in INVALID_ZERO_COLS if c in selected["features"]],
        "threshold": chosen_threshold,
        "threshold_criterion": threshold_info["criterion"],
        "best_params": final_best_params,
        "training_feature_ranges": training_ranges,
        "feature_metadata": {c: FEATURE_METADATA[c] for c in selected["features"]},
        "dataset_documentation": DATASET_DOCUMENTATION,
        "disclaimer": (
            "Educational risk estimate only — NOT a medical diagnosis. "
            "Trained on the NIDDK Pima Indians Diabetes cohort (adult females aged 21–81); "
            "consult a qualified healthcare professional for clinical advice."
        ),
        "versions": {
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scikit_learn": sklearn.__version__,
            "scipy": scipy.__version__,
            "joblib": joblib.__version__,
        },
        "source_sha256": {
            "app.py": sha256_file(APP_PATH),
            "diabetes.csv": sha256_file(DATA_PATH),
        },
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
    }

    fi_payload = {
        "method": "permutation_importance",
        "scoring": "roc_auc",
        "n_repeats": 30,
        "evaluated_on": "held_out_test_set (n=154)",
        "model_name": selected["name"],
        "importances": perm_items,
    }

    dataset_stats_payload = compute_dataset_stats(df)

    (ARTIFACTS_DIR / "metrics.json").write_text(json.dumps(metrics_payload, indent=2), encoding="utf-8")
    (ARTIFACTS_DIR / "model_metadata.json").write_text(json.dumps(metadata_payload, indent=2), encoding="utf-8")
    (ARTIFACTS_DIR / "feature_importance.json").write_text(json.dumps(fi_payload, indent=2), encoding="utf-8")
    (ARTIFACTS_DIR / "dataset_stats.json").write_text(json.dumps(dataset_stats_payload, indent=2), encoding="utf-8")

    print(f"\nSaved artifacts to {ARTIFACTS_DIR}")


if __name__ == "__main__":
    main()
