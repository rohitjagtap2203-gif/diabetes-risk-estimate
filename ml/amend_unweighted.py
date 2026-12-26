"""Documented Post-Test Amendment: Deploy LogisticRegression (8 features, class_weight=None).

This amendment preserves all original Phase 2 selection results untouched inside
artifacts/metrics.json and explicitly records that the decision to switch from
class_weight='balanced' to class_weight=None was made AFTER viewing the test set.
No further model changes are made after this script runs.
"""

from __future__ import annotations

import json
import shutil
from datetime import datetime, timezone

import joblib
import numpy as np
from sklearn.calibration import calibration_curve
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from ml.preprocessing import (
    ARTIFACTS_DIR,
    DATA_PATH,
    FEATURE_METADATA,
    FEATURES_7,
    FEATURES_8,
    INVALID_ZERO_COLS,
    ZeroToNaNTransformer,
    load_dataset,
)
from ml.train import (
    CALIBRATION_BINS,
    INNER_SPLITS,
    N_BOOTSTRAP,
    OUTER_SPLITS,
    RANDOM_STATE,
    TEST_SIZE,
    _jsonable,
    bootstrap_test_cis,
    compute_curve_data,
    compute_metrics_at_threshold,
    evaluate_nested_cv,
    select_best_f1_threshold,
)


def main() -> None:
    metrics_path = ARTIFACTS_DIR / "metrics.json"
    metadata_path = ARTIFACTS_DIR / "model_metadata.json"
    fi_path = ARTIFACTS_DIR / "feature_importance.json"
    model_path = ARTIFACTS_DIR / "model.joblib"
    archived_balanced_path = ARTIFACTS_DIR / "model_phase2_balanced.joblib"
    baseline_path = ARTIFACTS_DIR / "baseline_model.joblib"

    # Load existing Phase 2 artifacts so original selection results remain intact
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    orig_fi = json.loads(fi_path.read_text(encoding="utf-8"))

    # Preserve original balanced model file for audit trail
    if model_path.exists() and not archived_balanced_path.exists():
        shutil.copy2(model_path, archived_balanced_path)

    # Preserve original Phase 2 test evaluation & metadata before updating deployed model
    if "phase2_original_test_evaluation" not in metrics:
        metrics["phase2_original_test_evaluation"] = {
            "model_name": metadata["model_name"],
            "selection": metrics["selection"],
            "threshold_selection": metrics["threshold_selection"],
            "winner_at_selected_threshold": metrics["test_evaluation"]["winner_at_selected_threshold"],
            "winner_at_05": metrics["test_evaluation"]["winner_at_05"],
            "winner_oof_calibration_curve": metrics["test_evaluation"]["winner_oof_calibration_curve"],
            "winner_curves": metrics["test_evaluation"]["winner_curves"],
            "feature_importance": orig_fi["importances"],
        }

    # Recreate exact same 80/20 split and 5-fold outer CV splits
    _, X_all, y_all = load_dataset(DATA_PATH)
    X_train, X_test, y_train, y_test = train_test_split(
        X_all,
        y_all,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y_all,
    )
    outer_cv = StratifiedKFold(n_splits=OUTER_SPLITS, shuffle=True, random_state=RANDOM_STATE)
    outer_splits = list(outer_cv.split(X_train, y_train))

    spec = {
        "name": "LogisticRegression__8_with_preg__none",
        "family": "LogisticRegression",
        "class_weight": None,
        "use_pregnancies": True,
        "features": FEATURES_8,
        "pipeline": Pipeline(
            [
                ("zero_to_nan", ZeroToNaNTransformer(columns=INVALID_ZERO_COLS)),
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                (
                    "clf",
                    LogisticRegression(
                        max_iter=2000,
                        random_state=RANDOM_STATE,
                        class_weight=None,
                    ),
                ),
            ]
        ),
        "param_grid": {"clf__C": [0.01, 0.1, 0.5, 1.0, 5.0, 10.0]},
    }

    print("Running nested 5x3 CV for LogisticRegression__8_with_preg__none (exact same folds)...", flush=True)
    cv_res = evaluate_nested_cv(spec, X_train, y_train, outer_splits)
    print(
        f"  CV ROC-AUC: {cv_res['cv_roc_auc_mean']:.4f} ± {cv_res['cv_roc_auc_std']:.4f} "
        f"| CV Brier: {cv_res['cv_brier_mean']:.4f} | CV F1@0.5: {cv_res['cv_f1_at_05_mean']:.4f}",
        flush=True,
    )

    # Choose threshold strictly from its own outer OOF CV predictions (max F1)
    threshold_info = select_best_f1_threshold(y_train.to_numpy(), cv_res["oof_probs"])
    chosen_threshold = threshold_info["threshold"]
    print(
        f"  OOF max-F1 threshold: {chosen_threshold:.6f} "
        f"(OOF F1={threshold_info['oof_f1_at_threshold']:.4f}, "
        f"P={threshold_info['oof_precision_at_threshold']:.4f}, "
        f"R={threshold_info['oof_recall_at_threshold']:.4f}, "
        f"vs F1@0.5={threshold_info['oof_f1_at_05']:.4f})",
        flush=True,
    )

    # Refit on full 80% train set using 5-fold CV for final C hyperparameter
    final_search = GridSearchCV(
        estimator=spec["pipeline"],
        param_grid=spec["param_grid"],
        scoring="roc_auc",
        cv=outer_cv,
        n_jobs=-1,
        refit=True,
    )
    final_search.fit(X_train[FEATURES_8], y_train)
    final_model = final_search.best_estimator_
    final_best_params = {k: _jsonable(v) for k, v in final_search.best_params_.items()}
    print(f"  Final refit best params: {final_best_params}", flush=True)

    # Evaluate on the 20% test set (explicitly flagged as POST-TEST amendment!)
    y_test_arr = y_test.to_numpy()
    test_prob = final_model.predict_proba(X_test[FEATURES_8])[:, 1]
    test_metrics_opt = compute_metrics_at_threshold(y_test_arr, test_prob, chosen_threshold)
    test_cis_opt = bootstrap_test_cis(y_test_arr, test_prob, chosen_threshold, n_bootstrap=N_BOOTSTRAP, seed=RANDOM_STATE)
    test_metrics_05 = compute_metrics_at_threshold(y_test_arr, test_prob, 0.5)
    test_cis_05 = bootstrap_test_cis(y_test_arr, test_prob, 0.5, n_bootstrap=N_BOOTSTRAP, seed=RANDOM_STATE)
    curves = compute_curve_data(y_test_arr, test_prob)

    oof_cal_true, oof_cal_pred = calibration_curve(
        y_train.to_numpy(), cv_res["oof_probs"], n_bins=CALIBRATION_BINS, strategy="quantile"
    )

    # Compute permutation feature importance on test set for deployed model
    perm = permutation_importance(
        final_model,
        X_test[FEATURES_8],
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
            for i, col in enumerate(FEATURES_8)
        ],
        key=lambda d: d["importance_mean"],
        reverse=True,
    )

    # Load baseline test metrics already stored for side-by-side console report
    base_test = metrics["test_evaluation"]["baseline_at_05"]

    print("\n=== DEPLOYED MODEL (AMENDED, POST-TEST) vs ORIGINAL 7-FEATURE RF BASELINE ===")
    for label, m, cis in [
        (f"Deployed ({spec['name']}) @ thr={chosen_threshold:.4f}", test_metrics_opt, test_cis_opt),
        (f"Deployed ({spec['name']}) @ thr=0.5000", test_metrics_05, test_cis_05),
        ("Original RF Baseline (7 feat, raw) @ thr=0.5000", base_test, base_test["bootstrap_95_ci"]),
    ]:
        print(f"\n{label}")
        for k in ["accuracy", "precision", "recall", "f1", "roc_auc", "brier_score"]:
            ci = cis[k]
            print(f"  {k:12s}: {m[k]:.4f}  (95% CI: {ci['lower']:.4f} – {ci['upper']:.4f})")
        print(f"  confusion_matrix: {m['confusion_matrix']}")

    print("\n=== OOF CALIBRATION CURVE (8 quantile bins, mean pred -> observed rate) ===")
    for pp, pt in zip(oof_cal_pred, oof_cal_true):
        print(f"  pred={pp:.4f}  ->  obs={pt:.4f}")

    print("\n=== TEST CALIBRATION CURVE (8 quantile bins, mean pred -> observed rate) ===")
    for pp, pt in zip(curves["calibration_curve"]["prob_pred"], curves["calibration_curve"]["prob_true"]):
        print(f"  pred={pp:.4f}  ->  obs={pt:.4f}")

    print("\n=== PERMUTATION FEATURE IMPORTANCE (Deployed model, Test ROC-AUC drop) ===")
    for item in perm_items:
        print(f"  {item['feature']:26s}: {item['importance_mean']:+.4f} ± {item['importance_std']:.4f}")

    # Save updated deployed pipeline
    joblib.dump(final_model, model_path)

    # Extract fitted training medians from the pipeline imputer (for transparent API display)
    imputer_medians = {
        col: round(float(val), 4)
        for col, val in zip(FEATURES_8, final_model.named_steps["imputer"].statistics_)
    }

    now_utc = datetime.now(timezone.utc).isoformat()
    amendment_record = {
        "amended": True,
        "amended_at_utc": now_utc,
        "made_after_test_set_viewed": True,
        "previous_selected_model": "LogisticRegression__8_with_preg__balanced",
        "deployed_model": spec["name"],
        "reason": (
            "Switched from class_weight='balanced' to class_weight=None because CV ROC-AUC "
            "is practically equal (0.8444 vs 0.8451) while CV Brier score is better "
            "(0.1508 vs 0.1600) without class-weight probability distortion."
        ),
        "caveat": (
            "IMPORTANT: This amendment was made AFTER the held-out test set had been viewed "
            "for the original Phase 2 winner. Therefore, the deployed model's test metrics "
            "are NOT a fully untouched out-of-sample estimate."
        ),
    }

    # Update metrics.json while preserving original Phase 2 selection results
    metrics["post_test_amendment"] = amendment_record
    metrics["deployed_model_summary"] = {
        "model_name": spec["name"],
        "family": spec["family"],
        "class_weight": "none",
        "use_pregnancies": True,
        "features": FEATURES_8,
        "final_best_params": final_best_params,
        "cv_roc_auc_mean": cv_res["cv_roc_auc_mean"],
        "cv_roc_auc_std": cv_res["cv_roc_auc_std"],
        "cv_brier_mean": cv_res["cv_brier_mean"],
        "cv_brier_std": cv_res["cv_brier_std"],
        "threshold_selection": threshold_info,
    }
    metrics["test_evaluation"]["deployed_at_selected_threshold"] = {
        **test_metrics_opt,
        "bootstrap_95_ci": test_cis_opt,
    }
    metrics["test_evaluation"]["deployed_at_05"] = {
        **test_metrics_05,
        "bootstrap_95_ci": test_cis_05,
    }
    metrics["test_evaluation"]["deployed_oof_calibration_curve"] = {
        "strategy": "quantile",
        "n_bins_requested": CALIBRATION_BINS,
        "prob_true": [round(float(x), 6) for x in oof_cal_true],
        "prob_pred": [round(float(x), 6) for x in oof_cal_pred],
    }
    metrics["test_evaluation"]["deployed_curves"] = curves
    metrics["calibration_note"] = (
        "Deployed model uses class_weight=None for better probability calibration than "
        "class_weight='balanced'. However, probabilities still reflect the NIDDK Pima Indian "
        "adult female (age 21+) cohort prevalence (34.9% 5-year onset) and are educational "
        "estimates only — not real-world general-population risk or a medical diagnosis."
    )

    # Update metadata for deployed model
    metadata["model_name"] = spec["name"]
    metadata["model_family"] = spec["family"]
    metadata["class_weight"] = "none"
    metadata["use_pregnancies"] = True
    metadata["features"] = FEATURES_8
    metadata["invalid_zero_cols"] = INVALID_ZERO_COLS
    metadata["threshold"] = chosen_threshold
    metadata["threshold_criterion"] = threshold_info["criterion"]
    metadata["best_params"] = final_best_params
    metadata["imputer_medians"] = imputer_medians
    metadata["post_test_amendment"] = amendment_record
    metadata["disclaimer"] = (
        "Educational estimate of diabetes onset within 5 years in the NIDDK Pima Indian "
        "adult female (age 21+) study population — NOT a medical diagnosis. "
        "Glucose and Insulin are 2-hour OGTT values, not fasting values."
    )
    metadata["generated_at_utc"] = now_utc

    fi_payload = {
        "method": "permutation_importance",
        "scoring": "roc_auc",
        "n_repeats": 30,
        "evaluated_on": "held_out_test_set (n=154; post-test amendment — see metrics.json)",
        "model_name": spec["name"],
        "importances": perm_items,
    }

    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    fi_path.write_text(json.dumps(fi_payload, indent=2), encoding="utf-8")

    # Sanity-check baseline file exists
    assert baseline_path.exists(), "Missing baseline_model.joblib"
    print("\nSaved amended artifacts successfully. Original Phase 2 results preserved in metrics.json & model_phase2_balanced.joblib.")


if __name__ == "__main__":
    main()
