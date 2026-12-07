#!/usr/bin/env python3
"""Subject-disjoint Wave 6 candidate-model calibration and threshold analysis."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedGroupKFold, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from elderly_depression.models.incremental_validation import (  # noqa: E402
    expected_calibration_error,
)


EXCLUDE = {
    "id",
    "wave",
    "source_year",
    "cesd_score",
    "depression",
    "iadl_score",
    "sleep_hours",
    "chronic_brain_atrophye",
    "comorbidity_known_count",
}


def _prepare_X(frame: pd.DataFrame, features: list[str]) -> pd.DataFrame:
    x = frame[features].copy()
    numeric = x.select_dtypes(include=[np.number]).columns
    categorical = x.columns.difference(numeric)
    x[numeric] = x[numeric].fillna(x[numeric].median())
    for column in categorical:
        x[column] = x[column].fillna("UNK")
    if len(categorical):
        x = pd.get_dummies(x, columns=list(categorical), drop_first=True)
    return x.fillna(0)


def _new_model(family: str):
    if family == "logistic":
        return make_pipeline(
            SimpleImputer(strategy="median", keep_empty_features=True),
            StandardScaler(),
            LogisticRegression(
                max_iter=2500,
                class_weight="balanced",
                random_state=42,
            ),
        )
    return make_pipeline(
        SimpleImputer(strategy="median", keep_empty_features=True),
        RandomForestClassifier(
            n_estimators=200,
            min_samples_leaf=4,
            class_weight="balanced_subsample",
            n_jobs=-1,
            random_state=42,
        ),
    )


def _threshold(y_true: np.ndarray, probability: np.ndarray) -> float:
    candidates = np.unique(
        np.quantile(probability, np.linspace(0.02, 0.98, 97))
    )
    scored = [
        (
            f1_score(
                y_true,
                (probability >= threshold).astype(int),
                zero_division=0,
            ),
            threshold,
        )
        for threshold in candidates
    ]
    return float(max(scored, key=lambda item: (item[0], -item[1]))[1])


def _logit(probability: np.ndarray) -> np.ndarray:
    clipped = np.clip(probability, 1e-6, 1 - 1e-6)
    return np.log(clipped / (1 - clipped)).reshape(-1, 1)


def _fit_calibrator(
    method: str,
    probability: np.ndarray,
    y_true: np.ndarray,
):
    if method == "sigmoid":
        model = LogisticRegression(
            C=1e6,
            solver="lbfgs",
            max_iter=2000,
        )
        model.fit(_logit(probability), y_true)
        return lambda values: model.predict_proba(_logit(values))[:, 1]
    model = IsotonicRegression(
        y_min=0.0,
        y_max=1.0,
        out_of_bounds="clip",
    )
    model.fit(probability, y_true)
    return lambda values: model.predict(values)


def _score(
    y_true: np.ndarray,
    probability: np.ndarray,
    threshold: float,
) -> dict:
    prediction = (probability >= threshold).astype(int)
    return {
        "auc": float(roc_auc_score(y_true, probability)),
        "pr_auc": float(average_precision_score(y_true, probability)),
        "brier": float(brier_score_loss(y_true, probability)),
        "ece": float(expected_calibration_error(y_true, probability)),
        "f1": float(f1_score(y_true, prediction, zero_division=0)),
        "precision": float(precision_score(y_true, prediction, zero_division=0)),
        "recall": float(recall_score(y_true, prediction, zero_division=0)),
    }


def _bootstrap_delta(
    groups: pd.Series,
    y_true: np.ndarray,
    reference: np.ndarray,
    candidate: np.ndarray,
    metric: str,
    repeats: int,
) -> list[float]:
    rng = np.random.default_rng(42)
    group_values = groups.astype(str).to_numpy()
    unique_groups = np.unique(group_values)
    positions = {
        group: np.flatnonzero(group_values == group)
        for group in unique_groups
    }
    values = []
    for _ in range(repeats):
        sampled = rng.choice(unique_groups, len(unique_groups), replace=True)
        indices = np.concatenate([positions[group] for group in sampled])
        y = y_true[indices]
        if len(np.unique(y)) < 2:
            continue
        if metric == "brier":
            values.append(
                brier_score_loss(y, candidate[indices])
                - brier_score_loss(y, reference[indices])
            )
        elif metric == "ece":
            values.append(
                expected_calibration_error(y, candidate[indices])
                - expected_calibration_error(y, reference[indices])
            )
        else:
            raise ValueError(metric)
    return [
        float(np.percentile(values, 2.5)),
        float(np.percentile(values, 97.5)),
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        default=str(PROJECT_ROOT / "data" / "charls_standardized_with_wave6.csv"),
    )
    parser.add_argument(
        "--output-dir",
        default=str(PROJECT_ROOT / "output" / "charls_wave6_calibration"),
    )
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--bootstrap", type=int, default=300)
    args = parser.parse_args()

    data = pd.read_csv(args.input, low_memory=False)
    data["id"] = data["id"].astype(str).str.strip()
    base = data[data["wave"] < 6].copy()
    wave6 = data[data["wave"] == 6].dropna(subset=["depression"]).copy()
    if wave6.empty:
        raise SystemExit("Combined table does not contain Wave 6")
    if "indoor_walking_difficulty" in wave6.columns:
        base["indoor_walking_difficulty"] = np.nan
    features = [
        column
        for column in base.columns
        if column not in EXCLUDE and base[column].notna().any()
    ]
    if (
        "indoor_walking_difficulty" in wave6.columns
        and "indoor_walking_difficulty" not in features
    ):
        features.append("indoor_walking_difficulty")
    splitter = StratifiedGroupKFold(
        n_splits=max(2, args.folds),
        shuffle=True,
        random_state=42,
    )
    variants = [
        ("raw_0.5", "raw", "fixed"),
        ("raw_f1", "raw", "validation_f1"),
        ("sigmoid_0.5", "sigmoid", "fixed"),
        ("sigmoid_f1", "sigmoid", "validation_f1"),
        ("isotonic_0.5", "isotonic", "fixed"),
        ("isotonic_f1", "isotonic", "validation_f1"),
    ]
    oof = {
        (family, variant): np.full(len(wave6), np.nan, dtype=float)
        for family in ("logistic", "random_forest")
        for variant, _, _ in variants
    }
    threshold_rows = []
    fold_rows = []
    y_wave6 = wave6["depression"].astype(int).to_numpy()
    groups = wave6["id"].astype(str)
    for fold, (_, test_index) in enumerate(
        splitter.split(wave6, y_wave6, groups),
        start=1,
    ):
        test_ids = set(groups.iloc[test_index])
        train_base = base[~base["id"].isin(test_ids)].copy()
        wave6_train_pool = wave6[
            ~wave6["id"].isin(test_ids)
        ].reset_index(drop=False)
        fit_wave6, calibration_wave6 = train_test_split(
            wave6_train_pool,
            test_size=0.2,
            random_state=42 + fold,
            stratify=wave6_train_pool["depression"],
        )
        train_frame = pd.concat(
            [train_base, fit_wave6.drop(columns=["index"], errors="ignore")],
            ignore_index=True,
        )
        test_frame = wave6.iloc[test_index].copy()
        x_train = _prepare_X(train_frame, features)
        x_calibration = _prepare_X(
            calibration_wave6,
            features,
        ).reindex(columns=x_train.columns, fill_value=0)
        x_test = _prepare_X(test_frame, features).reindex(
            columns=x_train.columns,
            fill_value=0,
        )
        y_train = train_frame["depression"].astype(int)
        y_calibration = calibration_wave6["depression"].astype(int).to_numpy()
        y_test = y_wave6[test_index]
        for family in ("logistic", "random_forest"):
            fitted = _new_model(family)
            fitted.fit(x_train, y_train)
            raw_calibration = fitted.predict_proba(x_calibration)[:, 1]
            raw_test = fitted.predict_proba(x_test)[:, 1]
            probability_by_method = {
                "raw": raw_test,
            }
            calibration_probability_by_method = {
                "raw": raw_calibration,
            }
            for method in ("sigmoid", "isotonic"):
                calibrator = _fit_calibrator(
                    method,
                    raw_calibration,
                    y_calibration,
                )
                probability_by_method[method] = calibrator(raw_test)
                calibration_probability_by_method[method] = (
                    calibrator(raw_calibration)
                )
            for variant, method, threshold_rule in variants:
                threshold = (
                    0.5
                    if threshold_rule == "fixed"
                    else _threshold(
                        y_calibration,
                        calibration_probability_by_method[method],
                    )
                )
                probability = probability_by_method[method]
                oof[(family, variant)][test_index] = probability
                threshold_rows.append(
                    {
                        "fold": fold,
                        "model": family,
                        "variant": variant,
                        "threshold_rule": threshold_rule,
                        "threshold": threshold,
                    }
                )
                fold_rows.append(
                    {
                        "fold": fold,
                        "model": family,
                        "variant": variant,
                        "n_train": len(train_frame),
                        "n_calibration": len(calibration_wave6),
                        "n_test": len(test_frame),
                        **_score(y_test, probability, threshold),
                    }
                )

    fold_report = pd.DataFrame(fold_rows)
    threshold_report = pd.DataFrame(threshold_rows)
    summary_rows = []
    for (family, variant), probability in oof.items():
        thresholds = threshold_report[
            (threshold_report["model"] == family)
            & (threshold_report["variant"] == variant)
        ]["threshold"].to_numpy()
        rows = fold_report[
            (fold_report["model"] == family)
            & (fold_report["variant"] == variant)
        ]
        summary_rows.append(
            {
                "model": family,
                "variant": variant,
                "n_rows": len(wave6),
                "auc": float(roc_auc_score(y_wave6, probability)),
                "pr_auc": float(
                    average_precision_score(y_wave6, probability)
                ),
                "brier": float(brier_score_loss(y_wave6, probability)),
                "ece": float(
                    expected_calibration_error(y_wave6, probability)
                ),
                "mean_threshold": float(np.mean(thresholds)),
                "threshold_std": float(np.std(thresholds)),
                "f1_fold_mean": float(rows["f1"].mean()),
                "f1_fold_std": float(rows["f1"].std(ddof=1)),
            }
        )
    summary = pd.DataFrame(summary_rows)

    comparison_rows = []
    for family in ("logistic", "random_forest"):
        reference = oof[(family, "raw_0.5")]
        for candidate_variant in (
            "sigmoid_0.5",
            "isotonic_0.5",
            "raw_f1",
            "sigmoid_f1",
            "isotonic_f1",
        ):
            row = {
                "model": family,
                "reference": "raw_0.5",
                "candidate": candidate_variant,
            }
            for metric in ("brier", "ece"):
                row[f"{metric}_delta_ci_low"], row[
                    f"{metric}_delta_ci_high"
                ] = _bootstrap_delta(
                    groups,
                    y_wave6,
                    reference,
                    oof[(family, candidate_variant)],
                    metric,
                    max(0, args.bootstrap),
                )
            comparison_rows.append(row)
    comparisons = pd.DataFrame(comparison_rows)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    summary.to_csv(
        output_dir / "summary.csv",
        index=False,
        encoding="utf-8-sig",
    )
    fold_report.to_csv(
        output_dir / "folds.csv",
        index=False,
        encoding="utf-8-sig",
    )
    threshold_report.to_csv(
        output_dir / "thresholds.csv",
        index=False,
        encoding="utf-8-sig",
    )
    comparisons.to_csv(
        output_dir / "comparisons.csv",
        index=False,
        encoding="utf-8-sig",
    )
    pd.DataFrame(
        {
            "id": wave6["id"],
            "depression": y_wave6,
            **{
                f"{family}__{variant}": probability
                for (family, variant), probability in oof.items()
            },
        }
    ).to_csv(
        output_dir / "oof_predictions.csv",
        index=False,
        encoding="utf-8-sig",
    )
    audit = {
        "input": str(Path(args.input).resolve()),
        "rows": int(len(wave6)),
        "subjects": int(wave6["id"].nunique()),
        "outer_folds": max(2, args.folds),
        "calibration_fraction": 0.2,
        "bootstrap_iterations": max(0, args.bootstrap),
        "note": (
            "Outer test subjects and inner calibration subjects are disjoint. "
            "Wave 1-5 rows from held-out outer subjects are excluded from training."
        ),
    }
    (output_dir / "audit.json").write_text(
        json.dumps(audit, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(summary.to_string(index=False))
    print(comparisons.to_string(index=False))
    print(f"saved: {output_dir.resolve()}")


if __name__ == "__main__":
    main()
