#!/usr/bin/env python3
"""Compare imbalance strategies on the merged CHARLS Wave 1-5 table."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    f1_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedGroupKFold, train_test_split
from xgboost import XGBClassifier

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from elderly_depression.evaluation import imbalanced_metrics_frame  # noqa: E402
from elderly_depression.imbalance import (  # noqa: E402
    best_threshold,
    resample_train,
    scale_pos_weight,
)
from elderly_depression.models.tabular import prepare_X  # noqa: E402


EXCLUDE = {
    "id",
    "wave",
    "cesd_score",
    "depression",
    "iadl_score",
    "sleep_hours",
    "chronic_brain_atrophye",
}
METHODS = [
    "none",
    "smote",
    "smote_enn",
    "smote_tomek",
    "adasyn",
    "oversample",
    "undersample",
]
SUMMARY_METRICS = [
    "auc",
    "pr_auc",
    "f1",
    "sensitivity",
    "specificity",
    "balanced_accuracy",
    "brier",
]


def _scores(
    y_true: np.ndarray,
    probability: np.ndarray,
    threshold: float | np.ndarray,
) -> dict:
    prediction = (probability >= threshold).astype(int)
    return {
        "auc": roc_auc_score(y_true, probability),
        "pr_auc": average_precision_score(y_true, probability),
        "f1": f1_score(y_true, prediction, zero_division=0),
        "balanced_accuracy": balanced_accuracy_score(y_true, prediction),
        "brier": brier_score_loss(y_true, probability),
    }


def _paired_bootstrap(
    baseline: pd.DataFrame,
    candidate: pd.DataFrame,
    metric: str,
    repeats: int = 1000,
) -> dict:
    joined = baseline.merge(
        candidate,
        on=["id", "y_true"],
        suffixes=("_base", "_candidate"),
    ).sort_values(["id", "fold_base"])
    y_true = joined["y_true"].to_numpy()
    baseline_probability = joined["probability_base"].to_numpy()
    candidate_probability = joined["probability_candidate"].to_numpy()
    baseline_threshold = joined["threshold_base"].to_numpy()
    candidate_threshold = joined["threshold_candidate"].to_numpy()
    rng = np.random.default_rng(42)
    deltas = []
    for _ in range(repeats):
        indices = rng.integers(0, len(joined), len(joined))
        sample_y = y_true[indices]
        if len(np.unique(sample_y)) < 2:
            continue
        baseline_score = _scores(
            sample_y,
            baseline_probability[indices],
            baseline_threshold[indices],
        )[metric]
        candidate_score = _scores(
            sample_y,
            candidate_probability[indices],
            candidate_threshold[indices],
        )[metric]
        deltas.append(candidate_score - baseline_score)
    return {
        "mean_delta": float(np.mean(deltas)) if deltas else float("nan"),
        "ci95": [
            float(np.percentile(deltas, 2.5)),
            float(np.percentile(deltas, 97.5)),
        ] if deltas else [float("nan"), float("nan")],
    }


def _model(scale_weight: float) -> XGBClassifier:
    return XGBClassifier(
        n_estimators=220,
        learning_rate=0.05,
        max_depth=5,
        scale_pos_weight=scale_weight,
        eval_metric="logloss",
        tree_method="hist",
        n_jobs=-1,
        random_state=42,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        default=str(PROJECT_ROOT / "data" / "charls_standardized.csv"),
    )
    parser.add_argument(
        "--output-dir",
        default=str(PROJECT_ROOT / "output" / "charls_wave5_imbalance"),
    )
    parser.add_argument("--folds", type=int, default=5)
    args = parser.parse_args()

    data = pd.read_csv(args.input)
    data["id"] = data["id"].astype(str).str.strip()
    base = data[data["wave"] < 5].copy()
    wave5 = data[data["wave"] == 5].dropna(subset=["depression"]).copy()
    if wave5.empty:
        raise SystemExit("主表不含 Wave 5，请先构建 Wave 1-5 合并表")

    feature_columns = [
        column
        for column in base.columns
        if column not in EXCLUDE
        and base[column].notna().any()
        and column in wave5.columns
    ]
    y = wave5["depression"].astype(int).to_numpy()
    groups = wave5["id"].to_numpy()
    splitter = StratifiedGroupKFold(
        n_splits=args.folds,
        shuffle=True,
        random_state=42,
    )

    fold_rows = []
    prediction_rows = []
    for fold, (train_validation_index, test_index) in enumerate(
        splitter.split(wave5, y, groups),
        start=1,
    ):
        train_validation = wave5.iloc[train_validation_index].copy()
        test = wave5.iloc[test_index].copy()
        train_index, validation_index = train_test_split(
            train_validation.index,
            test_size=0.2,
            random_state=42 + fold,
            stratify=train_validation["depression"].astype(int),
        )
        train_wave5 = wave5.loc[train_index].copy()
        validation = wave5.loc[validation_index].copy()
        excluded_ids = set(test["id"]) | set(validation["id"])
        train_base = base[~base["id"].isin(excluded_ids)].copy()
        training = pd.concat([train_base, train_wave5], ignore_index=True)

        x_train = prepare_X(training, feature_columns)
        y_train = training["depression"].astype(int)
        x_validation = prepare_X(validation, feature_columns).reindex(
            columns=x_train.columns,
            fill_value=0,
        )
        x_test = prepare_X(test, feature_columns).reindex(
            columns=x_train.columns,
            fill_value=0,
        )
        y_validation = validation["depression"].astype(int)
        y_test = test["depression"].astype(int)

        for method in METHODS:
            x_resampled, y_resampled = resample_train(
                x_train,
                y_train,
                method=method,
                random_state=42,
            )
            model = _model(scale_pos_weight(y_resampled))
            model.fit(x_resampled, y_resampled)
            validation_probability = model.predict_proba(x_validation)[:, 1]
            test_probability = model.predict_proba(x_test)[:, 1]
            threshold = best_threshold(
                y_validation,
                validation_probability,
                metric="f1",
            )
            report = imbalanced_metrics_frame(
                y_test,
                (test_probability >= threshold).astype(int),
                test_probability,
            ).iloc[0]
            fold_rows.append(
                {
                    "fold": fold,
                    "method": method,
                    "threshold": float(threshold),
                    "train_rows": int(len(training)),
                    "resampled_rows": int(len(x_resampled)),
                    "train_positive_rate": float(y_train.mean()),
                    "resampled_positive_rate": float(y_resampled.mean()),
                    **{
                        metric: float(report[metric])
                        for metric in SUMMARY_METRICS
                    },
                }
            )
            for subject_id, target, probability in zip(
                test["id"],
                y_test,
                test_probability,
            ):
                prediction_rows.append(
                    {
                        "fold": fold,
                        "method": method,
                        "id": subject_id,
                        "y_true": int(target),
                        "probability": float(probability),
                        "threshold": float(threshold),
                    }
                )
            print(
                f"fold={fold} method={method:11s} "
                f"AUC={report['auc']:.4f} "
                f"PR-AUC={report['pr_auc']:.4f} "
                f"F1={report['f1']:.4f}"
            )

    folds = pd.DataFrame(fold_rows)
    predictions = pd.DataFrame(prediction_rows)
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    folds.to_csv(out / "fold_report.csv", index=False, encoding="utf-8-sig")
    predictions.to_csv(
        out / "oof_predictions.csv",
        index=False,
        encoding="utf-8-sig",
    )

    summary = {}
    for method in METHODS:
        rows = folds[folds["method"] == method]
        summary[method] = {
            metric: {
                "mean": float(rows[metric].mean()),
                "std": float(rows[metric].std(ddof=1)),
            }
            for metric in SUMMARY_METRICS
        }
        summary[method]["threshold"] = {
            "mean": float(rows["threshold"].mean()),
            "std": float(rows["threshold"].std(ddof=1)),
        }
        summary[method]["mean_resampled_rows"] = float(
            rows["resampled_rows"].mean()
        )
        summary[method]["mean_resampled_positive_rate"] = float(
            rows["resampled_positive_rate"].mean()
        )

    best_method = max(
        METHODS,
        key=lambda method: (
            summary[method]["pr_auc"]["mean"],
            summary[method]["auc"]["mean"],
        ),
    )
    baseline_predictions = predictions[predictions["method"] == "none"]
    for method in METHODS:
        candidate_predictions = predictions[predictions["method"] == method]
        summary[method]["paired_vs_none"] = {
            metric: _paired_bootstrap(
                baseline_predictions,
                candidate_predictions,
                metric,
            )
            for metric in ["auc", "pr_auc", "f1", "balanced_accuracy", "brier"]
        }
    payload = {
        "input": str(Path(args.input).resolve()),
        "folds": args.folds,
        "feature_count": len(feature_columns),
        "wave5_rows": int(len(wave5)),
        "wave5_positive_rate": float(wave5["depression"].mean()),
        "selection_rule": "highest mean PR-AUC, then AUC",
        "best_method": best_method,
        "methods": summary,
    }
    (out / "summary.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    table = pd.DataFrame(
        [
            {
                "resample_method": method,
                **{
                    metric: summary[method][metric]["mean"]
                    for metric in SUMMARY_METRICS
                },
                **{
                    f"{metric}_delta_vs_none": summary[method][
                        "paired_vs_none"
                    ][metric]["mean_delta"]
                    for metric in [
                        "auc",
                        "pr_auc",
                        "f1",
                        "balanced_accuracy",
                        "brier",
                    ]
                },
            }
            for method in METHODS
        ]
    ).sort_values("pr_auc", ascending=False)
    table.to_csv(
        out / "summary.csv",
        index=False,
        encoding="utf-8-sig",
    )
    print("\nSummary:")
    print(table.round(4).to_string(index=False))
    print(f"\nSelected method: {best_method}")
    print(f"Saved: {out}")


if __name__ == "__main__":
    main()
