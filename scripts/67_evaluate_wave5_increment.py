#!/usr/bin/env python3
"""Evaluate the incremental value of Wave 5 on held-out Wave 5 subjects."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    f1_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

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
METRICS = ("auc", "pr_auc", "f1", "brier")


def _models() -> dict:
    return {
        "logistic": make_pipeline(
            SimpleImputer(strategy="median"),
            StandardScaler(),
            LogisticRegression(
                max_iter=2500,
                class_weight="balanced",
                random_state=42,
            ),
        ),
        "random_forest": make_pipeline(
            SimpleImputer(strategy="median"),
            RandomForestClassifier(
                n_estimators=180,
                min_samples_leaf=4,
                class_weight="balanced_subsample",
                n_jobs=-1,
                random_state=42,
            ),
        ),
    }


def _score(y_true: np.ndarray, probability: np.ndarray) -> dict:
    prediction = (probability >= 0.5).astype(int)
    return {
        "auc": float(roc_auc_score(y_true, probability)),
        "pr_auc": float(average_precision_score(y_true, probability)),
        "f1": float(f1_score(y_true, prediction, zero_division=0)),
        "brier": float(brier_score_loss(y_true, probability)),
    }


def _bootstrap_delta(
    y_true: np.ndarray,
    before: np.ndarray,
    after: np.ndarray,
    metric: str,
    repeats: int = 1000,
) -> list[float]:
    rng = np.random.default_rng(42)
    values = []
    for _ in range(repeats):
        indices = rng.integers(0, len(y_true), len(y_true))
        sample_y = y_true[indices]
        if len(np.unique(sample_y)) < 2:
            continue
        before_score = _score(sample_y, before[indices])[metric]
        after_score = _score(sample_y, after[indices])[metric]
        values.append(after_score - before_score)
    if not values:
        return [float("nan"), float("nan")]
    return [
        float(np.percentile(values, 2.5)),
        float(np.percentile(values, 97.5)),
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        default=str(PROJECT_ROOT / "data" / "charls_standardized.csv"),
    )
    parser.add_argument(
        "--output-dir",
        default=str(PROJECT_ROOT / "output" / "charls_wave5_increment"),
    )
    parser.add_argument("--folds", type=int, default=5)
    args = parser.parse_args()

    data = pd.read_csv(args.input)
    data["id"] = data["id"].astype(str).str.strip()
    base = data[data["wave"] < 5].copy()
    wave5 = data[data["wave"] == 5].copy()
    if wave5.empty:
        raise SystemExit("主标准表不含 Wave 5，请先运行 scripts/66_build_charls_wave5.py")

    feature_columns = [
        column
        for column in base.columns
        if column not in EXCLUDE and base[column].notna().any()
    ]
    wave5 = wave5.dropna(subset=["depression"]).copy()
    y = wave5["depression"].astype(int).to_numpy()
    groups = wave5["id"].astype(str).to_numpy()
    splitter = StratifiedGroupKFold(
        n_splits=args.folds,
        shuffle=True,
        random_state=42,
    )
    fold_rows = []
    prediction_rows = []

    for fold, (_, test_index) in enumerate(
        splitter.split(wave5, y, groups),
        start=1,
    ):
        test_ids = set(groups[test_index])
        train_base = base[~base["id"].isin(test_ids)].copy()
        train_wave5 = wave5[~wave5["id"].isin(test_ids)].copy()
        test_wave5 = wave5.iloc[test_index].copy()
        y_test = y[test_index]

        x_before_train = prepare_X(train_base, feature_columns)
        x_after_train = prepare_X(
            pd.concat([train_base, train_wave5], ignore_index=True),
            feature_columns,
        )
        x_test = prepare_X(test_wave5, feature_columns).reindex(
            columns=x_before_train.columns,
            fill_value=0,
        )
        x_after_train = x_after_train.reindex(
            columns=x_before_train.columns,
            fill_value=0,
        )

        for model_name, model in _models().items():
            model.fit(x_before_train, train_base["depression"].astype(int))
            before_probability = model.predict_proba(x_test)[:, 1]
            before_metrics = _score(y_test, before_probability)

            model.fit(
                x_after_train,
                pd.concat(
                    [train_base, train_wave5],
                    ignore_index=True,
                )["depression"].astype(int),
            )
            after_probability = model.predict_proba(x_test)[:, 1]
            after_metrics = _score(y_test, after_probability)

            fold_rows.append(
                {
                    "fold": fold,
                    "model": model_name,
                    "train_base_rows": len(train_base),
                    "train_wave5_rows": len(train_wave5),
                    "test_rows": len(test_wave5),
                    **{
                        f"before_{metric}": before_metrics[metric]
                        for metric in METRICS
                    },
                    **{
                        f"after_{metric}": after_metrics[metric]
                        for metric in METRICS
                    },
                    **{
                        f"delta_{metric}": (
                            after_metrics[metric] - before_metrics[metric]
                        )
                        for metric in METRICS
                    },
                }
            )
            for row_index, subject_id, target, before, after in zip(
                test_index,
                test_wave5["id"],
                y_test,
                before_probability,
                after_probability,
            ):
                prediction_rows.append(
                    {
                        "row_index": int(row_index),
                        "id": subject_id,
                        "fold": fold,
                        "model": model_name,
                        "y_true": int(target),
                        "before_probability": float(before),
                        "after_probability": float(after),
                    }
                )

    fold_report = pd.DataFrame(fold_rows)
    predictions = pd.DataFrame(prediction_rows)
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    fold_report.to_csv(
        out / "fold_report.csv",
        index=False,
        encoding="utf-8-sig",
    )
    predictions.to_csv(
        out / "oof_predictions.csv",
        index=False,
        encoding="utf-8-sig",
    )

    summary = {}
    for model_name in sorted(fold_report["model"].unique()):
        model_folds = fold_report[fold_report["model"] == model_name]
        model_predictions = predictions[
            predictions["model"] == model_name
        ].sort_values("row_index")
        y_oof = model_predictions["y_true"].to_numpy()
        before_oof = model_predictions["before_probability"].to_numpy()
        after_oof = model_predictions["after_probability"].to_numpy()
        summary[model_name] = {
            metric: {
                "before_mean": float(model_folds[f"before_{metric}"].mean()),
                "before_std": float(model_folds[f"before_{metric}"].std(ddof=1)),
                "after_mean": float(model_folds[f"after_{metric}"].mean()),
                "after_std": float(model_folds[f"after_{metric}"].std(ddof=1)),
                "delta_mean": float(model_folds[f"delta_{metric}"].mean()),
                "delta_bootstrap_95ci": _bootstrap_delta(
                    y_oof,
                    before_oof,
                    after_oof,
                    metric,
                ),
            }
            for metric in METRICS
        }

    payload = {
        "input": str(Path(args.input).resolve()),
        "wave5_rows": int(len(wave5)),
        "wave5_positive_rate": float(wave5["depression"].mean()),
        "base_rows_before_subject_exclusion": int(len(base)),
        "feature_count": len(feature_columns),
        "feature_columns": feature_columns,
        "folds": args.folds,
        "summary": summary,
    }
    (out / "summary.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    for model_name, metrics in summary.items():
        print(f"\n{model_name}")
        for metric in ("auc", "pr_auc", "f1"):
            item = metrics[metric]
            low, high = item["delta_bootstrap_95ci"]
            print(
                f"  {metric}: before={item['before_mean']:.4f}, "
                f"after={item['after_mean']:.4f}, "
                f"delta={item['delta_mean']:+.4f} "
                f"[{low:+.4f}, {high:+.4f}]"
            )


if __name__ == "__main__":
    main()
