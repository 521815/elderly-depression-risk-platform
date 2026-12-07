#!/usr/bin/env python3
"""Evaluate adding approved Wave 6 training rows on fixed Wave 6 subjects."""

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
    "source_year",
    "cesd_score",
    "depression",
    "iadl_score",
    "sleep_hours",
    "chronic_brain_atrophye",
    "comorbidity_known_count",
}
METRICS = ("auc", "pr_auc", "f1", "brier")


def _models() -> dict:
    return {
        "logistic": make_pipeline(
            SimpleImputer(strategy="median", keep_empty_features=True),
            StandardScaler(),
            LogisticRegression(
                max_iter=2500,
                class_weight="balanced",
                random_state=42,
            ),
        ),
        "random_forest": make_pipeline(
            SimpleImputer(strategy="median", keep_empty_features=True),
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
    repeats: int,
) -> list[float]:
    rng = np.random.default_rng(42)
    values = []
    for _ in range(repeats):
        indices = rng.integers(0, len(y_true), len(y_true))
        sample_y = y_true[indices]
        if len(np.unique(sample_y)) < 2:
            continue
        values.append(
            _score(sample_y, after[indices])[metric]
            - _score(sample_y, before[indices])[metric]
        )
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
        default=str(PROJECT_ROOT / "data" / "charls_standardized_with_wave6.csv"),
    )
    parser.add_argument(
        "--output-dir",
        default=str(PROJECT_ROOT / "output" / "charls_wave6_increment"),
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
    feature_columns = [
        column
        for column in base.columns
        if column not in EXCLUDE and base[column].notna().any()
    ]
    if (
        "indoor_walking_difficulty" in wave6.columns
        and "indoor_walking_difficulty" not in feature_columns
    ):
        feature_columns.append("indoor_walking_difficulty")
    y = wave6["depression"].astype(int).to_numpy()
    groups = wave6["id"].astype(str).to_numpy()
    splitter = StratifiedGroupKFold(
        n_splits=max(2, args.folds),
        shuffle=True,
        random_state=42,
    )
    folds = []
    predictions = []
    for fold, (_, test_index) in enumerate(
        splitter.split(wave6, y, groups),
        start=1,
    ):
        test_ids = set(groups[test_index])
        train_base = base[~base["id"].isin(test_ids)].copy()
        train_wave6 = wave6[~wave6["id"].isin(test_ids)].copy()
        test_wave6 = wave6.iloc[test_index].copy()
        x_before_train = prepare_X(train_base, feature_columns)
        combined_train = pd.concat(
            [train_base, train_wave6],
            ignore_index=True,
        )
        x_after_train = prepare_X(
            combined_train,
            feature_columns,
        ).reindex(columns=x_before_train.columns, fill_value=0)
        x_test = prepare_X(test_wave6, feature_columns).reindex(
            columns=x_before_train.columns,
            fill_value=0,
        )
        for model_name, model in _models().items():
            model.fit(x_before_train, train_base["depression"].astype(int))
            before_probability = model.predict_proba(x_test)[:, 1]
            before_metrics = _score(y[test_index], before_probability)
            model.fit(
                x_after_train,
                combined_train["depression"].astype(int),
            )
            after_probability = model.predict_proba(x_test)[:, 1]
            after_metrics = _score(y[test_index], after_probability)
            folds.append(
                {
                    "fold": fold,
                    "model": model_name,
                    "train_base_rows": len(train_base),
                    "train_wave6_rows": len(train_wave6),
                    "test_rows": len(test_wave6),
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
                test_wave6["id"],
                y[test_index],
                before_probability,
                after_probability,
            ):
                predictions.append(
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

    fold_report = pd.DataFrame(folds)
    prediction_report = pd.DataFrame(predictions)
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    fold_report.to_csv(
        out / "fold_report.csv",
        index=False,
        encoding="utf-8-sig",
    )
    prediction_report.to_csv(
        out / "oof_predictions.csv",
        index=False,
        encoding="utf-8-sig",
    )
    summary = {}
    for model_name in sorted(fold_report["model"].unique()):
        model_folds = fold_report[fold_report["model"] == model_name]
        model_predictions = prediction_report[
            prediction_report["model"] == model_name
        ].sort_values("row_index")
        y_oof = model_predictions["y_true"].to_numpy()
        before_oof = model_predictions["before_probability"].to_numpy()
        after_oof = model_predictions["after_probability"].to_numpy()
        summary[model_name] = {
            metric: {
                "before_mean": float(model_folds[f"before_{metric}"].mean()),
                "after_mean": float(model_folds[f"after_{metric}"].mean()),
                "delta_mean": float(model_folds[f"delta_{metric}"].mean()),
                "delta_bootstrap_95ci": _bootstrap_delta(
                    y_oof,
                    before_oof,
                    after_oof,
                    metric,
                    args.bootstrap,
                ),
            }
            for metric in METRICS
        }
    payload = {
        "input": str(Path(args.input).resolve()),
        "wave6_rows": int(len(wave6)),
        "wave6_positive_rate": float(wave6["depression"].mean()),
        "base_rows": int(len(base)),
        "feature_count": len(feature_columns),
        "folds": max(2, args.folds),
        "note": (
            "Wave 6 is held out by subject. Models are compared with and "
            "without non-held-out Wave 6 training rows."
        ),
        "summary": summary,
    }
    (out / "summary.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    for model_name, metrics in summary.items():
        print(f"\n{model_name}")
        for metric in ("auc", "pr_auc", "f1", "brier"):
            item = metrics[metric]
            low, high = item["delta_bootstrap_95ci"]
            print(
                f"  {metric}: before={item['before_mean']:.4f}, "
                f"after={item['after_mean']:.4f}, "
                f"delta={item['delta_mean']:+.4f} "
                f"[{low:+.4f}, {high:+.4f}]"
            )
    print(f"saved: {out.resolve()}")


if __name__ == "__main__":
    main()
