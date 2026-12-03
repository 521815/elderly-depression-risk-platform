#!/usr/bin/env python3
"""Evaluate comorbidity trajectory increments in forward wave validation."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    roc_auc_score,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from elderly_depression.config import RANDOM_STATE  # noqa: E402
from elderly_depression.features.comorbidity_trajectory import (  # noqa: E402
    COMORBIDITY_TRAJECTORY_FEATURES,
    append_comorbidity_trajectory_features,
)
from elderly_depression.models.incremental_validation import (  # noqa: E402
    CHARLS_CHRONIC_FEATURES,
    CHARLS_COGNITIVE_FEATURES,
    CHARLS_DEMOGRAPHIC_FEATURES,
    CHARLS_HEALTH_FEATURES,
    CHARLS_LIFESTYLE_FEATURES,
    CHARLS_SOCIOECONOMIC_FEATURES,
    _available,
    _bootstrap_group_delta,
    _metrics,
    _pipeline,
    _tree_pipeline,
)


def _model_specs(data: pd.DataFrame) -> tuple[list[str], list[str]]:
    theory_core = (
        _available(data, CHARLS_DEMOGRAPHIC_FEATURES)
        + _available(data, CHARLS_SOCIOECONOMIC_FEATURES)
        + _available(data, CHARLS_HEALTH_FEATURES)
        + _available(data, CHARLS_LIFESTYLE_FEATURES)
    )
    theory_full = (
        theory_core
        + _available(data, CHARLS_CHRONIC_FEATURES)
        + _available(data, CHARLS_COGNITIVE_FEATURES)
    )
    return theory_full, (
        theory_full
        + _available(data, COMORBIDITY_TRAJECTORY_FEATURES)
    )


def _fit_probabilities(
    train: pd.DataFrame,
    test: pd.DataFrame,
    features: list[str],
    family: str,
) -> np.ndarray:
    if family == "logistic":
        model = _pipeline(
            LogisticRegression(
                C=0.5,
                class_weight="balanced",
                max_iter=3000,
                random_state=RANDOM_STATE,
            )
        )
    elif family == "forest":
        model = _tree_pipeline(
            RandomForestClassifier(
                n_estimators=200,
                min_samples_leaf=3,
                class_weight="balanced_subsample",
                n_jobs=-1,
                random_state=RANDOM_STATE,
            )
        )
    else:
        raise ValueError(f"Unknown model family: {family}")
    model.fit(train[features], train["depression"].astype(int))
    return np.asarray(
        model.predict_proba(test[features])[:, 1],
        dtype=float,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--charls",
        default=str(PROJECT_ROOT / "data" / "charls_standardized_with_wave5.csv"),
    )
    parser.add_argument(
        "--output-dir",
        default=str(PROJECT_ROOT / "output" / "comorbidity_trajectory"),
    )
    parser.add_argument("--bootstrap", type=int, default=200)
    args = parser.parse_args()

    data = pd.read_csv(args.charls, low_memory=False)
    data = data.dropna(subset=["depression", "id", "wave"]).copy()
    data["id"] = data["id"].astype(str)
    data["wave"] = pd.to_numeric(data["wave"], errors="coerce")
    data = data.dropna(subset=["wave"]).copy()
    data = append_comorbidity_trajectory_features(data)
    theory_full, theory_with_trajectory = _model_specs(data)

    specs = [
        ("B3", "logistic", theory_full, "theory_full"),
        (
            "B3T",
            "logistic",
            theory_with_trajectory,
            "theory_full_with_comorbidity_trajectory",
        ),
        ("B4", "forest", theory_full, "theory_full"),
        (
            "B4T",
            "forest",
            theory_with_trajectory,
            "theory_full_with_comorbidity_trajectory",
        ),
    ]
    rows = []
    comparison_rows = []
    overlap_rows = []
    waves = sorted(int(value) for value in data["wave"].unique())
    for test_wave in waves[1:]:
        train = data[data["wave"] < test_wave].copy()
        test = data[data["wave"] == test_wave].copy()
        if len(train) < 100 or len(test) < 30:
            continue
        test_train_overlap = int(
            len(set(train["id"]).intersection(set(test["id"])))
        )
        overlap_rows.append(
            {
                "test_wave": test_wave,
                "train_rows": len(train),
                "test_rows": len(test),
                "overlapping_subjects": test_train_overlap,
                "test_subjects": int(test["id"].nunique()),
            }
        )
        probabilities: dict[str, np.ndarray] = {}
        for baseline_id, family, features, feature_set in specs:
            probabilities[baseline_id] = _fit_probabilities(
                train,
                test,
                features,
                family,
            )
            row = {
                "dataset": "CHARLS",
                "test_wave": test_wave,
                "baseline_id": baseline_id,
                "model": family,
                "feature_set": feature_set,
                "n_features": len(features),
                "n_train_rows": len(train),
                "n_test_rows": len(test),
                "n_train_subjects": int(train["id"].nunique()),
                "n_test_subjects": int(test["id"].nunique()),
                "positive_rate": float(test["depression"].mean()),
            }
            row.update(
                _metrics(
                    test["depression"].astype(int).to_numpy(),
                    probabilities[baseline_id],
                )
            )
            rows.append(row)
        y_test = test["depression"].astype(int).to_numpy()
        groups = test["id"]
        for reference_id, candidate_id in [("B3", "B3T"), ("B4", "B4T")]:
            reference = probabilities[reference_id]
            candidate = probabilities[candidate_id]
            row = {
                "dataset": "CHARLS",
                "test_wave": test_wave,
                "reference": reference_id,
                "candidate": candidate_id,
                "auc_delta": float(
                    roc_auc_score(y_test, candidate)
                    - roc_auc_score(y_test, reference)
                ),
                "pr_auc_delta": float(
                    average_precision_score(y_test, candidate)
                    - average_precision_score(y_test, reference)
                ),
                "brier_delta": float(
                    brier_score_loss(y_test, candidate)
                    - brier_score_loss(y_test, reference)
                ),
            }
            row.update(
                _bootstrap_group_delta(
                    groups,
                    y_test,
                    candidate,
                    reference,
                    n_bootstrap=max(0, args.bootstrap),
                )
            )
            comparison_rows.append(row)

    if not rows:
        raise SystemExit("没有足够的前后波次数据用于共病前向验证")
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    summary = pd.DataFrame(rows)
    comparisons = pd.DataFrame(comparison_rows)
    overlap = pd.DataFrame(overlap_rows)
    summary.to_csv(
        output_dir / "charls_comorbidity_temporal_summary.csv",
        index=False,
        encoding="utf-8-sig",
    )
    comparisons.to_csv(
        output_dir / "charls_comorbidity_temporal_comparisons.csv",
        index=False,
        encoding="utf-8-sig",
    )
    audit = {
        "source": str(Path(args.charls).resolve()),
        "validation": "forward_wave",
        "waves": waves,
        "wave6_used": False,
        "subject_overlap_by_test_wave": overlap.to_dict(orient="records"),
        "metric_threshold": 0.5,
        "bootstrap_iterations": max(0, args.bootstrap),
        "note": (
            "按时间用较早波次训练、较晚波次测试。由于 CHARLS 是同一队列，"
            "测试波次中的多数受试者也在早期训练波次出现，因此该结果应称为"
            "队列内前向验证，不是独立外部队列验证。"
        ),
    }
    (output_dir / "charls_comorbidity_temporal_audit.json").write_text(
        json.dumps(audit, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print(
        summary[
            ["test_wave", "baseline_id", "n_features", "auc", "pr_auc", "brier", "f1"]
        ].to_string(index=False)
    )
    print(comparisons.to_string(index=False))
    print(f"saved: {output_dir.resolve()}")


if __name__ == "__main__":
    main()
