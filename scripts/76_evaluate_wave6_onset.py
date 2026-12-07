#!/usr/bin/env python3
"""Evaluate exact-onset comorbidity features within approved CHARLS Wave 6."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from elderly_depression.config import RANDOM_STATE  # noqa: E402
from elderly_depression.features.comorbidity_onset import (  # noqa: E402
    COMORBIDITY_ONSET_SUMMARY_FEATURES,
    append_comorbidity_onset_features,
    comorbidity_onset_columns,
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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        default=str(PROJECT_ROOT / "data" / "charls_wave6_standardized.csv"),
    )
    parser.add_argument(
        "--output-dir",
        default=str(PROJECT_ROOT / "output" / "charls_wave6_onset"),
    )
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--bootstrap", type=int, default=300)
    args = parser.parse_args()

    data = pd.read_csv(args.input, low_memory=False)
    data = data.dropna(subset=["depression", "id"]).copy()
    if data["id"].duplicated().any():
        raise SystemExit("Wave 6 onset evaluation requires one row per subject")
    data = append_comorbidity_onset_features(data)

    health_features = [
        column
        for column in CHARLS_HEALTH_FEATURES
        if column != "mobility_score"
    ]
    if "indoor_walking_difficulty" in data.columns:
        health_features.append("indoor_walking_difficulty")
    theory_core = (
        _available(data, CHARLS_DEMOGRAPHIC_FEATURES)
        + _available(data, CHARLS_SOCIOECONOMIC_FEATURES)
        + _available(data, health_features)
        + _available(data, CHARLS_LIFESTYLE_FEATURES)
    )
    base = (
        theory_core
        + _available(data, CHARLS_CHRONIC_FEATURES)
        + _available(data, CHARLS_COGNITIVE_FEATURES)
    )
    onset_summary = _available(
        data,
        COMORBIDITY_ONSET_SUMMARY_FEATURES,
    )
    onset_specific = _available(data, comorbidity_onset_columns(data))
    onset_full = [*onset_specific, *onset_summary]
    specs = [
        ("B3", "logistic", "theory_full", base),
        ("B3O-S", "logistic", "onset_summary", base + onset_summary),
        ("B3O-F", "logistic", "onset_full", base + onset_full),
        ("B4", "forest", "theory_full", base),
        ("B4O-S", "forest", "onset_summary", base + onset_summary),
        ("B4O-F", "forest", "onset_full", base + onset_full),
    ]

    y = data["depression"].astype(int)
    splitter = StratifiedKFold(
        n_splits=max(2, args.folds),
        shuffle=True,
        random_state=RANDOM_STATE,
    )
    oof = {
        baseline_id: np.full(len(data), np.nan, dtype=float)
        for baseline_id, _, _, _ in specs
    }
    fold_rows = []
    for fold, (train_index, test_index) in enumerate(
        splitter.split(data, y),
        start=1,
    ):
        train = data.iloc[train_index]
        test = data.iloc[test_index]
        for baseline_id, family, feature_set, features in specs:
            if family == "logistic":
                model = _pipeline(
                    LogisticRegression(
                        C=0.5,
                        class_weight="balanced",
                        max_iter=3000,
                        random_state=RANDOM_STATE,
                    )
                )
            else:
                model = _tree_pipeline(
                    RandomForestClassifier(
                        n_estimators=250,
                        min_samples_leaf=3,
                        class_weight="balanced_subsample",
                        n_jobs=-1,
                        random_state=RANDOM_STATE,
                    )
                )
            model.fit(train[features], y.iloc[train_index])
            probabilities = model.predict_proba(test[features])[:, 1]
            oof[baseline_id][test_index] = probabilities
            fold_rows.append(
                {
                    "model": baseline_id,
                    "family": family,
                    "feature_set": feature_set,
                    "fold": fold,
                    "n_features": len(features),
                    "n_train": len(train),
                    "n_test": len(test),
                    **_metrics(y.iloc[test_index].to_numpy(), probabilities),
                }
            )

    fold_report = pd.DataFrame(fold_rows)
    summaries = []
    for baseline_id, family, feature_set, features in specs:
        probabilities = oof[baseline_id]
        summaries.append(
            {
                "dataset": "CHARLS Wave 6",
                "baseline_id": baseline_id,
                "model": family,
                "feature_set": feature_set,
                "n_features": len(features),
                "n_rows": len(data),
                "n_subjects": int(data["id"].nunique()),
                "positive_rate": float(y.mean()),
                "threshold": 0.5,
                **_metrics(y.to_numpy(), probabilities),
            }
        )
    summary = pd.DataFrame(summaries)

    comparison_rows = []
    for reference_id, candidate_id in [
        ("B3", "B3O-S"),
        ("B3", "B3O-F"),
        ("B4", "B4O-S"),
        ("B4", "B4O-F"),
    ]:
        reference = oof[reference_id]
        candidate = oof[candidate_id]
        row = {
            "dataset": "CHARLS Wave 6",
            "reference": reference_id,
            "candidate": candidate_id,
            "auc_delta": float(
                summary.set_index("baseline_id").loc[candidate_id, "auc"]
                - summary.set_index("baseline_id").loc[reference_id, "auc"]
            ),
            "pr_auc_delta": float(
                summary.set_index("baseline_id").loc[candidate_id, "pr_auc"]
                - summary.set_index("baseline_id").loc[reference_id, "pr_auc"]
            ),
            "brier_delta": float(
                summary.set_index("baseline_id").loc[candidate_id, "brier"]
                - summary.set_index("baseline_id").loc[reference_id, "brier"]
            ),
        }
        row.update(
            _bootstrap_group_delta(
                data["id"],
                y.to_numpy(),
                candidate,
                reference,
                n_bootstrap=max(0, args.bootstrap),
            )
        )
        comparison_rows.append(row)
    comparisons = pd.DataFrame(comparison_rows)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    summary.to_csv(
        output_dir / "charls_wave6_onset_summary.csv",
        index=False,
        encoding="utf-8-sig",
    )
    fold_report.to_csv(
        output_dir / "charls_wave6_onset_folds.csv",
        index=False,
        encoding="utf-8-sig",
    )
    comparisons.to_csv(
        output_dir / "charls_wave6_onset_comparisons.csv",
        index=False,
        encoding="utf-8-sig",
    )
    pd.DataFrame(
        {
            "id": data["id"],
            "depression": y,
            **{
                f"{baseline_id}_probability": probabilities
                for baseline_id, probabilities in oof.items()
            },
        }
    ).to_csv(
        output_dir / "charls_wave6_onset_oof.csv",
        index=False,
        encoding="utf-8-sig",
    )
    audit = {
        "input": str(Path(args.input).resolve()),
        "rows": int(len(data)),
        "subjects": int(data["id"].nunique()),
        "waves": sorted(int(value) for value in data["wave"].unique()),
        "folds": max(2, args.folds),
        "bootstrap_iterations": max(0, args.bootstrap),
        "base_features": base,
        "onset_summary_features": onset_summary,
        "onset_specific_features": onset_specific,
        "onset_known_rate": float(
            data["comorbidity_onset_known_rate"].mean()
        ),
        "note": (
            "This is an internal Wave 6 stratified cross-sectional evaluation. "
            "Onset fields are retrospective DA016 values and are not available "
            "for all diseases. Results do not establish causal or clinical value."
        ),
    }
    (output_dir / "charls_wave6_onset_audit.json").write_text(
        json.dumps(audit, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print(summary.to_string(index=False))
    print(comparisons.to_string(index=False))
    print(f"saved: {output_dir.resolve()}")


if __name__ == "__main__":
    main()
