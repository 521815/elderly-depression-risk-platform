#!/usr/bin/env python3
"""Quantify subject-level feature drift between Wave 1-5 and Wave 6."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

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
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        default=str(PROJECT_ROOT / "data" / "charls_standardized_with_wave6.csv"),
    )
    parser.add_argument(
        "--output-dir",
        default=str(PROJECT_ROOT / "output" / "charls_wave6_drift"),
    )
    args = parser.parse_args()

    data = pd.read_csv(args.input, low_memory=False)
    data = data.dropna(subset=["id", "wave", "depression"]).copy()
    data["id"] = data["id"].astype(str)
    data["wave"] = pd.to_numeric(data["wave"], errors="coerce")
    data = data.dropna(subset=["wave"]).copy()
    data = append_comorbidity_trajectory_features(data)
    features = (
        _available(data, CHARLS_DEMOGRAPHIC_FEATURES)
        + _available(data, CHARLS_SOCIOECONOMIC_FEATURES)
        + _available(data, CHARLS_HEALTH_FEATURES)
        + _available(data, CHARLS_LIFESTYLE_FEATURES)
        + _available(data, CHARLS_CHRONIC_FEATURES)
        + _available(data, CHARLS_COGNITIVE_FEATURES)
        + _available(data, COMORBIDITY_TRAJECTORY_FEATURES)
    )
    features = [
        feature
        for feature in dict.fromkeys(features)
        if feature != "mobility_score"
    ]

    base = data[data["wave"] < 6].copy()
    wave6 = data[data["wave"] == 6].copy()
    base_subject = base.groupby("id", as_index=False)[features].mean()

    rows = []
    for feature in features:
        left = pd.to_numeric(base_subject[feature], errors="coerce").dropna()
        right = pd.to_numeric(wave6[feature], errors="coerce").dropna()
        if left.empty or right.empty:
            continue
        variance = (float(left.var()) + float(right.var())) / 2
        smd = (
            (float(left.mean()) - float(right.mean())) / np.sqrt(variance)
            if variance > 0
            else 0.0
        )
        ks = ks_2samp(left, right)
        rows.append(
            {
                "feature": feature,
                "base_n": int(len(left)),
                "wave6_n": int(len(right)),
                "base_missing_rate": float(
                    base_subject[feature].isna().mean()
                ),
                "wave6_missing_rate": float(wave6[feature].isna().mean()),
                "base_mean": float(left.mean()),
                "wave6_mean": float(right.mean()),
                "standardized_mean_difference": float(smd),
                "absolute_smd": abs(float(smd)),
                "ks_statistic": float(ks.statistic),
                "ks_p_value": float(ks.pvalue),
            }
        )
    report = pd.DataFrame(rows).sort_values(
        ["ks_statistic", "absolute_smd"],
        ascending=False,
    )
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    report.to_csv(
        output_dir / "feature_drift.csv",
        index=False,
        encoding="utf-8-sig",
    )
    summary = {
        "input": str(Path(args.input).resolve()),
        "base_subjects": int(base_subject["id"].nunique()),
        "wave6_subjects": int(wave6["id"].nunique()),
        "feature_count": int(len(report)),
        "large_shift_ks_above_0_2": int(
            report["ks_statistic"].gt(0.2).sum()
        ),
        "large_shift_smd_above_0_2": int(
            report["absolute_smd"].gt(0.2).sum()
        ),
        "top_20": report.head(20).to_dict(orient="records"),
        "note": (
            "Base subjects are aggregated across Waves 1-5 before comparison. "
            "Drift is descriptive and does not establish the cause of performance loss."
        ),
    }
    (output_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(report.head(30).to_string(index=False))
    print(f"saved: {output_dir.resolve()}")


if __name__ == "__main__":
    main()
