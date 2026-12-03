#!/usr/bin/env python3
"""Evaluate CHARLS comorbidity trajectory features with grouped validation."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from elderly_depression.features.comorbidity_trajectory import (  # noqa: E402
    COMORBIDITY_CENSORING_FEATURES,
    COMORBIDITY_TRAJECTORY_FEATURES,
    append_comorbidity_trajectory_features,
)
from elderly_depression.models.incremental_validation import (  # noqa: E402
    run_charls_theory_baselines,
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
    parser.add_argument("--splits", type=int, default=5)
    parser.add_argument("--bootstrap", type=int, default=300)
    args = parser.parse_args()

    data = pd.read_csv(args.charls, low_memory=False)
    trajectory = append_comorbidity_trajectory_features(data)
    sensitivity_features = [
        *COMORBIDITY_TRAJECTORY_FEATURES,
        *COMORBIDITY_CENSORING_FEATURES,
    ]
    coverage = {
        feature: float(trajectory[feature].notna().mean())
        for feature in sensitivity_features
    }
    subject_waves = data.groupby("id")["wave"].nunique()
    audit = {
        "source": str(Path(args.charls).resolve()),
        "rows": int(len(data)),
        "subjects": int(data["id"].nunique()),
        "waves": sorted(int(value) for value in data["wave"].dropna().unique()),
        "subjects_with_multiple_waves": int((subject_waves >= 2).sum()),
        "trajectory_feature_coverage": coverage,
        "main_model_trajectory_features": COMORBIDITY_TRAJECTORY_FEATURES,
        "sensitivity_features_not_in_main_model": COMORBIDITY_CENSORING_FEATURES,
        "wave6_used": False,
        "note": (
            "仅使用当前已授权的 Wave 1-5；Wave 6 未获授权，不进入特征、训练或验证。"
        ),
    }

    result = run_charls_theory_baselines(
        data,
        n_splits=max(2, args.splits),
        n_bootstrap=max(0, args.bootstrap),
    )
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    result["summary"].to_csv(
        output_dir / "charls_comorbidity_summary.csv",
        index=False,
        encoding="utf-8-sig",
    )
    result["fold_report"].to_csv(
        output_dir / "charls_comorbidity_folds.csv",
        index=False,
        encoding="utf-8-sig",
    )
    result["comparisons"].to_csv(
        output_dir / "charls_comorbidity_comparisons.csv",
        index=False,
        encoding="utf-8-sig",
    )
    result["oof_predictions"].to_csv(
        output_dir / "charls_comorbidity_oof.csv",
        index=False,
        encoding="utf-8-sig",
    )
    (output_dir / "charls_comorbidity_audit.json").write_text(
        json.dumps(audit, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    summary = result["summary"].set_index("baseline_id")
    print(
        summary.loc[
            ["B3", "B3T", "B4", "B4T"],
            ["auc", "pr_auc", "brier", "f1"],
        ].to_string()
    )
    print(
        result["comparisons"][
            ["reference", "candidate", "auc_delta", "pr_auc_delta", "brier_delta"]
        ].to_string(index=False)
    )
    print(f"saved: {output_dir.resolve()}")


if __name__ == "__main__":
    main()
