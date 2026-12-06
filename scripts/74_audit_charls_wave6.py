#!/usr/bin/env python3
"""Audit the approved CHARLS Wave 6 build and onset-field coverage."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from elderly_depression.data.charls import (  # noqa: E402
    W6_CHRONIC_SOURCES,
    standardize_wave6_survey,
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--standardized",
        default=str(PROJECT_ROOT / "data" / "charls_wave6_standardized.csv"),
    )
    parser.add_argument(
        "--raw-root",
        default=str(PROJECT_ROOT / "data" / "charls" / "wave6" / "raw"),
    )
    parser.add_argument(
        "--output",
        default=str(PROJECT_ROOT / "output" / "charls_wave6_build_audit.json"),
    )
    args = parser.parse_args()

    standardized_path = Path(args.standardized)
    raw_root = Path(args.raw_root)
    frame = pd.read_csv(standardized_path, low_memory=False)
    chronic_columns = list(W6_CHRONIC_SOURCES)
    annual = []
    for year in (2021, 2022, 2023):
        year_frame = standardize_wave6_survey(
            raw_root / str(year),
            survey_year=year,
        )
        eligible = year_frame["age"].ge(60) & year_frame["cesd_score"].notna()
        annual.append(
            {
                "year": year,
                "source_rows": int(len(year_frame)),
                "eligible_rows": int(eligible.sum()),
                "positive_rows": int(
                    year_frame.loc[eligible, "depression"].sum()
                ),
            }
        )

    onset_coverage = {}
    for column in chronic_columns:
        diseased = frame[column].eq(1)
        onset_column = f"{column}_onset_year"
        onset_coverage[column] = {
            "diagnosed": int(diseased.sum()),
            "onset_year_available": int(
                frame.loc[diseased, onset_column].notna().sum()
            ),
            "coverage": (
                float(frame.loc[diseased, onset_column].notna().mean())
                if diseased.any()
                else None
            ),
        }

    report = {
        "authorization": {
            "status": "approved",
            "approval_reported_at": "2026-12-06",
            "scope": "academic research use in this project",
        },
        "standardized_file": str(standardized_path.resolve()),
        "standardized_sha256": sha256(standardized_path),
        "rows": int(len(frame)),
        "unique_ids": int(frame["id"].nunique()),
        "duplicate_ids": int(frame["id"].duplicated().sum()),
        "wave_values": [
            int(value) for value in sorted(frame["wave"].dropna().unique())
        ],
        "age": {
            "min": float(frame["age"].min()),
            "mean": float(frame["age"].mean()),
            "max": float(frame["age"].max()),
        },
        "depression_positive": int(frame["depression"].sum()),
        "depression_positive_rate": float(frame["depression"].mean()),
        "cesd_range": {
            "min": float(frame["cesd_score"].min()),
            "max": float(frame["cesd_score"].max()),
        },
        "annual_eligible_counts": annual,
        "chronic_missing_rate": {
            column: float(frame[column].isna().mean())
            for column in chronic_columns
        },
        "comorbidity_known_count_distribution": {
            str(int(key)): int(value)
            for key, value in frame[
                "comorbidity_known_count"
            ].value_counts().sort_index().items()
        },
        "onset_year_coverage_among_diagnosed": onset_coverage,
        "quality_checks": {
            "unique_subject_rows": bool(frame["id"].is_unique),
            "cesd_within_0_30": bool(
                frame["cesd_score"].between(0, 30).all()
            ),
            "age_at_least_60": bool(frame["age"].ge(60).all()),
            "chronic_missing_below_1pct": bool(
                frame[chronic_columns].isna().mean().le(0.01).all()
            ),
        },
        "notes": [
            "DA011 and DA012 are combined to recover doctor-diagnosed status.",
            "DA016 year/age fields are converted to a common onset_year and onset_age.",
            "Sentinel year/age values of -1 are treated as missing.",
            "Onset coverage varies by disease and is reported without imputation.",
        ],
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "rows": report["rows"],
                "unique_ids": report["unique_ids"],
                "positive_rate": report["depression_positive_rate"],
                "quality_checks": report["quality_checks"],
                "output": str(output.resolve()),
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
