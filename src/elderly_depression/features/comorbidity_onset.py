"""Retrospective chronic-disease onset features from CHARLS Wave 6 DA016."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .comorbidity_trajectory import (
    CENTRAL_DISEASES,
    CHRONIC_DISEASE_LABELS,
    TERMINAL_DISEASES,
)


COMORBIDITY_ONSET_SUMMARY_FEATURES = [
    "comorbidity_onset_known_count",
    "comorbidity_onset_known_rate",
    "comorbidity_onset_missing_diagnoses",
    "comorbidity_onset_earliest_age",
    "comorbidity_onset_latest_age",
    "comorbidity_onset_age_span",
    "comorbidity_onset_distinct_years",
    "comorbidity_onset_before_40_count",
    "comorbidity_onset_before_50_count",
    "comorbidity_onset_before_60_count",
    "comorbidity_onset_central_earliest_age",
    "comorbidity_onset_terminal_earliest_age",
    "comorbidity_onset_central_terminal_sequence",
]


def comorbidity_onset_columns(df: pd.DataFrame) -> list[str]:
    columns = []
    for disease in CHRONIC_DISEASE_LABELS:
        for suffix in ("onset_age", "onset_year"):
            column = f"chronic_{disease}_{suffix}"
            if column in df.columns:
                columns.append(column)
    return columns


def append_comorbidity_onset_features(df: pd.DataFrame) -> pd.DataFrame:
    """Append summary features using active diseases and DA016 onset values."""

    result = df.copy()
    for feature in COMORBIDITY_ONSET_SUMMARY_FEATURES:
        result[feature] = np.nan

    for index, row in result.iterrows():
        active_diseases = [
            disease
            for disease in CHRONIC_DISEASE_LABELS
            if row.get(f"chronic_{disease}") == 1
        ]
        onset_ages = []
        onset_years = []
        for disease in active_diseases:
            age = pd.to_numeric(
                pd.Series([row.get(f"chronic_{disease}_onset_age")]),
                errors="coerce",
            ).iloc[0]
            year = pd.to_numeric(
                pd.Series([row.get(f"chronic_{disease}_onset_year")]),
                errors="coerce",
            ).iloc[0]
            if pd.notna(age) and 0 <= float(age) <= 110:
                onset_ages.append(float(age))
            if pd.notna(year):
                onset_years.append(float(year))

        active_count = len(active_diseases)
        known_count = len(
            {
                disease
                for disease in active_diseases
                if pd.notna(row.get(f"chronic_{disease}_onset_age"))
                or pd.notna(row.get(f"chronic_{disease}_onset_year"))
            }
        )
        result.at[index, "comorbidity_onset_known_count"] = float(
            known_count
        )
        result.at[index, "comorbidity_onset_known_rate"] = (
            float(known_count / active_count) if active_count else 1.0
        )
        result.at[index, "comorbidity_onset_missing_diagnoses"] = float(
            active_count - known_count
        )
        if onset_ages:
            result.at[index, "comorbidity_onset_earliest_age"] = min(
                onset_ages
            )
            result.at[index, "comorbidity_onset_latest_age"] = max(
                onset_ages
            )
            result.at[index, "comorbidity_onset_age_span"] = (
                max(onset_ages) - min(onset_ages)
            )
            result.at[index, "comorbidity_onset_before_40_count"] = float(
                sum(age < 40 for age in onset_ages)
            )
            result.at[index, "comorbidity_onset_before_50_count"] = float(
                sum(age < 50 for age in onset_ages)
            )
            result.at[index, "comorbidity_onset_before_60_count"] = float(
                sum(age < 60 for age in onset_ages)
            )
        result.at[index, "comorbidity_onset_distinct_years"] = float(
            len(set(onset_years))
        )

        central_ages = [
            float(row[f"chronic_{disease}_onset_age"])
            for disease in CENTRAL_DISEASES
            if row.get(f"chronic_{disease}") == 1
            if pd.notna(row.get(f"chronic_{disease}_onset_age"))
        ]
        terminal_ages = [
            float(row[f"chronic_{disease}_onset_age"])
            for disease in TERMINAL_DISEASES
            if row.get(f"chronic_{disease}") == 1
            if pd.notna(row.get(f"chronic_{disease}_onset_age"))
        ]
        if central_ages:
            result.at[
                index,
                "comorbidity_onset_central_earliest_age",
            ] = min(central_ages)
        if terminal_ages:
            result.at[
                index,
                "comorbidity_onset_terminal_earliest_age",
            ] = min(terminal_ages)
        if central_ages and terminal_ages:
            result.at[
                index,
                "comorbidity_onset_central_terminal_sequence",
            ] = float(min(central_ages) < min(terminal_ages))
    return result
