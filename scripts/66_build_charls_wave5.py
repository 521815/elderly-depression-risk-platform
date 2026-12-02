#!/usr/bin/env python3
"""Build a CHARLS Wave 5 standardized table from the official 2020 files."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from elderly_depression.config import CHARLS_ROOT  # noqa: E402
from elderly_depression.data.charls import (  # noqa: E402
    build_wave5_standardized,
    merge_standardized_waves,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--raw-root",
        default=str(CHARLS_ROOT / "2020" / "CHARLS2020r-cleaned"),
    )
    parser.add_argument(
        "--output",
        default=str(PROJECT_ROOT / "data" / "charls_wave5_standardized.csv"),
    )
    parser.add_argument(
        "--merge-existing",
        action="store_true",
        help="Merge Wave 5 with the validated legacy standardized table",
    )
    parser.add_argument(
        "--existing",
        default=str(PROJECT_ROOT / "data" / "charls_standardized.csv"),
    )
    parser.add_argument(
        "--combined-output",
        default=str(PROJECT_ROOT / "data" / "charls_standardized_with_wave5.csv"),
    )
    parser.add_argument("--min-age", type=int, default=60)
    args = parser.parse_args()

    wave5 = build_wave5_standardized(
        raw_root=args.raw_root,
        output_path=args.output,
        min_age=args.min_age,
    )
    positives = int(wave5["depression"].fillna(0).sum())
    print(
        f"Wave 5: {len(wave5)} subjects, {len(wave5.columns)} columns, "
        f"depression positives={positives} ({positives / max(len(wave5), 1):.2%})"
    )
    print(f"Saved: {args.output}")

    if args.merge_existing:
        combined = merge_standardized_waves(
            existing_path=args.existing,
            incoming=wave5,
            output_path=args.combined_output,
        )
        print(
            f"Combined: {len(combined)} subject-wave rows, "
            f"waves={sorted(combined['wave'].dropna().astype(int).unique())}"
        )
        print(f"Saved: {args.combined_output}")


if __name__ == "__main__":
    main()
