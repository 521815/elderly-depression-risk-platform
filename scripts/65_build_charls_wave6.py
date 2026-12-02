#!/usr/bin/env python3
"""Build a CHARLS Wave 6 standardized table from the official 2021-2023 files."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from elderly_depression.data.charls import (  # noqa: E402
    build_wave6_standardized,
    merge_standardized_waves,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--raw-root",
        default=str(PROJECT_ROOT / "data" / "charls" / "wave6" / "raw"),
        help="Directory containing 2021/, 2022/, 2023/ official Stata packages",
    )
    parser.add_argument(
        "--output",
        default=str(PROJECT_ROOT / "data" / "charls_wave6_standardized.csv"),
    )
    parser.add_argument(
        "--merge-existing",
        action="store_true",
        help="Merge Wave 6 with the validated legacy standardized table",
    )
    parser.add_argument(
        "--existing",
        default=str(PROJECT_ROOT / "data" / "charls_standardized.csv"),
    )
    parser.add_argument(
        "--combined-output",
        default=str(PROJECT_ROOT / "data" / "charls_standardized_with_wave6.csv"),
    )
    parser.add_argument("--min-age", type=int, default=60)
    args = parser.parse_args()

    wave6 = build_wave6_standardized(
        raw_root=args.raw_root,
        output_path=args.output,
        min_age=args.min_age,
    )
    positives = int(wave6["depression"].fillna(0).sum())
    print(
        f"Wave 6: {len(wave6)} subjects, {len(wave6.columns)} columns, "
        f"depression positives={positives} ({positives / max(len(wave6), 1):.2%})"
    )
    print(f"Saved: {args.output}")

    if args.merge_existing:
        combined = merge_standardized_waves(
            existing_path=args.existing,
            incoming=wave6,
            output_path=args.combined_output,
        )
        print(
            f"Combined: {len(combined)} subject-wave rows, "
            f"waves={sorted(combined['wave'].dropna().astype(int).unique())}"
        )
        print(f"Saved: {args.combined_output}")


if __name__ == "__main__":
    main()
