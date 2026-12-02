"""Build a standardized CHARLS elderly risk table."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from elderly_depression.config import CESD_THRESHOLD, CHARLS_ROOT, MIN_AGE
from elderly_depression.data.charls import (
    build_standardized,
    build_wave5_standardized,
    merge_standardized_waves,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--charls-root", default=None, help="Path to CHARLS folder")
    parser.add_argument("--output", default=None, help="Output CSV path")
    parser.add_argument("--min-age", type=int, default=MIN_AGE)
    parser.add_argument(
        "--wave5-root",
        default=str(CHARLS_ROOT / "2020" / "CHARLS2020r-cleaned"),
    )
    parser.add_argument(
        "--skip-wave5",
        action="store_true",
        help="Build only the Harmonized Wave 1-4 table",
    )
    args = parser.parse_args()

    df = build_standardized(
        charls_root=args.charls_root,
        min_age=args.min_age,
        output_path=args.output,
    )
    wave5_root = Path(args.wave5_root)
    if not args.skip_wave5 and wave5_root.exists():
        wave5 = build_wave5_standardized(
            wave5_root,
            output_path=PROJECT_ROOT / "data" / "charls_wave5_standardized.csv",
            min_age=args.min_age,
        )
        output = Path(args.output) if args.output else (
            PROJECT_ROOT / "data" / "charls_standardized.csv"
        )
        df = merge_standardized_waves(output, wave5, output)
    pos = int(df["depression"].sum())
    print(f"Rows: {len(df)}")
    print(f"Columns: {len(df.columns)}")
    print(f"Depression risk (CESD-10 >= {CESD_THRESHOLD}): {pos} ({pos / len(df):.2%})")
    print(f"Output: {args.output or PROJECT_ROOT / 'data' / 'charls_standardized.csv'}")
    print(f"Sample columns: {list(df.columns[:20])}")


if __name__ == "__main__":
    main()
