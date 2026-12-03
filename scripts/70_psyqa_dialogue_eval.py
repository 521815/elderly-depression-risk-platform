#!/usr/bin/env python3
"""Run the local dialogue agent against a stratified PsyQA evaluation sample."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(PROJECT_ROOT))

from elderly_depression.psyqa_eval import (  # noqa: E402
    PSYQA_REPORT,
    psyqa_status,
    run_psyqa_evaluation,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=int, default=40)
    parser.add_argument(
        "--modes",
        default="interview,companion",
        help="comma-separated modes: interview, companion",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--report", default=str(PSYQA_REPORT))
    args = parser.parse_args()

    status = psyqa_status()
    if not status["available"]:
        raise SystemExit(
            "PsyQA test data is unavailable. Expected "
            f"{PROJECT_ROOT / 'data/external/psyqa/PsyQA_data'}."
        )
    modes = tuple(
        mode.strip()
        for mode in args.modes.split(",")
        if mode.strip() in {"interview", "companion"}
    )
    if not modes:
        raise SystemExit("--modes must contain interview and/or companion")
    report = run_psyqa_evaluation(
        limit=max(1, min(args.limit, 200)),
        modes=modes,
        seed=args.seed,
        report_path=args.report,
    )
    print(json.dumps(report["summary"], ensure_ascii=False, indent=2))
    print(f"report: {args.report}")


if __name__ == "__main__":
    main()
