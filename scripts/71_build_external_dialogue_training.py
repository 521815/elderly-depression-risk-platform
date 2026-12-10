#!/usr/bin/env python3
"""Build external dialogue training assets from PsyQA and PsyDTCorpus."""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(PROJECT_ROOT))

from backend_api.agent_adapter import CUE_RULES  # noqa: E402
from elderly_depression.dialogue_intent import (  # noqa: E402
    MODEL_PATH,
    REPORT_PATH,
    train_mode_intent_models,
)
from elderly_depression.external_dialogue import (  # noqa: E402
    build_external_intent_rows,
    build_psydt_style_profile,
    iter_psydt_pairs,
    load_psyqa_records,
    load_psydt_dialogues,
)


def _load_existing_training(path: Path) -> list[dict]:
    if not path.exists():
        return []
    frame = pd.read_csv(path)
    required = {"text", "cue", "group"}
    if not required.issubset(frame.columns):
        return []
    if "source" not in frame.columns:
        frame["source"] = "existing"
    return frame[["text", "cue", "group", "source"]].fillna("").to_dict(
        orient="records"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--psyqa-train",
        default=str(
            PROJECT_ROOT
            / "data/external/psyqa/PsyQA_data/PsyQA_generation_split/"
            "large_span_enstra_PsyQA_train.json"
        ),
    )
    parser.add_argument(
        "--psyqa-dev",
        default=str(
            PROJECT_ROOT
            / "data/external/psyqa/PsyQA_data/PsyQA_generation_split/"
            "large_span_enstra_PsyQA_dev.json"
        ),
    )
    parser.add_argument(
        "--psydt-train",
        default=str(
            PROJECT_ROOT
            / "data/external/psydt/PsyDTCorpus_train_mulit_turn_packing.json"
        ),
    )
    parser.add_argument(
        "--existing-training",
        default=str(PROJECT_ROOT / "output/dialogue_intent_training.csv"),
    )
    parser.add_argument("--max-per-label", type=int, default=3000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--candidate-model",
        default=str(PROJECT_ROOT / "output/dialogue_intent_model_external.pkl"),
    )
    parser.add_argument(
        "--candidate-report",
        default=str(PROJECT_ROOT / "output/dialogue_intent_external_report.json"),
    )
    parser.add_argument(
        "--external-rows",
        default=str(PROJECT_ROOT / "output/dialogue_external_training.csv"),
    )
    parser.add_argument(
        "--style-profile",
        default=str(PROJECT_ROOT / "output/psydt_style_profile.json"),
    )
    parser.add_argument(
        "--promote",
        action="store_true",
        help="Replace the runtime intent model if the candidate is acceptable.",
    )
    args = parser.parse_args()

    psyqa_records = load_psyqa_records([args.psyqa_train, args.psyqa_dev])
    psydt_dialogues = load_psydt_dialogues(args.psydt_train)
    psydt_pairs = list(iter_psydt_pairs(psydt_dialogues))
    external_rows, extraction_report = build_external_intent_rows(
        psyqa_records,
        psydt_pairs,
        CUE_RULES,
        max_per_label=max(1, args.max_per_label),
        seed=args.seed,
    )
    style_profile = build_psydt_style_profile(psydt_pairs)

    external_path = Path(args.external_rows)
    external_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(external_rows).to_csv(
        external_path,
        index=False,
        encoding="utf-8-sig",
    )
    style_path = Path(args.style_profile)
    style_path.parent.mkdir(parents=True, exist_ok=True)
    style_path.write_text(
        json.dumps(
            {
                "source": "PsyDTCorpus / SoulChat2.0",
                **style_profile,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    existing_rows = _load_existing_training(Path(args.existing_training))
    combined_by_key = {
        (str(row["text"]).strip(), str(row["cue"]).strip()): row
        for row in existing_rows + external_rows
        if str(row.get("text") or "").strip()
    }
    combined_rows = list(combined_by_key.values())
    training_frame = pd.DataFrame(combined_rows)
    training_frame.to_csv(
        PROJECT_ROOT / "output/dialogue_intent_training_external.csv",
        index=False,
        encoding="utf-8-sig",
    )

    result = train_mode_intent_models(
        combined_rows,
        output_path=args.candidate_model,
        report_path=args.candidate_report,
    )
    summary = {
        "psyqa_records": len(psyqa_records),
        "psydt_dialogues": len(psydt_dialogues),
        "psydt_turn_pairs": len(psydt_pairs),
        "external_extraction": extraction_report,
        "combined_training_rows": len(combined_rows),
        "candidate": result,
        "style_profile": str(style_path),
        "promoted": bool(args.promote),
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))

    if args.promote:
        shutil.copy2(args.candidate_model, MODEL_PATH)
        report = json.loads(Path(args.candidate_report).read_text(encoding="utf-8"))
        report["model_path"] = str(MODEL_PATH)
        REPORT_PATH.write_text(
            json.dumps(report, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        print(f"promoted: {MODEL_PATH}")


if __name__ == "__main__":
    main()
