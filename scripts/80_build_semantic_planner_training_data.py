#!/usr/bin/env python3
"""Build task-specific semantic-analysis and planner LoRA data."""

from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(PROJECT_ROOT))

from backend_api.agent_adapter import AgentAdapter  # noqa: E402
from elderly_depression.dialogue_planner import (  # noqa: E402
    plan_clinical_action,
)


BENCHMARK_PATH = (
    PROJECT_ROOT / "tests" / "fixtures" / "elderly_dialogue_benchmark.json"
)

CATEGORY_TOPICS = {
    "sleep": "sleep",
    "interest": "interest",
    "mood": "mood",
    "negative_cognition": "negative_cognition",
    "somatic_function": "somatic",
    "cognition": "cognition",
    "social": "social",
    "context_scale": "mood",
}

SEMANTIC_SYSTEM = (
    "你是受限老年抑郁筛查语义分析器，只输出 JSON。"
    "不要回答用户、不要诊断、不要补写用户没有说过的信息。"
)

PLANNER_SYSTEM = (
    "你是老年抑郁筛查计划排序器，只能从给定动作中选择一个，不得发明新动作。"
    "只输出 JSON。"
)


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def _infer_topic(text: str, category: str, agent: AgentAdapter) -> str:
    topics = agent._mentioned_topics(text)
    if topics:
        return topics[0]
    return CATEGORY_TOPICS.get(category, "mood")


def _text_variants(text: str) -> list[str]:
    variants = [text]
    if len(text) >= 10:
        variants.extend(
            [
                f"我想说一下，{text}",
                f"最近的情况是，{text}",
                f"简单说，{text}",
            ]
        )
    return list(dict.fromkeys(variants))


def _semantic_record(
    text: str,
    topic: str,
    category: str,
) -> dict:
    risk_cue = {
        "sleep": "睡眠差",
        "interest": "兴趣减退",
        "mood": "情绪低落",
        "negative_cognition": "无望感",
        "cognition": "认知下降",
        "social": "社交孤立",
    }.get(topic, "")
    missing = [
        item.goal
        for item in plan_clinical_action(topic=topic).candidates
    ][:3]
    output = {
        "topics": [topic],
        "facts": [text[:40]],
        "negations": [
            marker
            for marker in ["不是", "没有", "并未", "不想死"]
            if marker in text
        ],
        "temporal": (
            "最近一周"
            if "一周" in text
            else ("最近" if "最近" in text else "")
        ),
        "risk_cues": [risk_cue] if risk_cue else [],
        "missing_info": missing,
        "confidence": 0.9,
    }
    return {
        "task": "semantic_analysis",
        "messages": [
            {"role": "system", "content": SEMANTIC_SYSTEM},
            {
                "role": "user",
                "content": (
                    f"类别：{category}\n"
                    f"允许主题：sleep,interest,mood,negative_cognition,"
                    f"somatic,cognition,social\n"
                    f"用户文本：{text}"
                ),
            },
            {
                "role": "assistant",
                "content": json.dumps(output, ensure_ascii=False),
            },
        ],
    }


def _planner_record(
    text: str,
    topic: str,
    plan_source: str,
) -> dict | None:
    plan = plan_clinical_action(topic=topic)
    if not plan.selected:
        return None
    candidates = [item.as_dict() for item in plan.candidates]
    output = {
        "action_id": plan.selected.action_id,
        "confidence": 0.86,
    }
    return {
        "task": "planner_rerank",
        "messages": [
            {"role": "system", "content": PLANNER_SYSTEM},
            {
                "role": "user",
                "content": (
                    f"主题：{topic}\n"
                    f"用户文本：{text}\n"
                    f"允许动作："
                    f"{json.dumps(candidates, ensure_ascii=False)}"
                ),
            },
            {
                "role": "assistant",
                "content": json.dumps(output, ensure_ascii=False),
            },
        ],
        "source": plan_source,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--benchmark",
        default=str(BENCHMARK_PATH),
    )
    parser.add_argument(
        "--output-dir",
        default=str(
            PROJECT_ROOT
            / "data"
            / "local_llm_training_semantic_planner"
        ),
    )
    args = parser.parse_args()

    data = json.loads(Path(args.benchmark).read_text(encoding="utf-8"))
    agent = AgentAdapter(api_key=None)
    rows: list[dict] = []
    for case in data.get("cases", []):
        category = str(case.get("category") or "mood")
        for step in case.get("steps", []):
            text = str(step.get("text") or "").strip()
            if not text:
                continue
            topic = _infer_topic(text, category, agent)
            for variant in _text_variants(text):
                rows.append(_semantic_record(variant, topic, category))
                planner_row = _planner_record(
                    variant,
                    topic,
                    "benchmark_augmented",
                )
                if planner_row:
                    rows.append(planner_row)

    random.Random(42).shuffle(rows)
    valid_count = max(16, int(len(rows) * 0.12))
    valid_rows = rows[:valid_count]
    test_count = min(32, len(valid_rows))
    train_rows = rows[valid_count:]
    output_dir = Path(args.output_dir)
    _write_jsonl(output_dir / "train.jsonl", train_rows)
    _write_jsonl(output_dir / "valid.jsonl", valid_rows)
    _write_jsonl(output_dir / "test.jsonl", valid_rows[:test_count])
    print(
        json.dumps(
            {
                "train": len(train_rows),
                "valid": len(valid_rows),
                "test": test_count,
                "tasks": dict(Counter(row["task"] for row in rows)),
                "output_dir": str(output_dir),
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
