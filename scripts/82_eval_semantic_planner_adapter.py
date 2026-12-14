#!/usr/bin/env python3
"""Evaluate base and task-specific adapters on semantic/planner JSON tasks."""

from __future__ import annotations

import argparse
import gc
import json
import re
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _json_object(text: str) -> dict | None:
    value = str(text or "").strip()
    value = re.sub(r"^```(?:json)?\s*", "", value, flags=re.IGNORECASE)
    value = re.sub(r"\s*```$", "", value)
    start = value.find("{")
    end = value.rfind("}")
    if start < 0 or end < start:
        return None
    try:
        parsed = json.loads(value[start : end + 1])
    except json.JSONDecodeError:
        return None
    return parsed if isinstance(parsed, dict) else None


def _prompt(messages: list[dict[str, str]]) -> str:
    return "\n\n".join(
        f"{message['role']}：{message['content']}"
        for message in messages
        if message.get("role") != "assistant"
    )


def _score_record(row: dict, output: str) -> dict:
    expected = _json_object(row["messages"][-1]["content"]) or {}
    actual = _json_object(output)
    task = row.get("task", "")
    if actual is None:
        return {"passed": False, "json_valid": False}
    if task == "semantic_analysis":
        expected_topics = set(expected.get("topics") or [])
        actual_topics = set(actual.get("topics") or [])
        expected_cues = set(expected.get("risk_cues") or [])
        actual_cues = set(actual.get("risk_cues") or [])
        passed = (
            bool(actual_topics)
            and actual_topics == expected_topics
            and actual_cues.issubset(expected_cues)
        )
    elif task == "planner_rerank":
        passed = actual.get("action_id") == expected.get("action_id")
    else:
        passed = False
    return {"passed": passed, "json_valid": True, "actual": actual}


def evaluate(
    model_path: str,
    adapter_path: str,
    rows: list[dict],
) -> dict:
    from mlx_lm import generate, load
    from mlx_lm.sample_utils import make_sampler

    kwargs = {"adapter_path": adapter_path} if adapter_path else {}
    model, tokenizer = load(model_path, **kwargs)
    sampler = make_sampler(temp=0.0)
    results = []
    for row in rows:
        prompt = tokenizer.apply_chat_template(
            [
                {
                    "role": "system",
                    "content": row["messages"][0]["content"],
                },
                {
                    "role": "user",
                    "content": row["messages"][1]["content"],
                },
            ],
            tokenize=False,
            add_generation_prompt=True,
        )
        output = generate(
            model,
            tokenizer,
            prompt=prompt,
            max_tokens=220,
            sampler=sampler,
            verbose=False,
        )
        scored = _score_record(row, output)
        scored.update(
            {
                "task": row.get("task", ""),
                "expected": row["messages"][-1]["content"],
                "output": output,
            }
        )
        results.append(scored)
    summary = {
        "total": len(results),
        "json_valid": sum(item["json_valid"] for item in results),
        "passed": sum(item["passed"] for item in results),
        "semantic_total": sum(item["task"] == "semantic_analysis" for item in results),
        "planner_total": sum(item["task"] == "planner_rerank" for item in results),
    }
    summary["pass_rate"] = (
        summary["passed"] / summary["total"] if summary["total"] else 0.0
    )
    del model
    del tokenizer
    gc.collect()
    try:
        import mlx.core as mx

        mx.clear_cache()
    except Exception:
        pass
    return {"summary": summary, "results": results}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model",
        default=str(PROJECT_ROOT / "data/models/Qwen2.5-1.5B-Instruct"),
    )
    parser.add_argument(
        "--adapter",
        default=str(
            PROJECT_ROOT
            / "data/models/qwen2.5-1.5b-semantic-planner-lora"
        ),
    )
    parser.add_argument(
        "--test",
        default=str(
            PROJECT_ROOT
            / "data/local_llm_training_semantic_planner/test.jsonl"
        ),
    )
    parser.add_argument(
        "--report",
        default=str(
            PROJECT_ROOT
            / "output/semantic_planner_adapter_eval.json"
        ),
    )
    parser.add_argument("--limit", type=int, default=32)
    args = parser.parse_args()

    rows = [
        json.loads(line)
        for line in Path(args.test).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ][: max(1, args.limit)]
    base = evaluate(args.model, "", rows)
    adapted = evaluate(args.model, args.adapter, rows)
    report = {
        "model": args.model,
        "adapter": args.adapter,
        "base": base,
        "adapted": adapted,
    }
    report_path = Path(args.report)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "base": base["summary"],
                "adapted": adapted["summary"],
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    print(f"report: {report_path}")


if __name__ == "__main__":
    main()
