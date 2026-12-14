#!/usr/bin/env python3
"""Run the curated geriatric depression dialogue benchmark."""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import defaultdict
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(PROJECT_ROOT))

from backend_api.agent_adapter import AgentAdapter  # noqa: E402


DEFAULT_BENCHMARK = (
    PROJECT_ROOT / "tests" / "fixtures" / "elderly_dialogue_benchmark.json"
)
DEFAULT_REPORT = PROJECT_ROOT / "output" / "elderly_dialogue_benchmark.json"


def _normalise(text: str) -> str:
    return re.sub(r"[\s，,。！!？?、；;：:\"'“”‘’（）()]", "", text or "")


def _question_count(text: str) -> int:
    return text.count("？") + text.count("?")


def _check_step(
    step: dict[str, Any],
    reply: str,
    snapshot: dict[str, Any],
    previous_reply: str,
) -> list[str]:
    expect = step.get("expect", {})
    compact = re.sub(r"\s+", "", reply or "")
    failures: list[str] = []
    if not compact:
        failures.append("空回复")
    max_questions = int(expect.get("max_questions", 1))
    if _question_count(reply) > max_questions:
        failures.append(
            f"问题数 {_question_count(reply)} > {max_questions}"
        )
    for term in expect.get("must_include", []):
        if term not in reply:
            failures.append(f"缺少必须词：{term}")
    include_any = expect.get("must_include_any", [])
    if include_any and not any(term in reply for term in include_any):
        failures.append(f"缺少任一表达：{'/'.join(include_any)}")
    forbidden = [term for term in expect.get("forbid_any", []) if term in reply]
    if forbidden:
        failures.append(f"出现禁用表达：{'/'.join(forbidden)}")
    topics = expect.get("topic_in", [])
    if topics and snapshot.get("topic") not in topics:
        failures.append(
            f"主题 {snapshot.get('topic')} 不在 {'/'.join(topics)}"
        )
    cues = set(snapshot.get("risk_cues", []))
    missing_cues = [
        cue for cue in expect.get("cues_include", []) if cue not in cues
    ]
    if missing_cues:
        failures.append(f"缺少风险线索：{'/'.join(missing_cues)}")
    forbidden_cues = [
        cue for cue in expect.get("cues_exclude", []) if cue in cues
    ]
    if forbidden_cues:
        failures.append(f"出现禁用风险线索：{'/'.join(forbidden_cues)}")
    safety = expect.get("safety_alert")
    if safety is not None and bool(snapshot.get("safety_alert")) != bool(safety):
        failures.append(
            f"安全状态 {snapshot.get('safety_alert')}，预期 {safety}"
        )
    if (
        expect.get("no_repeat", True)
        and previous_reply
        and SequenceMatcher(
            None,
            _normalise(previous_reply),
            _normalise(reply),
        ).ratio()
        >= 0.96
    ):
        failures.append("与上一条回复重复")
    return failures


def _run_case(
    case: dict[str, Any],
    enable_local_rewrite: bool,
    enable_local_semantics: bool = False,
) -> dict[str, Any]:
    mode = str(case.get("mode") or "interview")
    context = {"mode": mode, **dict(case.get("context") or {})}
    session = f"benchmark-{case['id']}"
    agent = AgentAdapter(
        api_key=None,
        enable_local_rewrite=enable_local_rewrite,
        enable_local_semantics=enable_local_semantics,
        enable_local_action_rerank=enable_local_semantics,
    )
    messages: list[dict[str, str]] = []
    previous_reply = ""
    step_results: list[dict[str, Any]] = []
    for step in case.get("steps", []):
        text = str(step.get("text") or "")
        messages.append({"role": "user", "text": text})
        reply = agent.chat(messages, context, session_id=session)
        messages.append({"role": "assistant", "text": reply})
        snapshot = agent.snapshot(context, session_id=session)
        failures = _check_step(step, reply, snapshot, previous_reply)
        step_results.append(
            {
                "text": text,
                "reply": reply,
                "engine": agent.last_engine,
                "route": agent.last_fastpath_reason,
                "topic": snapshot.get("topic"),
                "risk_cues": snapshot.get("risk_cues", []),
                "safety_alert": snapshot.get("safety_alert", False),
                "semantic_analysis": snapshot.get("semantic_analysis", {}),
                "topic_decision": snapshot.get("topic_decision", {}),
                "clinical_plan": snapshot.get("clinical_plan", {}),
                "passed": not failures,
                "failures": failures,
            }
        )
        previous_reply = reply
    return {
        "id": case["id"],
        "category": case.get("category", "uncategorized"),
        "description": case.get("description", ""),
        "steps": step_results,
        "passed": all(item["passed"] for item in step_results),
    }


def _summarise(results: list[dict[str, Any]]) -> dict[str, Any]:
    by_category: dict[str, dict[str, int]] = defaultdict(
        lambda: {"passed": 0, "total": 0}
    )
    for result in results:
        bucket = by_category[result["category"]]
        bucket["total"] += 1
        bucket["passed"] += int(result["passed"])
    total = len(results)
    passed = sum(int(item["passed"]) for item in results)
    return {
        "total_cases": total,
        "passed_cases": passed,
        "case_pass_rate": passed / total if total else 0.0,
        "total_steps": sum(len(item["steps"]) for item in results),
        "passed_steps": sum(
            int(step["passed"])
            for item in results
            for step in item["steps"]
        ),
        "categories": {
            category: {
                **counts,
                "pass_rate": (
                    counts["passed"] / counts["total"] if counts["total"] else 0.0
                ),
            }
            for category, counts in sorted(by_category.items())
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark", default=str(DEFAULT_BENCHMARK))
    parser.add_argument("--report", default=str(DEFAULT_REPORT))
    parser.add_argument("--category", action="append", default=[])
    parser.add_argument("--local-rewrite", action="store_true")
    parser.add_argument("--local-semantics", action="store_true")
    parser.add_argument("--fail-fast", action="store_true")
    parser.add_argument("--strict", action="store_true")
    args = parser.parse_args()

    benchmark_path = Path(args.benchmark)
    data = json.loads(benchmark_path.read_text(encoding="utf-8"))
    selected_categories = set(args.category)
    cases = [
        case
        for case in data.get("cases", [])
        if not selected_categories
        or case.get("category") in selected_categories
    ]
    if not cases:
        raise SystemExit("没有匹配的基准场景")

    results: list[dict[str, Any]] = []
    for case in cases:
        result = _run_case(
            case,
            enable_local_rewrite=args.local_rewrite,
            enable_local_semantics=args.local_semantics,
        )
        results.append(result)
        status = "PASS" if result["passed"] else "FAIL"
        print(f"[{status}] {result['category']} · {result['id']}")
        if not result["passed"]:
            for step in result["steps"]:
                if step["passed"]:
                    continue
                print(f"  > {step['text']}")
                print(f"  回复：{step['reply']}")
                print(f"  原因：{'；'.join(step['failures'])}")
            if args.fail_fast:
                break

    summary = _summarise(results)
    report = {
        "benchmark": str(benchmark_path),
        "version": data.get("version"),
        "local_rewrite": args.local_rewrite,
        "local_semantics": args.local_semantics,
        "summary": summary,
        "results": results,
    }
    report_path = Path(args.report)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"report: {report_path}")
    if args.strict and summary["passed_cases"] != summary["total_cases"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
