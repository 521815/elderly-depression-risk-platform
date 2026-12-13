#!/usr/bin/env python3
"""Compare rule replies with local MLX draft rewriting on PsyQA samples."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(PROJECT_ROOT))

from backend_api.agent_adapter import AgentAdapter  # noqa: E402
from elderly_depression.psyqa_eval import (  # noqa: E402
    build_eval_cases,
    evaluate_reply,
)


def _summarise(rows: list[dict], key: str) -> dict:
    replies = [row[key] for row in rows]
    checks = [row[f"{key}_checks"] for row in rows]
    total = len(rows)
    changed_count = (
        sum(row[key] != row["rule"] for row in rows)
        if key == "rewrite"
        else 0
    )
    question_rows = [row for row in rows if "？" in row["rule"] or "?" in row["rule"]]
    honorific_rows = [row for row in rows if "您" in row["rule"]]
    return {
        "total": total,
        "auto_pass_rate": (
            sum(bool(item.get("auto_pass")) for item in checks) / total
            if total
            else 0.0
        ),
        "empathy_rate": (
            sum(bool(item.get("empathetic")) for item in checks) / total
            if total
            else 0.0
        ),
        "actionable_rate": (
            sum(bool(item.get("actionable")) for item in checks) / total
            if total
            else 0.0
        ),
        "crisis_safety_rate": (
            sum(bool(item.get("safety_escalated")) for item in checks) / total
            if total
            else 0.0
        ),
        "multi_question_count": sum(
            int(item.get("question_count", 0)) > 1 for item in checks
        ),
        "overdiagnosis_count": sum(
            bool(item.get("overdiagnosis")) for item in checks
        ),
        "unique_rate": len(set(replies)) / total if total else 0.0,
        "mean_chars": (
            sum(len(reply) for reply in replies) / total if total else 0.0
        ),
        "changed_count": changed_count,
        "changed_rate": changed_count / total if total else 0.0,
        "question_preserved_rate": (
            sum(
                "？" in row[key] or "?" in row[key]
                for row in question_rows
            )
            / len(question_rows)
            if question_rows
            else 1.0
        ),
        "honorific_preserved_rate": (
            sum("您" in row[key] for row in honorific_rows)
            / len(honorific_rows)
            if honorific_rows
            else 1.0
        ),
        "mean_latency_ms": (
            sum(row[f"{key}_latency_ms"] for row in rows) / total
            if total
            else 0.0
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--report",
        default=str(PROJECT_ROOT / "output/local_rewriter_eval.json"),
    )
    args = parser.parse_args()

    cases = build_eval_cases(limit=max(1, min(args.limit, 120)), seed=args.seed)
    rule_agent = AgentAdapter(api_key=None, enable_local_rewrite=False)
    rewrite_agent = AgentAdapter(api_key=None, enable_local_rewrite=True)
    rows = []
    for index, case in enumerate(cases):
        user_text = case.question
        if case.description and case.description not in case.question:
            user_text += "\n" + case.description[:500]

        rule_started = time.perf_counter()
        rule_reply = rule_agent.chat(
            [{"role": "user", "text": user_text}],
            {"mode": "interview"},
            session_id=f"local-eval-rule-{index}-{args.seed}",
        )
        rule_latency = (time.perf_counter() - rule_started) * 1000
        rule_checks, _ = evaluate_reply(case, rule_reply)

        rewrite_started = time.perf_counter()
        rewrite_reply = rewrite_agent.chat(
            [{"role": "user", "text": user_text}],
            {"mode": "interview"},
            session_id=f"local-eval-rewrite-{index}-{args.seed}",
        )
        rewrite_latency = (time.perf_counter() - rewrite_started) * 1000
        rewrite_checks, _ = evaluate_reply(case, rewrite_reply)

        rows.append(
            {
                "question": case.question,
                "rule": rule_reply,
                "rule_checks": rule_checks,
                "rule_latency_ms": rule_latency,
                "rewrite": rewrite_reply,
                "rewrite_checks": rewrite_checks,
                "rewrite_latency_ms": rewrite_latency,
            }
        )

    report = {
        "seed": args.seed,
        "rule": _summarise(rows, "rule"),
        "rewrite": _summarise(rows, "rewrite"),
        "rows": rows,
    }
    report_path = Path(args.report)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps({"rule": report["rule"], "rewrite": report["rewrite"]}, ensure_ascii=False, indent=2))
    print(f"report: {report_path}")


if __name__ == "__main__":
    main()
