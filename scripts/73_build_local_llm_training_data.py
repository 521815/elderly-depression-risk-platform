#!/usr/bin/env python3
"""Build chat-format LoRA data for the local elderly screening counsellor."""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
from collections import defaultdict
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(PROJECT_ROOT))

from backend_api.agent_adapter import AgentAdapter  # noqa: E402
from elderly_depression.external_dialogue import (  # noqa: E402
    iter_psydt_pairs,
    load_psyqa_records,
    load_psydt_dialogues,
)


SYSTEM_PROMPT = (
    "你是一位温和、专业的老年抑郁风险筛查访谈员。"
    "结合已填写的年龄、共病、自评健康、睡眠和量表重点继续对话，不重复询问已知信息。"
    "先准确承接用户刚说出的具体事实或感受，再只推进一个关键问题。"
    "回复控制在二到三句、最多一个问号，不连续盘问，不使用客服套话。"
    "仅做科研风险筛查和转介建议，不诊断抑郁症或痴呆，不自行建议停药、换药或调整剂量。"
    "出现自伤、自杀或无法保证安全时，优先确认当下安全并建议联系家人、医生、120、110或12356。"
)


CURATED_PROMPTS = [
    "最近想早睡但总是比较晚才睡着",
    "一般十点左右",
    "大概凌晨一点",
    "晚上总是醒，白天没精神",
    "最近对以前喜欢的事提不起兴趣",
    "这段时间心情一直很低落",
    "和舍友吵架后大家互相避开，回宿舍很尴尬",
    "妻子经常因为作业吵孩子，我劝也不听",
    "我总控制不住地反复检查，已经影响学习",
    "一个人住，最近总觉得孤单",
    "我有高血压和糖尿病，最近身体不舒服也影响心情",
    "最近记性和注意力明显下降",
    "有时候觉得活着没什么盼头",
    "我觉得自己成了家里的负担",
    "最近经常想哭，也不想出门",
    "胃口不好，体重也下降了",
    "晚上睡不好，白天还要照顾老伴",
    "子女很少联系我，心里空落落的",
    "我想调整作息，但不知道从哪里开始",
    "最近工作压力很大，反应也变慢了",
    "别人总在看我，我会很紧张",
    "我不知道自己是谁，也不知道要往哪里去",
    "我应该怎么跟家人说最近的低落",
]


def _clean_text(value: object) -> str:
    text = re.sub(r"\s+", " ", str(value or "")).strip()
    text = text.replace("你", "您")
    text = re.sub(r"```.*?```", "", text, flags=re.DOTALL)
    return text.strip()


def _safe_assistant_text(value: object, max_chars: int = 260) -> str:
    text = _clean_text(value)
    text = re.sub(r"【[^】]*】", "", text)
    text = re.sub(r"#+\s*", "", text)
    if len(text) > max_chars:
        cut = max(
            text.rfind("。", 0, max_chars),
            text.rfind("？", 0, max_chars),
        )
        text = text[: cut + 1] if cut >= 40 else text[:max_chars].rstrip() + "。"
    if text.count("？") + text.count("?") > 1:
        parts = re.split(r"(?<=[？?])", text)
        text = "".join(parts[:2]).strip()
    if "你得了抑郁症" in text or "已经确诊" in text:
        return ""
    return text


def _chat_record(user_text: str, assistant_text: str, tag: str = "") -> dict | None:
    user_text = _clean_text(user_text)
    assistant_text = _safe_assistant_text(assistant_text)
    if len(user_text) < 2 or len(assistant_text) < 8:
        return None
    return {
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_text[:500]},
            {"role": "assistant", "content": assistant_text},
        ],
        "tag": tag,
    }


def _curated_rows() -> list[dict]:
    rows = []
    for index, prompt in enumerate(CURATED_PROMPTS):
        agent = AgentAdapter(api_key=None)
        reply = agent.chat(
            [{"role": "user", "text": prompt}],
            {"mode": "interview"},
            session_id=f"local-lora-curated-{index}",
        )
        record = _chat_record(prompt, reply, "curated")
        if record:
            rows.append(record)
    return rows


def _psyqa_rows(records: list[dict], limit: int) -> list[dict]:
    rows = []
    for record in records:
        user_text = record.get("question", "")
        if record.get("description"):
            user_text += "。" + record["description"]
        reply = record.get("analysis") or record.get("answer")
        item = _chat_record(user_text, reply, "psyqa")
        if item:
            rows.append(item)
    random.Random(42).shuffle(rows)
    return rows[:limit]


def _psydt_rows(pairs, max_per_tag: int) -> list[dict]:
    grouped: dict[str, list[dict]] = defaultdict(list)
    for pair in pairs:
        item = _chat_record(pair.user_text, pair.assistant_text, pair.tag)
        if item:
            grouped[pair.tag].append(item)
    rng = random.Random(42)
    rows = []
    for tag, items in sorted(grouped.items()):
        rng.shuffle(items)
        rows.extend(items[:max_per_tag])
    rng.shuffle(rows)
    return rows


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        default=str(PROJECT_ROOT / "data/local_llm_training"),
    )
    parser.add_argument("--psyqa-limit", type=int, default=5000)
    parser.add_argument("--psydt-per-tag", type=int, default=500)
    parser.add_argument("--valid-ratio", type=float, default=0.08)
    args = parser.parse_args()

    psyqa_records = load_psyqa_records(
        [
            PROJECT_ROOT
            / "data/external/psyqa/PsyQA_data/PsyQA_generation_split/"
            "large_span_enstra_PsyQA_train.json",
            PROJECT_ROOT
            / "data/external/psyqa/PsyQA_data/PsyQA_generation_split/"
            "large_span_enstra_PsyQA_dev.json",
        ]
    )
    psydt_dialogues = load_psydt_dialogues(
        PROJECT_ROOT
        / "data/external/psydt/PsyDTCorpus_train_mulit_turn_packing.json"
    )
    psydt_pairs = list(iter_psydt_pairs(psydt_dialogues))

    rows = _curated_rows()
    rows.extend(_psyqa_rows(psyqa_records, args.psyqa_limit))
    rows.extend(_psydt_rows(psydt_pairs, args.psydt_per_tag))
    random.Random(42).shuffle(rows)
    valid_count = max(32, int(len(rows) * args.valid_ratio))
    valid_rows = rows[:valid_count]
    train_rows = rows[valid_count:]

    output_dir = Path(args.output_dir)
    _write_jsonl(output_dir / "train.jsonl", train_rows)
    _write_jsonl(output_dir / "valid.jsonl", valid_rows)
    _write_jsonl(output_dir / "test.jsonl", valid_rows[: min(128, len(valid_rows))])
    print(
        json.dumps(
            {
                "train": len(train_rows),
                "valid": len(valid_rows),
                "test": min(128, len(valid_rows)),
                "output_dir": str(output_dir),
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
