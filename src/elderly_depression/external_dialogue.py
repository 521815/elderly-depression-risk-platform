"""External dialogue-data adapters for PsyQA and PsyDTCorpus."""

from __future__ import annotations

import json
import random
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

from .negation import has_any_unnegated_keyword


PROJECT_ROOT = Path(__file__).resolve().parents[2]
PSYDT_STYLE_PROFILE = PROJECT_ROOT / "output" / "psydt_style_profile.json"

PSYQA_RECORD_PATTERN = re.compile(
    r"\[QUESTION\](.*?)\[DESCRIPTION\](.*?)\[LABEL\](.*?)\[ANSWER\](.*?)"
    r"(?:\[ANA\](.*))?$",
    flags=re.DOTALL,
)

CUE_TO_INTERVIEW_INTENT = {
    "睡眠差": "sleep",
    "兴趣减退": "interest",
    "情绪低落": "mood",
    "躯体不适": "somatic",
    "认知下降": "cognition",
    "社交孤立": "social",
    "无望感": "negative_cognition",
    "自责/负担": "negative_cognition",
    "自杀意念": "safety",
}

REFLECTION_TERMS = [
    "听起来",
    "我能理解",
    "明白",
    "看到",
    "感受到",
    "对你来说",
    "对您来说",
    "不容易",
    "压力",
    "担心",
]

ACTION_TERMS = [
    "可以尝试",
    "可以先",
    "建议",
    "试试",
    "记录",
    "沟通",
    "联系",
    "寻求帮助",
]


@dataclass(frozen=True)
class DialoguePair:
    user_text: str
    assistant_text: str
    tag: str
    dialogue_id: str
    turn_index: int
    system_prompt: str = ""


def _clean_text(value: object) -> str:
    return re.sub(r"\s+", " ", str(value or "")).strip()


def parse_psyqa_record(raw: object) -> dict | None:
    """Parse one PsyQA generation-split record."""

    match = PSYQA_RECORD_PATTERN.search(str(raw or ""))
    if not match:
        return None
    question, description, labels, answer, analysis = match.groups()
    question = _clean_text(question)
    description = _clean_text(description)
    answer = _clean_text(answer)
    if not question or not answer:
        return None
    return {
        "question": question,
        "description": description,
        "labels": _clean_text(labels),
        "answer": answer,
        "analysis": _clean_text(analysis),
    }


def load_psyqa_records(paths: Iterable[Path | str]) -> list[dict]:
    records: list[dict] = []
    for path_value in paths:
        path = Path(path_value)
        if not path.exists():
            continue
        payload = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(payload, list):
            continue
        for raw in payload:
            parsed = parse_psyqa_record(raw)
            if parsed:
                records.append(parsed)
    return records


def load_psydt_dialogues(path: Path | str) -> list[dict]:
    path = Path(path)
    if not path.exists():
        return []
    payload = json.loads(path.read_text(encoding="utf-8"))
    return payload if isinstance(payload, list) else []


def iter_psydt_pairs(dialogues: Iterable[dict]) -> Iterable[DialoguePair]:
    for dialogue in dialogues:
        messages = dialogue.get("messages") or []
        if not isinstance(messages, list):
            continue
        system_prompt = next(
            (
                _clean_text(item.get("content"))
                for item in messages
                if item.get("role") == "system"
            ),
            "",
        )
        dialogue_id = str(dialogue.get("id", ""))
        tag = _clean_text(dialogue.get("normalizedTag"))
        turn_index = 0
        for index, message in enumerate(messages[:-1]):
            if message.get("role") != "user":
                continue
            next_message = messages[index + 1]
            if next_message.get("role") != "assistant":
                continue
            user_text = _clean_text(message.get("content"))
            assistant_text = _clean_text(next_message.get("content"))
            if not user_text or not assistant_text:
                continue
            turn_index += 1
            yield DialoguePair(
                user_text=user_text,
                assistant_text=assistant_text,
                tag=tag,
                dialogue_id=dialogue_id,
                turn_index=turn_index,
                system_prompt=system_prompt,
            )


def weak_interview_intent(
    text: str,
    cue_rules: Iterable[tuple[str, list[str]]],
) -> str:
    compact = _clean_text(text)
    matches: list[tuple[int, int, str]] = []
    safety_score = 0
    for rule_index, (label, keywords) in enumerate(cue_rules):
        score = sum(
            1
            for keyword in keywords
            if has_any_unnegated_keyword(compact, [keyword])
        )
        if score:
            matches.append((score, -rule_index, label))
            if label == "自杀意念":
                safety_score += score
    if safety_score:
        return "safety"
    if not matches:
        return ""
    matches.sort(key=lambda item: (-item[0], item[1]))
    return CUE_TO_INTERVIEW_INTENT.get(matches[0][2], "")


def build_external_intent_rows(
    psyqa_records: Iterable[dict],
    psydt_pairs: Iterable[DialoguePair],
    cue_rules: Iterable[tuple[str, list[str]]],
    max_per_label: int = 3000,
    seed: int = 42,
) -> tuple[list[dict], dict]:
    cue_rules = list(cue_rules)
    grouped: dict[str, list[dict]] = {}

    for index, record in enumerate(psyqa_records):
        text = " ".join(
            value
            for value in [record.get("question"), record.get("description")]
            if value
        )
        intent = weak_interview_intent(text, cue_rules)
        if not intent:
            continue
        grouped.setdefault(intent, []).append(
            {
                "text": text,
                "cue": f"interview:{intent}",
                "group": f"psyqa:train:{index}",
                "source": "psyqa_train",
            }
        )

    for pair in psydt_pairs:
        intent = weak_interview_intent(pair.user_text, cue_rules)
        if not intent:
            continue
        grouped.setdefault(intent, []).append(
            {
                "text": pair.user_text,
                "cue": f"interview:{intent}",
                "group": (
                    f"psydt:{pair.tag}:{pair.dialogue_id}:{pair.turn_index}"
                ),
                "source": "psydt_train",
            }
        )

    rng = random.Random(seed)
    rows: list[dict] = []
    source_counts: Counter[str] = Counter()
    capped_counts: dict[str, int] = {}
    for intent, items in sorted(grouped.items()):
        unique = {(item["text"], item["group"]): item for item in items}
        values = list(unique.values())
        rng.shuffle(values)
        selected = values[:max_per_label]
        rows.extend(selected)
        capped_counts[intent] = len(selected)
        source_counts.update(item["source"] for item in selected)

    report = {
        "rows": len(rows),
        "label_counts": capped_counts,
        "source_counts": dict(source_counts),
        "max_per_label": max_per_label,
    }
    return rows, report


def build_psydt_style_profile(
    pairs: Iterable[DialoguePair],
) -> dict:
    total = 0
    question_turns = 0
    reflection_turns = 0
    action_turns = 0
    lengths: list[int] = []
    tags: Counter[str] = Counter()
    therapy_prompts: Counter[str] = Counter()

    for pair in pairs:
        total += 1
        reply = pair.assistant_text
        lengths.append(len(reply))
        if "？" in reply or "?" in reply:
            question_turns += 1
        if any(term in reply for term in REFLECTION_TERMS):
            reflection_turns += 1
        if any(term in reply for term in ACTION_TERMS):
            action_turns += 1
        if pair.tag:
            tags[pair.tag] += 1
        if pair.system_prompt:
            therapy = (
                pair.system_prompt.split("心理", 1)[0]
                .replace("你是一位", "")
                .strip("，。 ")
            )
            if therapy:
                therapy_prompts[therapy[:40]] += 1

    return {
        "turns": total,
        "question_rate": question_turns / total if total else 0.0,
        "reflection_rate": reflection_turns / total if total else 0.0,
        "action_rate": action_turns / total if total else 0.0,
        "mean_reply_chars": sum(lengths) / total if total else 0.0,
        "top_tags": tags.most_common(20),
        "therapy_prompt_styles": therapy_prompts.most_common(10),
        "usage_boundary": (
            "用于咨询技术、语气和多轮结构学习；不是老年抑郁临床标签，"
            "不参与风险概率训练。"
        ),
    }


def load_psydt_style_profile(
    path: Path | str | None = None,
) -> dict:
    profile_path = Path(path or PSYDT_STYLE_PROFILE)
    if not profile_path.exists():
        return {}
    try:
        payload = json.loads(profile_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    return payload if isinstance(payload, dict) else {}
