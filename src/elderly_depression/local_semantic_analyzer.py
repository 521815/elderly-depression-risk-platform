"""Constrained local-model semantic analysis for dialogue turns."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass

from .local_semantic_runtime import (
    request_semantic_completion,
    semantic_runtime_available,
)


@dataclass(frozen=True)
class TurnSemantics:
    topics: tuple[str, ...] = ()
    facts: tuple[str, ...] = ()
    negations: tuple[str, ...] = ()
    temporal: str = ""
    risk_cues: tuple[str, ...] = ()
    missing_info: tuple[str, ...] = ()
    confidence: float = 0.0
    source: str = "fallback"
    error: str = ""

    def as_dict(self) -> dict[str, object]:
        return {
            "topics": list(self.topics),
            "facts": list(self.facts),
            "negations": list(self.negations),
            "temporal": self.temporal,
            "risk_cues": list(self.risk_cues),
            "missing_info": list(self.missing_info),
            "confidence": self.confidence,
            "source": self.source,
            "error": self.error,
        }


def _extract_json_object(text: str) -> dict:
    value = str(text or "").strip()
    value = re.sub(r"^```(?:json)?\s*", "", value, flags=re.IGNORECASE)
    value = re.sub(r"\s*```$", "", value)
    start = value.find("{")
    end = value.rfind("}")
    if start < 0 or end < start:
        raise ValueError("JSON object not found")
    parsed = json.loads(value[start : end + 1])
    if not isinstance(parsed, dict):
        raise ValueError("JSON root must be an object")
    return parsed


def _string_list(value: object, *, limit: int = 8) -> tuple[str, ...]:
    if not isinstance(value, list):
        return ()
    result: list[str] = []
    for item in value:
        text = re.sub(r"\s+", "", str(item or "")).strip()
        if text and text not in result:
            result.append(text[:40])
        if len(result) >= limit:
            break
    return tuple(result)


def parse_semantic_response(
    raw: str,
    *,
    allowed_topics: list[str] | tuple[str, ...],
    allowed_risk_cues: list[str] | tuple[str, ...] = (),
) -> TurnSemantics:
    data = _extract_json_object(raw)
    allowed_topic_set = set(allowed_topics)
    topics = tuple(
        item
        for item in _string_list(data.get("topics"))
        if item in allowed_topic_set
    )
    risk_cues = _string_list(data.get("risk_cues"))
    if allowed_risk_cues:
        allowed_cue_set = set(allowed_risk_cues)
        risk_cues = tuple(item for item in risk_cues if item in allowed_cue_set)
    try:
        confidence = max(
            0.0,
            min(float(data.get("confidence", 0.0)), 1.0),
        )
    except (TypeError, ValueError):
        confidence = 0.0
    temporal = re.sub(r"\s+", "", str(data.get("temporal") or ""))[:40]
    return TurnSemantics(
        topics=topics,
        facts=_string_list(data.get("facts")),
        negations=_string_list(data.get("negations")),
        temporal=temporal,
        risk_cues=risk_cues,
        missing_info=_string_list(data.get("missing_info")),
        confidence=confidence,
        source="local_model",
    )


def analyze_turn_semantics(
    user_text: str,
    *,
    pending_topic: str = "",
    allowed_topics: list[str] | tuple[str, ...],
    allowed_risk_cues: list[str] | tuple[str, ...] = (),
    enabled: bool = True,
) -> TurnSemantics:
    if not enabled or not semantic_runtime_available():
        return TurnSemantics(source="fallback", error="local_runtime_unavailable")
    prompt = (
        "你是老年抑郁筛查对话的受限语义分析器，不回答用户，不给建议。"
        "只分析用户当前这句话，并结合待答主题判断是否有明确的新主题。"
        "用户明确表达的新主题优先于待答主题。"
        "不要诊断，不要补写用户没有说过的事实。\n"
        f"待答主题：{pending_topic or '无'}\n"
        f"允许主题：{','.join(allowed_topics)}\n"
        f"允许风险线索：{','.join(allowed_risk_cues) or '无'}\n"
        f"用户文本：{user_text}\n"
        "只输出一个 JSON 对象，字段必须为："
        '{"topics":[],"facts":[],"negations":[],"temporal":"",'
        '"risk_cues":[],"missing_info":[],"confidence":0.0}。'
        "topics 只能使用允许主题；confidence 为 0 到 1。"
    )
    raw = request_semantic_completion(
        [{"role": "user", "content": prompt}],
        temperature=0.0,
        top_p=0.8,
        max_tokens=220,
    )
    if not raw:
        return TurnSemantics(source="fallback", error="empty_response")
    try:
        result = parse_semantic_response(
            raw,
            allowed_topics=allowed_topics,
            allowed_risk_cues=allowed_risk_cues,
        )
    except (ValueError, TypeError, json.JSONDecodeError) as exc:
        return TurnSemantics(source="fallback", error=str(exc)[:120])
    if result.confidence < 0.45:
        return TurnSemantics(
            topics=(),
            facts=result.facts,
            negations=result.negations,
            temporal=result.temporal,
            risk_cues=result.risk_cues,
            missing_info=result.missing_info,
            confidence=result.confidence,
            source="local_model",
            error="low_confidence",
        )
    return result


def rerank_planner_actions(
    user_text: str,
    *,
    topic: str,
    pending_topic: str,
    candidates: list[dict[str, str]],
    enabled: bool = True,
) -> tuple[str, str]:
    if not enabled or not candidates or not semantic_runtime_available():
        return "", "fallback"
    ids = [str(item.get("action_id") or "") for item in candidates]
    prompt = (
        "你是老年抑郁筛查的访谈计划排序器。不要生成新问题，不要诊断。"
        "只能从给定动作中选择一个最合适的下一步。\n"
        f"主题：{topic}\n"
        f"待答主题：{pending_topic or '无'}\n"
        f"用户文本：{user_text}\n"
        f"允许动作：{json.dumps(candidates, ensure_ascii=False)}\n"
        '只输出 JSON：{"action_id":"必须来自允许动作","confidence":0.0}'
    )
    raw = request_semantic_completion(
        [{"role": "user", "content": prompt}],
        temperature=0.0,
        top_p=0.8,
        max_tokens=120,
    )
    if not raw:
        return "", "fallback"
    try:
        data = _extract_json_object(raw)
        action_id = str(data.get("action_id") or "")
        confidence = float(data.get("confidence", 0.0))
    except (ValueError, TypeError, json.JSONDecodeError):
        return "", "fallback"
    if action_id not in ids or confidence < 0.5:
        return "", "fallback"
    return action_id, "local_model"
