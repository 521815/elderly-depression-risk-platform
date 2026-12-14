"""Clinical next-action planning for the depression interview."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class PlannerAction:
    action_id: str
    topic: str
    goal: str
    question: str
    reason: str

    def as_dict(self) -> dict[str, str]:
        return {
            "action_id": self.action_id,
            "topic": self.topic,
            "goal": self.goal,
            "question": self.question,
            "reason": self.reason,
        }


@dataclass(frozen=True)
class ClinicalPlan:
    topic: str
    candidates: tuple[PlannerAction, ...] = ()
    selected: PlannerAction | None = None
    source: str = "rules"
    missing_goals: tuple[str, ...] = ()

    def as_dict(self) -> dict[str, object]:
        return {
            "topic": self.topic,
            "candidates": [item.as_dict() for item in self.candidates],
            "selected": self.selected.as_dict() if self.selected else None,
            "source": self.source,
            "missing_goals": list(self.missing_goals),
        }


PLAN_QUESTIONS: dict[str, list[tuple[str, str, str]]] = {
    "sleep": [
        ("duration", "持续时间", "这种睡眠变化大概持续多久了？"),
        ("frequency", "出现频率", "最近一周大概有几天出现这种情况？"),
        ("daytime_impact", "白天功能", "白天会不会明显困倦或没精神？"),
        ("sleep_pattern", "睡眠类型", "更明显的是入睡困难、夜醒、早醒，还是睡够仍不解乏？"),
    ],
    "interest": [
        ("duration", "持续时间", "兴趣和劲头下降大概持续多久了？"),
        ("scope", "影响范围", "现在是完全不想做，还是只对一部分事情没兴趣？"),
        ("functional_impact", "日常影响", "这有没有影响出门、见人或日常照顾自己？"),
    ],
    "mood": [
        ("duration", "持续时间", "这种低落或难受大概持续多久了？"),
        ("functional_impact", "功能影响", "它有没有影响吃饭、睡眠、出门或做事？"),
        ("support", "支持资源", "难受的时候，身边有没有能马上联系的人？"),
    ],
    "negative_cognition": [
        ("frequency", "出现频率", "这种自责或无望的想法大概多久出现一次？"),
        ("safety", "安全评估", "出现这些想法时，有没有伤害自己的打算？"),
        ("support", "支持资源", "现在有没有人能陪着您一起处理这些感受？"),
    ],
    "cognition": [
        ("onset", "起病时间", "这些记性、注意力或找词变化大概从什么时候开始？"),
        ("functional_impact", "生活影响", "有没有影响做饭、用药、出门或管理钱财？"),
        ("safety", "居家安全", "最近有没有忘记关火、吃错药或出门迷路？"),
    ],
    "social": [
        ("contact_frequency", "联系频率", "最近一周和熟悉的人见过面或通过电话吗？"),
        ("support", "支持资源", "遇到急事时，有能马上联系到的人吗？"),
        ("loneliness_impact", "孤独影响", "孤单感有没有影响吃饭、睡眠或出门？"),
    ],
    "somatic": [
        ("location", "具体部位", "现在最明显的不舒服在哪个部位？"),
        ("duration", "持续时间", "这个不舒服大概持续多久了？"),
        ("functional_impact", "功能影响", "有没有影响走路、吃饭、睡眠或日常活动？"),
        ("medical_help", "就医情况", "最近有没有看医生、检查或调整用药？"),
    ],
}

ACTION_PRIORITIES = {
    "cognition": ["safety", "functional_impact", "onset"],
    "negative_cognition": ["safety", "frequency", "support"],
    "mood": ["functional_impact", "duration", "support"],
    "sleep": ["sleep_pattern", "duration", "daytime_impact", "frequency"],
    "somatic": ["location", "functional_impact", "duration", "medical_help"],
    "interest": ["scope", "duration", "functional_impact"],
    "social": ["support", "contact_frequency", "loneliness_impact"],
}


def _covered_goals(
    topic: str,
    addressed_issues: set[str] | list[str],
    clinical_findings: dict[str, str],
    semantic_missing_goals: list[str] | tuple[str, ...],
) -> set[str]:
    covered: set[str] = set()
    addressed = {str(item) for item in addressed_issues}
    if any("duration" in item for item in addressed) or clinical_findings.get("duration"):
        covered.add("duration")
    if any("functional" in item or "impact" in item for item in addressed) or clinical_findings.get("functional_impact"):
        covered.add("functional_impact")
    if topic == "cognition" and any(
        marker in addressed
        for marker in ["cognition_safety", "cognition_function"]
    ):
        covered.update({"safety", "functional_impact"})
    if topic == "negative_cognition" and "negative_cognition_safety" in addressed:
        covered.add("safety")
    return covered


def plan_clinical_action(
    *,
    topic: str,
    addressed_issues: set[str] | list[str] | None = None,
    clinical_findings: dict[str, str] | None = None,
    semantic_missing_goals: list[str] | tuple[str, ...] = (),
) -> ClinicalPlan:
    definitions = PLAN_QUESTIONS.get(topic, [])
    if not definitions:
        return ClinicalPlan(topic=topic)
    addressed = set(addressed_issues or [])
    findings = dict(clinical_findings or {})
    covered = _covered_goals(
        topic,
        addressed,
        findings,
        semantic_missing_goals,
    )
    missing_goals_base = tuple(
        goal for goal, _, _ in definitions if goal not in covered
    )
    semantic_missing = tuple(
        goal
        for goal in semantic_missing_goals
        if goal in missing_goals_base
    )
    missing_goals = semantic_missing + tuple(
        goal for goal in missing_goals_base if goal not in semantic_missing
    )
    candidates = tuple(
        PlannerAction(
            action_id=f"{topic}:{goal}",
            topic=topic,
            goal=goal,
            question=question,
            reason=f"missing:{goal}",
        )
        for goal, _, question in definitions
        if goal in missing_goals
    )
    if not candidates:
        return ClinicalPlan(topic=topic, missing_goals=missing_goals)
    priority = ACTION_PRIORITIES.get(topic, [])
    by_goal = {item.goal: item for item in candidates}
    selected = None
    if semantic_missing:
        selected = by_goal.get(semantic_missing[0])
    if selected is None:
        selected = next(
            (by_goal[goal] for goal in priority if goal in by_goal),
            candidates[0],
        )
    return ClinicalPlan(
        topic=topic,
        candidates=candidates,
        selected=selected,
        missing_goals=missing_goals,
    )


def apply_action_selection(
    plan: ClinicalPlan,
    action_id: str,
    source: str = "local_model",
) -> ClinicalPlan:
    selected = next(
        (item for item in plan.candidates if item.action_id == action_id),
        None,
    )
    if selected is None:
        return plan
    return ClinicalPlan(
        topic=plan.topic,
        candidates=plan.candidates,
        selected=selected,
        source=source,
        missing_goals=plan.missing_goals,
    )
