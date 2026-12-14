"""Central topic arbitration for one dialogue turn."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class TopicDecision:
    selected_topic: str
    source: str
    reason: str
    explicit_current_turn: bool
    inherits_pending: bool
    should_clear_pending: bool

    def as_dict(self) -> dict[str, object]:
        return {
            "selected_topic": self.selected_topic,
            "source": self.source,
            "reason": self.reason,
            "explicit_current_turn": self.explicit_current_turn,
            "inherits_pending": self.inherits_pending,
            "should_clear_pending": self.should_clear_pending,
        }


def resolve_topic_decision(
    *,
    current_topic: str,
    pending_topic: str | None,
    current_turn_topics: list[str] | tuple[str, ...] = (),
    professional_topic: str = "",
    is_safety: bool = False,
    is_correction: bool = False,
    is_short_answer: bool = False,
    is_elliptical: bool = False,
    pending_locked: bool = False,
    followup_detail_for_pending: bool = False,
) -> TopicDecision:
    """Apply the fixed precedence order for a single user turn.

    Safety and explicit corrections always override pending questions. A direct
    topic in the current utterance also overrides pending state. Pending state is
    inherited only for genuinely elliptical answers such as "愿意的", "没有",
    or a clock time.
    """

    topics = [
        topic
        for topic in current_turn_topics
        if topic and topic != "safety"
    ]
    explicit_topic = professional_topic or (topics[0] if topics else "")

    if is_safety:
        return TopicDecision(
            selected_topic="safety",
            source="safety",
            reason="safety_rule",
            explicit_current_turn=True,
            inherits_pending=False,
            should_clear_pending=bool(pending_topic),
        )
    if is_correction:
        selected = explicit_topic or pending_topic or current_topic
        return TopicDecision(
            selected_topic=selected,
            source="correction",
            reason="user_correction",
            explicit_current_turn=bool(explicit_topic),
            inherits_pending=False,
            should_clear_pending=bool(pending_topic),
        )
    if pending_topic and followup_detail_for_pending:
        return TopicDecision(
            selected_topic=pending_topic,
            source="pending_slot",
            reason="locked_followup_detail_inherits_pending",
            explicit_current_turn=False,
            inherits_pending=True,
            should_clear_pending=False,
        )
    if explicit_topic:
        return TopicDecision(
            selected_topic=explicit_topic,
            source="professional_intent" if professional_topic else "explicit_topic",
            reason="current_turn_topic",
            explicit_current_turn=True,
            inherits_pending=False,
            should_clear_pending=bool(
                pending_topic and pending_topic != explicit_topic
            ),
        )
    if pending_topic and pending_locked:
        return TopicDecision(
            selected_topic=pending_topic,
            source="pending_slot",
            reason="locked_pending_slot",
            explicit_current_turn=False,
            inherits_pending=True,
            should_clear_pending=False,
        )
    if pending_topic and (is_short_answer or is_elliptical):
        return TopicDecision(
            selected_topic=pending_topic,
            source="pending_slot",
            reason="elliptical_answer_inherits_pending",
            explicit_current_turn=False,
            inherits_pending=True,
            should_clear_pending=False,
        )
    if pending_topic:
        return TopicDecision(
            selected_topic=pending_topic,
            source="pending_slot",
            reason="followup_without_new_topic",
            explicit_current_turn=False,
            inherits_pending=True,
            should_clear_pending=False,
        )
    return TopicDecision(
        selected_topic=current_topic,
        source="current_topic",
        reason="default_current_topic",
        explicit_current_turn=False,
        inherits_pending=False,
        should_clear_pending=bool(pending_topic),
    )
