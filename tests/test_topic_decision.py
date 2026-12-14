import unittest

from elderly_depression.topic_decision import resolve_topic_decision


class TopicDecisionTests(unittest.TestCase):
    def test_safety_overrides_every_pending_question(self):
        decision = resolve_topic_decision(
            current_topic="interest",
            pending_topic="interest",
            current_turn_topics=["safety"],
            is_safety=True,
        )

        self.assertEqual(decision.selected_topic, "safety")
        self.assertEqual(decision.source, "safety")
        self.assertTrue(decision.should_clear_pending)

    def test_explicit_new_topic_overrides_pending_interest(self):
        decision = resolve_topic_decision(
            current_topic="interest",
            pending_topic="interest",
            current_turn_topics=["sleep"],
            is_elliptical=True,
        )

        self.assertEqual(decision.selected_topic, "sleep")
        self.assertEqual(decision.source, "explicit_topic")
        self.assertTrue(decision.should_clear_pending)

    def test_professional_topic_overrides_generic_anxiety(self):
        decision = resolve_topic_decision(
            current_topic="mood",
            pending_topic="sleep",
            current_turn_topics=["mood"],
            professional_topic="somatic",
        )

        self.assertEqual(decision.selected_topic, "somatic")
        self.assertEqual(decision.source, "professional_intent")
        self.assertTrue(decision.should_clear_pending)

    def test_short_answer_inherits_pending_topic(self):
        decision = resolve_topic_decision(
            current_topic="sleep",
            pending_topic="interest",
            is_short_answer=True,
        )

        self.assertEqual(decision.selected_topic, "interest")
        self.assertTrue(decision.inherits_pending)
        self.assertFalse(decision.should_clear_pending)

    def test_clock_answer_inherits_pending_slot(self):
        decision = resolve_topic_decision(
            current_topic="sleep",
            pending_topic="sleep",
            is_elliptical=True,
        )

        self.assertEqual(decision.selected_topic, "sleep")
        self.assertTrue(decision.inherits_pending)

    def test_locked_safety_slot_is_not_replaced_without_explicit_topic(self):
        decision = resolve_topic_decision(
            current_topic="safety",
            pending_topic="safety",
            pending_locked=True,
        )

        self.assertTrue(decision.inherits_pending)
        self.assertFalse(decision.should_clear_pending)

    def test_followup_without_new_topic_inherits_pending(self):
        decision = resolve_topic_decision(
            current_topic="interest",
            pending_topic="sleep",
        )

        self.assertEqual(decision.selected_topic, "sleep")
        self.assertEqual(decision.reason, "followup_without_new_topic")
        self.assertTrue(decision.inherits_pending)
        self.assertFalse(decision.should_clear_pending)

    def test_mood_followup_keeps_incidental_sleep_word_in_context(self):
        decision = resolve_topic_decision(
            current_topic="mood",
            pending_topic="mood",
            current_turn_topics=["sleep"],
            followup_detail_for_pending=True,
        )

        self.assertEqual(decision.selected_topic, "mood")
        self.assertTrue(decision.inherits_pending)
        self.assertFalse(decision.should_clear_pending)

    def test_non_elliptical_turn_clears_stale_pending_slot(self):
        decision = resolve_topic_decision(
            current_topic="mood",
            pending_topic="interest",
            current_turn_topics=["mood"],
        )

        self.assertEqual(decision.selected_topic, "mood")
        self.assertEqual(decision.source, "explicit_topic")
        self.assertTrue(decision.should_clear_pending)

    def test_correction_has_precedence_over_pending(self):
        decision = resolve_topic_decision(
            current_topic="interest",
            pending_topic="sleep",
            current_turn_topics=["somatic"],
            is_correction=True,
        )

        self.assertEqual(decision.selected_topic, "somatic")
        self.assertEqual(decision.source, "correction")
        self.assertTrue(decision.should_clear_pending)


if __name__ == "__main__":
    unittest.main()
