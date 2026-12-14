import unittest

from elderly_depression.dialogue_planner import (
    apply_action_selection,
    plan_clinical_action,
)


class DialoguePlannerTests(unittest.TestCase):
    def test_sleep_plan_prioritizes_pattern_before_duration(self):
        plan = plan_clinical_action(topic="sleep")

        self.assertIsNotNone(plan.selected)
        self.assertEqual(plan.selected.goal, "sleep_pattern")
        self.assertIn("sleep_pattern", plan.missing_goals)

    def test_addressed_duration_is_not_asked_again(self):
        plan = plan_clinical_action(
            topic="mood",
            addressed_issues={"mood_duration_checked"},
            clinical_findings={"duration": "一个多月"},
        )

        self.assertNotIn("duration", plan.missing_goals)
        self.assertNotEqual(plan.selected.goal, "duration")

    def test_cognition_safety_has_highest_priority(self):
        plan = plan_clinical_action(topic="cognition")

        self.assertEqual(plan.selected.goal, "safety")
        self.assertEqual(plan.selected.action_id, "cognition:safety")

    def test_semantic_missing_goal_promotes_eligible_action(self):
        plan = plan_clinical_action(
            topic="interest",
            semantic_missing_goals=["functional_impact"],
        )

        self.assertEqual(plan.selected.goal, "functional_impact")

    def test_action_selection_must_be_an_allowed_candidate(self):
        plan = plan_clinical_action(topic="social")
        allowed = plan.candidates[-1].action_id
        updated = apply_action_selection(plan, allowed)
        rejected = apply_action_selection(plan, "invented:action")

        self.assertEqual(updated.selected.action_id, allowed)
        self.assertEqual(updated.source, "local_model")
        self.assertEqual(rejected.selected, plan.selected)
        self.assertEqual(rejected.source, plan.source)


if __name__ == "__main__":
    unittest.main()
