import unittest
from unittest.mock import patch

from elderly_depression.local_rewriter import (
    RewriteOutcome,
    _polish_draft,
    _valid_rewrite,
    rewrite_draft,
    rewrite_draft_outcome,
)


class LocalRewriterTests(unittest.TestCase):
    def test_valid_rewrite_preserves_meaning_and_one_question(self):
        draft = (
            "如果晚睡晚起经常出现，作息会越来越难稳定。"
            "可以先固定起床时间，再逐步提前上床。您觉得早上几点起床容易坚持？"
        )
        candidate = (
            "如果经常晚睡晚起，作息确实会越来越难调整。"
            "可以先固定每天的起床时间，再慢慢提前上床。"
            "您觉得早上几点起床比较容易坚持？"
        )

        self.assertTrue(_valid_rewrite(draft, candidate))

    def test_invalid_rewrite_falls_back_to_draft(self):
        draft = "听起来最近睡眠让您很累。您更明显的是入睡困难，还是夜里容易醒？"
        with patch(
            "elderly_depression.local_rewriter.local_rewrite_available",
            return_value=False,
        ):
            self.assertEqual(rewrite_draft("最近睡不好", draft), draft)

    def test_diagnostic_rewrite_is_rejected(self):
        draft = "最近睡不好可能和压力有关。您通常几点上床？"
        candidate = "您已经确诊抑郁症。您通常几点上床？"

        self.assertFalse(_valid_rewrite(draft, candidate))

    def test_rewrite_cannot_drop_actionable_advice(self):
        draft = "可以先写下自己的感受，再找一个信任的人说说。最近最难受的是哪件事？"
        candidate = "听起来这件事让人难受。最近最难受的是哪件事？"

        self.assertFalse(_valid_rewrite(draft, candidate))

    def test_rewrite_cannot_invent_new_clinical_facts(self):
        draft = "听起来这件事占用了您不少心思，确实不容易放下。最近哪件事最困扰您？"
        candidate = (
            "听起来这件事占用了您不少心思，焦虑也影响了睡眠，确实不容易放下。"
            "最近哪件事最困扰您？"
        )

        self.assertFalse(_valid_rewrite(draft, candidate, "最近总是放不下"))

    def test_rewrite_cannot_drop_anger_or_orthostatic_symptoms(self):
        anger_draft = "最近脾气特别大，一点小事就发火。"
        anger_candidate = "听起来您最近心里不太舒服，确实不容易。"
        orthostatic_draft = "起床一站起来就头晕，眼前发黑，差点摔倒。"
        orthostatic_candidate = "听起来您走路不太稳，差点摔倒，需要留意安全。"

        self.assertFalse(_valid_rewrite(anger_draft, anger_candidate))
        self.assertFalse(_valid_rewrite(orthostatic_draft, orthostatic_candidate))

    def test_rewrite_cannot_replace_specific_cognitive_changes_with_generic_forgetfulness(self):
        draft = "反应变慢，说话时经常找不到词，需要排查认知变化。"
        candidate = "听起来您最近比较健忘，需要排查认知变化。"

        self.assertFalse(_valid_rewrite(draft, candidate))

    def test_rewrite_cannot_change_numbers_or_time(self):
        draft = "可以先连续记录一周，再看睡眠有没有变化。您通常几点上床？"
        candidate = "可以先连续记录两周，再看睡眠有没有变化。您通常几点上床？"

        self.assertFalse(_valid_rewrite(draft, candidate))

    def test_rewrite_must_preserve_the_question(self):
        draft = "可以先固定起床时间，再逐步提前上床。您早上几点起床比较容易坚持？"
        candidate = "可以先固定起床时间，再逐步提前上床，这样作息会慢慢稳定。"

        self.assertFalse(_valid_rewrite(draft, candidate))

    def test_rewrite_rejects_informal_pronoun_mismatch(self):
        draft = "听起来您最近压力很大。您最希望先谈哪一件事？"
        candidate = "听起来你最近压力很大。你最希望先谈哪一件事？"

        self.assertFalse(_valid_rewrite(draft, candidate, "我最近压力很大"))

    def test_rewrite_cannot_drop_empathy_acknowledgement(self):
        draft = "听起来这件事让您很累。您最希望先谈哪一件事？"
        candidate = "您为这件事感到很累。您最希望先谈哪一件事？"

        self.assertFalse(_valid_rewrite(draft, candidate))

    def test_rewrite_cannot_turn_collaborative_advice_into_a_command(self):
        draft = "可以先写下最影响生活的一点。您最希望先谈哪一件事？"
        candidate = "请您先写下最影响生活的一点。您最希望先谈哪一件事？"

        self.assertFalse(_valid_rewrite(draft, candidate))

    def test_rewrite_cannot_invert_burden_into_permission(self):
        draft = "听起来这件事会让您反复琢磨。您最希望先谈哪一件事？"
        candidate = "听起来这件事可以让您反复琢磨。您最希望先谈哪一件事？"

        self.assertFalse(_valid_rewrite(draft, candidate))

    def test_rewrite_keeps_grounded_honorific_rewrite(self):
        draft = (
            "如果晚睡晚起经常出现，作息会越来越难稳定。"
            "可以先固定起床时间，再逐步提前上床。您觉得早上几点起床容易坚持？"
        )
        candidate = (
            "如果经常晚睡晚起，作息确实会越来越难调整。"
            "可以先固定每天的起床时间，再慢慢提前上床。"
            "我们可以一起调整，您觉得早上几点起床比较容易坚持？"
        )

        self.assertTrue(_valid_rewrite(draft, candidate, "最近总是晚睡晚起"))

    def test_second_candidate_is_used_when_first_drifts(self):
        draft = "听起来您最近压力很大。您最希望先谈哪一件事？"
        drifting = "听起来你很绝望。你最希望先谈哪一件事？"
        grounded = "听起来您最近承受了不少压力。您最希望先谈哪一件事？"

        with (
            patch(
                "elderly_depression.local_rewriter.local_rewrite_available",
                return_value=True,
            ),
            patch(
                "elderly_depression.local_rewriter._ensure_server",
                return_value=True,
            ),
            patch(
                "elderly_depression.local_rewriter._request_candidate",
                side_effect=[drifting, grounded],
            ) as request_candidate,
        ):
            outcome = rewrite_draft_outcome("我最近压力很大", draft)

        self.assertEqual(outcome.text, grounded)
        self.assertTrue(outcome.accepted)
        self.assertEqual(outcome.attempts, 2)
        self.assertEqual(request_candidate.call_count, 2)

    def test_safety_reply_never_uses_local_model(self):
        draft = "请先确认孩子现在是否安全，并马上联系医生或拨打 12356。孩子现在安全吗？"

        with (
            patch(
                "elderly_depression.local_rewriter.local_rewrite_available",
                return_value=True,
            ),
            patch(
                "elderly_depression.local_rewriter._ensure_server",
                return_value=True,
            ) as ensure_server,
            patch(
                "elderly_depression.local_rewriter._request_candidate",
            ) as request_candidate,
        ):
            outcome = rewrite_draft_outcome("孩子说要伤害自己", draft)

        self.assertEqual(outcome, RewriteOutcome(draft, False, "safety_reply"))
        ensure_server.assert_not_called()
        request_candidate.assert_not_called()

    def test_polish_draft_removes_repeated_opening_without_model(self):
        draft = "听起来这件事听起来已经占用了不少心思 ，确实不容易放下。。。"

        self.assertEqual(
            _polish_draft(draft),
            "听起来这件事已经占用了不少心思，确实不容易放下。",
        )

    def test_unavailable_model_still_returns_safe_micro_polish(self):
        draft = "听起来这件事听起来已经占用了不少心思。您最希望先谈哪一件？"
        with patch(
            "elderly_depression.local_rewriter.local_rewrite_available",
            return_value=False,
        ):
            result = rewrite_draft("最近总放不下", draft)

        self.assertEqual(
            result,
            "听起来这件事已经占用了不少心思。您最希望先谈哪一件？",
        )


if __name__ == "__main__":
    unittest.main()
