import unittest
from unittest.mock import patch

from elderly_depression.local_rewriter import _valid_rewrite, rewrite_draft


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


if __name__ == "__main__":
    unittest.main()
