import unittest

from elderly_depression.external_dialogue import (
    build_external_intent_rows,
    build_psydt_style_profile,
    iter_psydt_pairs,
    parse_psyqa_record,
    weak_interview_intent,
)


class ExternalDialogueTests(unittest.TestCase):
    def test_parse_psyqa_generation_record(self):
        parsed = parse_psyqa_record(
            "[QUESTION]最近睡不着怎么办？"
            "[DESCRIPTION]晚上总是醒。"
            "[LABEL]睡眠,失眠"
            "[ANSWER]可以先固定起床时间。"
            "[ANA]需要先确认睡眠规律。"
        )

        self.assertIsNotNone(parsed)
        self.assertEqual(parsed["question"], "最近睡不着怎么办？")
        self.assertIn("固定起床时间", parsed["answer"])

    def test_iter_psydt_pairs_keeps_adjacent_counselor_turn(self):
        dialogues = [
            {
                "id": 7,
                "normalizedTag": "情绪",
                "messages": [
                    {"role": "system", "content": "你是一位心理咨询师。"},
                    {"role": "user", "content": "最近很难受。"},
                    {"role": "assistant", "content": "听起来这段时间不容易。"},
                    {"role": "user", "content": "晚上也睡不好。"},
                    {"role": "assistant", "content": "晚上大概几点睡？"},
                ],
            }
        ]

        pairs = list(iter_psydt_pairs(dialogues))

        self.assertEqual(len(pairs), 2)
        self.assertEqual(pairs[0].dialogue_id, "7")
        self.assertEqual(pairs[1].turn_index, 2)
        self.assertIn("几点睡", pairs[1].assistant_text)

    def test_weak_label_prefers_safety_and_reduces_duplicates(self):
        cue_rules = [
            ("自杀意念", ["不想活"]),
            ("睡眠差", ["睡不着", "不想活"]),
        ]
        rows, report = build_external_intent_rows(
            [{"question": "晚上睡不着，不想活了", "description": ""}],
            [
                type(
                    "Pair",
                    (),
                    {
                        "user_text": "最近总是睡不着",
                        "tag": "睡眠",
                        "dialogue_id": "1",
                        "turn_index": 1,
                    },
                )()
            ],
            cue_rules,
            max_per_label=10,
        )

        self.assertEqual(
            weak_interview_intent("晚上睡不着，不想活了", cue_rules),
            "safety",
        )
        self.assertEqual(len(rows), len({(row["text"], row["cue"]) for row in rows}))
        self.assertEqual(report["rows"], len(rows))

    def test_psydt_style_profile_reports_rates(self):
        pairs = list(
            iter_psydt_pairs(
                [
                    {
                        "id": 1,
                        "normalizedTag": "情绪",
                        "messages": [
                            {"role": "user", "content": "我很难受。"},
                            {
                                "role": "assistant",
                                "content": "听起来不容易。你觉得最难受的是哪一点？",
                            },
                        ],
                    }
                ]
            )
        )

        profile = build_psydt_style_profile(pairs)

        self.assertEqual(profile["turns"], 1)
        self.assertEqual(profile["question_rate"], 1.0)
        self.assertGreater(profile["reflection_rate"], 0)


if __name__ == "__main__":
    unittest.main()
