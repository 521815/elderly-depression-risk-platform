import unittest

from backend_api.agent_adapter import AgentAdapter


class ComplexDialogueRoutingTests(unittest.TestCase):
    def _reply(self, session: str, text: str) -> str:
        return AgentAdapter(api_key=None).chat(
            [{"role": "user", "text": text}],
            {"mode": "interview"},
            session_id=session,
        )

    def test_roommate_conflict_is_not_routed_to_interest(self):
        reply = self._reply(
            "routing-roommate",
            (
                "大学期末作业让我们四个舍友吵了一架，现在她们都避开我，"
                "回宿舍很尴尬，我既有被孤立的感觉，也觉得自己当时发脾气不对。"
            ),
        )

        self.assertIn("宿舍", reply)
        self.assertIn("孤立", reply)
        self.assertNotIn("喜欢的事", reply)
        self.assertEqual(reply.count("？"), 1)

    def test_existential_confusion_is_not_misread_as_back_pain(self):
        reply = self._reply(
            "routing-existential",
            (
                "有时候觉得自己像孤独的灵魂，在迷雾中寻找方向，"
                "抓住一点光以后又发现背后还有迷雾，不知道自己是谁、要往哪里去。"
            ),
        )

        self.assertIn("自己是谁", reply)
        self.assertNotIn("背不舒服", reply)
        self.assertEqual(reply.count("？"), 1)

    def test_repetitive_behavior_gets_cautious_functional_assessment(self):
        reply = self._reply(
            "routing-repetition",
            (
                "我最近总过度关注某些行为，控制不住地反复检查和确认，"
                "已经影响学习，也很担心自己是不是有精神方面疾病。"
            ),
        )

        self.assertIn("不能判断是不是精神疾病", reply)
        self.assertIn("学习", reply)
        self.assertEqual(reply.count("？"), 1)

    def test_co_parenting_conflict_gets_family_specific_response(self):
        reply = self._reply(
            "routing-co-parenting",
            (
                "妻子经常因为作业吵孩子，我劝也不听，"
                "现在孩子一见她回家就紧张，家里每天都在恶性循环。"
            ),
        )

        self.assertIn("伴侣", reply)
        self.assertIn("教育规则", reply)
        self.assertEqual(reply.count("？"), 1)


if __name__ == "__main__":
    unittest.main()
