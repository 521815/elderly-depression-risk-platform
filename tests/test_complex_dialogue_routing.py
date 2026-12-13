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

    def test_romantic_fraud_gets_loss_and_boundary_response(self):
        reply = self._reply(
            "routing-romantic-fraud",
            "被渣男前度骗了30多万，现在觉得自己的一辈子毁于一旦，怎么办？",
        )

        self.assertIn("金钱损失", reply)
        self.assertIn("转账记录", reply)
        self.assertIn("人身安全", reply)
        self.assertNotIn("精神疾病", reply)
        self.assertEqual(reply.count("？"), 1)

    def test_partner_emotional_distance_is_not_routed_to_friend_advice(self):
        reply = self._reply(
            "routing-partner-distance",
            "和男友在一起半年多了，开始感觉和他没有心灵交流了，越来越疏远。",
        )

        self.assertIn("亲密感", reply)
        self.assertIn("疏远", reply)
        self.assertNotIn("朋友之间的边界", reply)
        self.assertEqual(reply.count("？"), 1)

    def test_infant_care_exhaustion_gets_assessment_and_support(self):
        reply = self._reply(
            "routing-infant-care",
            "宝宝21个月，没有一天我是快乐的，我该怎么办？",
        )

        self.assertIn("照护", reply)
        self.assertIn("专业评估", reply)
        self.assertIn("伤害自己或宝宝", reply)
        self.assertEqual(reply.count("？"), 1)

    def test_spousal_bereavement_is_supported_without_immediate_pathology(self):
        agent = AgentAdapter(api_key=None)
        reply = agent.chat(
            [{"role": "user", "text": "老伴去世半年了，我每天都提不起精神，也不想吃饭。"}],
            {"mode": "interview"},
            session_id="routing-bereavement",
        )
        snapshot = agent.snapshot(
            {"mode": "interview"},
            session_id="routing-bereavement",
        )

        self.assertIn("哀伤", reply)
        self.assertIn("不是“矫情”或软弱", reply)
        self.assertIn("睡眠和吃饭", reply)
        self.assertIn("近期丧偶", snapshot["risk_cues"])
        self.assertNotIn("抑郁症", reply)
        self.assertEqual(reply.count("？"), 1)


if __name__ == "__main__":
    unittest.main()
