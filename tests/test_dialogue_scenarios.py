import unittest

from backend_api.agent_adapter import AgentAdapter


class DialogueScenarioTests(unittest.TestCase):
    def test_recovery_and_hobby_are_not_misread_as_anhedonia(self):
        agent = AgentAdapter(api_key=None)
        session = "scenario-recovery-hobby"
        first = agent.chat(
            [
                {
                    "role": "user",
                    "text": "还行，就是因为感冒有点无力，现在好多了",
                }
            ],
            {"mode": "interview"},
            session_id=session,
        )
        second = agent.chat(
            [
                {"role": "user", "text": "还行，就是因为感冒有点无力，现在好多了"},
                {"role": "assistant", "text": first},
                {"role": "user", "text": "喜欢健身"},
            ],
            {"mode": "interview"},
            session_id=session,
        )

        self.assertIn("感冒", first)
        self.assertNotIn("提不起兴趣", first)
        self.assertIn("健身", second)
        self.assertNotIn("以前喜欢的事变得不想做", second)

    def test_topic_switch_preempts_pending_sleep_question(self):
        agent = AgentAdapter(api_key=None)
        session = "scenario-topic-switch"
        first = agent.chat(
            [{"role": "user", "text": "晚上总醒"}],
            {"mode": "interview"},
            session_id=session,
        )
        second = agent.chat(
            [
                {"role": "user", "text": "晚上总醒"},
                {"role": "assistant", "text": first},
                {"role": "user", "text": "其实我更担心血压高"},
            ],
            {"mode": "interview"},
            session_id=session,
        )

        self.assertIn("血压", second)
        self.assertNotIn("夜里反复醒来", second)

    def test_correction_removes_stale_diet_interpretation(self):
        agent = AgentAdapter(api_key=None)
        session = "scenario-correction"
        first = agent.chat(
            [{"role": "user", "text": "最近吃不下"}],
            {"mode": "interview"},
            session_id=session,
        )
        second = agent.chat(
            [
                {"role": "user", "text": "最近吃不下"},
                {"role": "assistant", "text": first},
                {"role": "user", "text": "不是胃口，是牙疼吃不了"},
            ],
            {"mode": "interview"},
            session_id=session,
        )

        self.assertIn("牙疼", second)
        self.assertIn("不是胃口", second)
        snapshot = agent.snapshot({"mode": "interview"}, session_id=session)
        self.assertNotIn("饮食变化", snapshot["risk_cues"])

    def test_positive_activity_is_not_routed_to_hopelessness(self):
        agent = AgentAdapter(api_key=None)
        reply = agent.chat(
            [{"role": "user", "text": "今天精神不错，出去走了走"}],
            {"mode": "interview"},
            session_id="scenario-positive-activity",
        )

        self.assertIn("精神不错", reply)
        self.assertNotIn("生活里的价值", reply)
        self.assertNotIn("没盼头", reply)

    def test_temporary_stress_recovery_clears_mood_risk(self):
        agent = AgentAdapter(api_key=None)
        session = "scenario-stress-recovery"
        first = agent.chat(
            [{"role": "user", "text": "这两天家里有事，心里烦"}],
            {"mode": "interview"},
            session_id=session,
        )
        second = agent.chat(
            [
                {"role": "user", "text": "这两天家里有事，心里烦"},
                {"role": "assistant", "text": first},
                {"role": "user", "text": "事情处理完了，现在好多了"},
            ],
            {"mode": "interview"},
            session_id=session,
        )

        self.assertIn("好多了", second)
        self.assertNotIn("持续：两天", second)
        snapshot = agent.snapshot({"mode": "interview"}, session_id=session)
        self.assertNotIn("情绪低落", snapshot["risk_cues"])

    def test_social_isolation_is_not_interest_loss(self):
        agent = AgentAdapter(api_key=None)
        reply = agent.chat(
            [{"role": "user", "text": "最近一个人，不想出门"}],
            {"mode": "interview"},
            session_id="scenario-social",
        )
        snapshot = agent.snapshot({"mode": "interview"}, session_id="scenario-social")

        self.assertIn("说话", reply)
        self.assertIn("社交孤立", snapshot["risk_cues"])
        self.assertNotIn("兴趣减退", snapshot["risk_cues"])

    def test_partial_loneliness_is_not_medication_or_social_isolation(self):
        agent = AgentAdapter(api_key=None)
        reply = agent.chat(
            [{"role": "user", "text": "有时候会孤单，大部分时间还好"}],
            {"mode": "interview"},
            session_id="scenario-partial-loneliness",
        )
        snapshot = agent.snapshot(
            {"mode": "interview"},
            session_id="scenario-partial-loneliness",
        )

        self.assertIn("偶尔感到孤单", reply)
        self.assertNotIn("漏服", reply)
        self.assertNotIn("药盒", reply)
        self.assertIn("偶发孤单", snapshot["risk_cues"])
        self.assertNotIn("社交孤立", snapshot["risk_cues"])
        self.assertNotIn("用药管理", snapshot["risk_cues"])

    def test_fall_is_not_misread_as_sleep_problem(self):
        agent = AgentAdapter(api_key=None)
        reply = agent.chat(
            [{"role": "user", "text": "昨晚摔了一跤"}],
            {"mode": "interview"},
            session_id="scenario-fall",
        )

        self.assertIn("受伤", reply)
        self.assertNotIn("入睡困难", reply)

    def test_boundary_request_is_respected(self):
        agent = AgentAdapter(api_key=None)
        reply = agent.chat(
            [{"role": "user", "text": "心里难受，但我不想说"}],
            {"mode": "interview"},
            session_id="scenario-boundary",
        )

        self.assertIn("不勉强", reply)
        self.assertIn("安静", reply)
        self.assertNotIn("白天精神", reply)

    def test_positive_diet_does_not_create_somatic_or_diet_risk(self):
        agent = AgentAdapter(api_key=None)
        reply = agent.chat(
            [{"role": "user", "text": "最近胃口好，体重也稳定"}],
            {"mode": "interview"},
            session_id="scenario-positive-diet",
        )
        snapshot = agent.snapshot(
            {"mode": "interview"},
            session_id="scenario-positive-diet",
        )

        self.assertIn("胃口和体重稳定", reply)
        self.assertNotIn("体重下降", reply)
        self.assertNotIn("饮食变化", snapshot["risk_cues"])
        self.assertNotIn("躯体不适", snapshot["risk_cues"])

    def test_positive_short_sleep_answer_does_not_imply_symptoms(self):
        agent = AgentAdapter(api_key=None)
        session = "scenario-positive-short-sleep"
        first = agent.chat(
            [{"role": "user", "text": "还可以"}],
            {"mode": "interview"},
            session_id=session,
        )
        second = agent.chat(
            [
                {"role": "user", "text": "还可以"},
                {"role": "assistant", "text": first},
                {"role": "user", "text": "也不错"},
            ],
            {"mode": "interview"},
            session_id=session,
        )

        self.assertIn("睡眠还可以", first)
        self.assertIn("白天精神", first)
        self.assertNotIn("入睡困难", first)
        self.assertNotIn("半夜容易醒", first)
        self.assertNotIn("入睡困难", second)
        self.assertNotIn("最近白天精神怎么样", second)
        self.assertGreaterEqual(len(second), 5)


if __name__ == "__main__":
    unittest.main()
