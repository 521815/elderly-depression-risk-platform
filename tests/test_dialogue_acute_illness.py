import unittest

from backend_api.agent_adapter import AgentAdapter


class AcuteIllnessSleepTests(unittest.TestCase):
    def test_interview_grounds_sleep_change_in_cold(self):
        agent = AgentAdapter(api_key=None)
        reply = agent.chat(
            [{"role": "user", "text": "睡眠因为感冒了有点一般"}],
            {"mode": "interview"},
            session_id="cold-sleep-interview",
        )

        self.assertIn("感冒", reply)
        self.assertEqual(reply.count("？"), 1)
        self.assertNotIn("一周会有几次", reply)
        self.assertNotIn("固定起床时间", reply)

    def test_companion_grounds_sleep_change_in_cold(self):
        agent = AgentAdapter(api_key=None)
        reply = agent.chat(
            [{"role": "user", "text": "因为感冒，昨晚睡得一般"}],
            {"mode": "companion"},
            session_id="cold-sleep-companion",
        )

        self.assertIn("感冒", reply)
        self.assertTrue(
            any(term in reply for term in ["鼻塞", "咳嗽", "发热"])
        )
        self.assertEqual(reply.count("？"), 1)

    def test_cold_related_sleep_is_not_recorded_as_sleep_risk(self):
        agent = AgentAdapter(api_key=None)
        session = "cold-sleep-followup"
        first = agent.chat(
            [{"role": "user", "text": "睡眠因为感冒了有点一般"}],
            {"mode": "interview"},
            session_id=session,
        )
        reply = agent.chat(
            [
                {"role": "user", "text": "睡眠因为感冒了有点一般"},
                {"role": "assistant", "text": first},
                {"role": "user", "text": "主要是鼻塞和咳嗽"},
            ],
            {"mode": "interview"},
            session_id=session,
        )

        self.assertIn("鼻塞", reply)
        self.assertIn("咳嗽", reply)
        self.assertIn("就医", reply)
        self.assertEqual(reply.count("？"), 1)
        snapshot = agent.snapshot({"mode": "interview"}, session_id=session)
        self.assertNotIn("睡眠差", snapshot["risk_cues"])


if __name__ == "__main__":
    unittest.main()
