import unittest

from backend_api.agent_adapter import AgentAdapter


class QuestionSlotAlignmentTests(unittest.TestCase):
    def _start_sleep_dialogue(self, session: str) -> tuple[AgentAdapter, list[dict]]:
        agent = AgentAdapter(api_key=None)
        messages = [
            {"role": "user", "text": "最近想早睡但总是比较晚才睡着"}
        ]
        first = agent.chat(
            messages,
            {"mode": "interview"},
            session_id=session,
        )
        messages.append({"role": "assistant", "text": first})
        self.assertIn("几点起床", first)
        self.assertEqual(
            agent._session(session, {"mode": "interview"}).pending_slot,
            "sleep_wake_time",
        )
        return agent, messages

    def test_different_wake_time_short_answers_advance_normally(self):
        for index, (answer, expected) in enumerate(
            [
                ("一般十点左右", "10点"),
                ("早上七点", "7点"),
                ("我大概八点起", "8点"),
            ]
        ):
            with self.subTest(answer=answer):
                agent, messages = self._start_sleep_dialogue(
                    f"wake-alignment-{index}"
                )
                messages.append({"role": "user", "text": answer})
                reply = agent.chat(
                    messages,
                    {"mode": "interview"},
                    session_id=f"wake-alignment-{index}",
                )

                self.assertIn(expected, reply)
                self.assertIn("几点上床", reply)
                self.assertNotIn("前面已经问过", reply)
                self.assertEqual(reply.count("？"), 1)

    def test_bedtime_answer_continues_to_sleep_quality(self):
        agent, messages = self._start_sleep_dialogue("bedtime-alignment")
        messages.append({"role": "user", "text": "一般十点左右"})
        wake_reply = agent.chat(
            messages,
            {"mode": "interview"},
            session_id="bedtime-alignment",
        )
        messages.append({"role": "assistant", "text": wake_reply})
        messages.append({"role": "user", "text": "大概凌晨一点"})
        reply = agent.chat(
            messages,
            {"mode": "interview"},
            session_id="bedtime-alignment",
        )

        self.assertIn("1点上床", reply)
        self.assertIn("夜里会醒吗", reply)
        self.assertNotIn("前面已经问过", reply)
        self.assertEqual(reply.count("？"), 1)


if __name__ == "__main__":
    unittest.main()
