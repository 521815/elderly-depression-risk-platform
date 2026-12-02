import unittest
from difflib import SequenceMatcher

from backend_api.agent_adapter import AgentAdapter


class DialogueIterationV4Tests(unittest.TestCase):
    def test_unsafe_answer_is_not_misread_as_safe(self):
        agent = AgentAdapter(api_key=None)
        messages = [{"role": "user", "text": "有时候觉得活着没意思"}]
        agent.chat(messages, {"mode": "interview"}, session_id="v4-safety")
        messages.append({"role": "assistant", "text": agent._sessions["interview:v4-safety"].last_reply})
        messages.append({"role": "user", "text": "不安全，家里没人"})

        reply = agent.chat(
            messages,
            {"mode": "interview"},
            session_id="v4-safety",
        )

        self.assertIn("不安全", reply)
        self.assertIn("120", reply)
        self.assertNotIn("好，您现在安全", reply)
        self.assertNotIn("睡眠变化", reply)

    def test_mood_assessment_keeps_context_and_does_not_reask_known_impact(self):
        agent = AgentAdapter(api_key=None)
        session = "v4-mood"
        messages = [{"role": "user", "text": "最近心里很难受，总想哭"}]
        first = agent.chat(messages, {"mode": "interview"}, session_id=session)
        messages.append({"role": "assistant", "text": first})
        messages.append({"role": "user", "text": "会影响吃饭和睡觉"})
        second = agent.chat(messages, {"mode": "interview"}, session_id=session)
        messages.append({"role": "assistant", "text": second})
        messages.append({"role": "user", "text": "已经一个月了"})
        third = agent.chat(messages, {"mode": "interview"}, session_id=session)

        self.assertIn("影响", second)
        self.assertIn("持续多久", second)
        self.assertEqual(second.count("？"), 1)
        self.assertNotIn("这些情绪细节", second)
        self.assertIn("持续：一个月", third)
        self.assertIn("专业评估", third)
        self.assertEqual(third.count("？"), 1)
        self.assertNotIn("这个不舒服有没有影响走路", third)

    def test_companion_replies_follow_the_specific_topic(self):
        agent = AgentAdapter(api_key=None)
        family = agent.chat(
            [{"role": "user", "text": "孩子昨天来看我了"}],
            {"mode": "companion"},
            session_id="v4-family",
        )
        media = agent.chat(
            [{"role": "user", "text": "最近在听老歌"}],
            {"mode": "companion"},
            session_id="v4-media",
        )
        food = agent.chat(
            [{"role": "user", "text": "今天吃了饺子"}],
            {"mode": "companion"},
            session_id="v4-food",
        )

        self.assertIn("孩子", family)
        self.assertIn("一起", family)
        self.assertNotIn("谁来看过您", family)
        self.assertIn("老歌", media)
        self.assertNotIn("看什么", media)
        self.assertIn("饺子", food)
        self.assertNotIn("最近吃得还顺口吗", food)

    def test_body_discomfort_asks_one_clear_question(self):
        agent = AgentAdapter(api_key=None)
        reply = agent.chat(
            [{"role": "user", "text": "肩膀不舒服"}],
            {"mode": "interview"},
            session_id="v4-body",
        )
        self.assertIn("肩膀", reply)
        self.assertEqual(reply.count("？"), 1)
        self.assertNotIn("持续多久", reply)

    def test_repeated_negative_expression_does_not_replay_same_reply(self):
        agent = AgentAdapter(api_key=None)
        session = "v4-repeat"
        messages = [{"role": "user", "text": "今天心里很烦，什么都不想做"}]
        first = agent.chat(messages, {"mode": "companion"}, session_id=session)
        messages.append({"role": "assistant", "text": first})
        messages.append({"role": "user", "text": "还是有点烦"})
        second = agent.chat(messages, {"mode": "companion"}, session_id=session)

        ratio = SequenceMatcher(None, first, second).ratio()
        self.assertLess(ratio, 0.9)
        self.assertTrue(any(term in second for term in ["还在", "接着", "不用重复"]))
        moderate = agent.chat(
            [{"role": "user", "text": "最近心里很难受，总想哭"}],
            {"mode": "interview"},
            session_id="v4-no-stacked-ack",
        )
        self.assertFalse(
            "这种反复出现的情况" in moderate
            and "最近经常难受" in moderate
        )

    def test_negative_answers_follow_the_question_and_do_not_trigger_advice(self):
        agent = AgentAdapter(api_key=None)
        session = "v4-negative-followup"
        messages = [{"role": "user", "text": "最近心里很难受"}]
        first = agent.chat(messages, {"mode": "interview"}, session_id=session)
        messages.append({"role": "assistant", "text": first})
        messages.append({"role": "user", "text": "两天"})
        second = agent.chat(messages, {"mode": "interview"}, session_id=session)
        messages.append({"role": "assistant", "text": second})
        messages.append({"role": "user", "text": "没有"})
        third = agent.chat(messages, {"mode": "interview"}, session_id=session)
        messages.append({"role": "assistant", "text": third})
        messages.append({"role": "user", "text": "没有"})
        fourth = agent.chat(messages, {"mode": "interview"}, session_id=session)

        self.assertIn("持续两天", second)
        self.assertIn("有没有影响", second)
        self.assertIn("没有明显影响日常生活", third)
        self.assertNotIn("鼓励联系", third)
        self.assertNotIn("从十分钟", third)
        self.assertIn("没有明显的身体不适", fourth)
        self.assertNotIn("把部位、时间和诱因", fourth)
        self.assertNotIn("这些变化", fourth)


if __name__ == "__main__":
    unittest.main()
