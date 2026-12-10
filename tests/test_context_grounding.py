import unittest

from backend_api.agent_adapter import AgentAdapter


class ContextGroundingTests(unittest.TestCase):
    def test_long_detail_gets_a_specific_acknowledgement(self):
        agent = AgentAdapter(api_key=None)
        state = agent._session("grounding-relationship", {"mode": "interview"})
        state.last_user_text = (
            "我和舍友因为值日吵了很多次，现在大家互相避开，"
            "回宿舍也觉得尴尬，晚上想到这些就睡不好。"
        )

        reply = agent._commit_reply(
            state,
            "这种反复出现的情况会消耗不少精力。最近这种感受持续多久了？",
            "interview",
        )

        self.assertIn("这段相处", reply)
        self.assertIn("持续多久", reply)

    def test_existing_acknowledgement_is_not_duplicated(self):
        agent = AgentAdapter(api_key=None)
        state = agent._session("grounding-existing", {"mode": "interview"})
        state.last_user_text = (
            "最近工作里总是听不懂要求，注意力也不集中，"
            "已经影响到完成任务，我因此很受挫。"
        )
        original = "听到这些工作上的受挫后，我想先了解最卡住的是哪一步？"

        reply = agent._commit_reply(state, original, "interview")

        self.assertEqual(reply, original)
        self.assertEqual(reply.count("听到"), 1)


if __name__ == "__main__":
    unittest.main()
