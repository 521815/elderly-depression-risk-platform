import unittest

from backend_api.agent_adapter import AgentAdapter, _third_party_risk_relation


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

    def test_positive_answer_to_daytime_question_does_not_restart_sleep(self):
        agent = AgentAdapter(api_key=None)
        session = "scenario-positive-daytime-answer"
        state = agent._session(session, {"mode": "interview"})
        state.current_topic = "sleep"
        state.pending_topic = "sleep"
        state.pending_slot = "core_sleep"
        state.addressed_issues.add("sleep_positive")
        state.last_reply = (
            "听起来还不错。睡眠稳一些，白天也更有精神。"
            "最近白天精神怎么样？"
        )

        reply = agent.chat(
            [{"role": "user", "text": "精神还可以"}],
            {"mode": "interview"},
            session_id=session,
        )

        self.assertIn("睡眠没有明显困扰", reply)
        self.assertIn("以前喜欢做的事", reply)
        self.assertNotIn("白天精神怎么样", reply)
        self.assertIn(
            "sleep",
            agent.snapshot(
                {"mode": "interview"},
                session_id=session,
            )["covered_topics"],
        )

    def test_compound_sleep_and_daytime_positive_skips_redundant_followup(self):
        cases = [
            "睡的不错，精神也还可以",
            "睡得不错，精神也还可以",
            "睡得很好，白天精神还可以",
        ]
        for index, text in enumerate(cases):
            with self.subTest(text=text):
                agent = AgentAdapter(api_key=None)
                session = f"scenario-compound-sleep-positive-{index}"

                reply = agent.chat(
                    [{"role": "user", "text": text}],
                    {"mode": "interview"},
                    session_id=session,
                )

                self.assertIn("睡眠和白天精神都还可以", reply)
                self.assertNotIn("白天精神怎么样", reply)
                self.assertIn(
                    "sleep",
                    agent.snapshot(
                        {"mode": "interview"},
                        session_id=session,
                    )["covered_topics"],
                )

    def test_positive_short_answers_follow_each_current_question(self):
        cases = [
            ("mood", "最近情绪有没有持续低落或难受？", "情绪没有明显低落"),
            ("interest", "以前喜欢做的事，现在还有兴趣吗？", "兴趣还在"),
            ("somatic", "最近身体上有持续疼痛或乏力吗？", "没有明显身体不适"),
            ("cognition", "最近记事情和注意力有没有明显变化？", "记性和注意力还可以"),
            ("social", "最近一周有没有和熟悉的人见面？", "社交状态还可以"),
            (
                "negative_cognition",
                "最近有没有觉得自己成了负担或生活没盼头？",
                "没有明显无望或自责",
            ),
        ]
        for topic, question, acknowledgement in cases:
            with self.subTest(topic=topic):
                agent = AgentAdapter(api_key=None)
                session = f"scenario-positive-{topic}"
                state = agent._session(session, {"mode": "interview"})
                state.current_topic = topic
                state.pending_topic = topic
                state.pending_slot = f"core_{topic}"
                state.last_reply = question

                reply = agent.chat(
                    [{"role": "user", "text": "还可以"}],
                    {"mode": "interview"},
                    session_id=session,
                )

                self.assertIn(acknowledgement, reply)
                self.assertNotIn(question, reply)
                self.assertIn(
                    topic,
                    agent.snapshot(
                        {"mode": "interview"},
                        session_id=session,
                    )["covered_topics"],
                )

    def test_consecutive_negative_answers_stop_topic_loop(self):
        agent = AgentAdapter(api_key=None)
        session = "scenario-negative-loop"
        state = agent._session(session, {"mode": "interview"})
        state.covered.update({"sleep", "interest"})
        state.current_topic = "negative_cognition"
        state.pending_topic = "negative_cognition"
        state.pending_slot = "core_negative_cognition"
        state.last_reply = "会不会觉得自己成了负担，或者生活没盼头？"
        first = agent.chat(
            [{"role": "user", "text": "不会"}],
            {"mode": "interview"},
            session_id=session,
        )
        second = agent.chat(
            [
                {"role": "user", "text": "不会"},
                {"role": "assistant", "text": first},
                {"role": "user", "text": "没有"},
            ],
            {"mode": "interview"},
            session_id=session,
        )

        self.assertIn("情绪", first)
        self.assertIn("不一项项继续追问", second)
        self.assertIn("先休息", second)
        self.assertNotIn("熟悉的人见面", second)
        self.assertEqual(second.count("？"), 1)

    def test_positive_phrase_with_topic_word_is_not_symptom(self):
        agent = AgentAdapter(api_key=None)
        session = "scenario-positive-mood-phrase"
        state = agent._session(session, {"mode": "interview"})
        state.current_topic = "mood"
        state.pending_topic = "mood"
        state.pending_slot = "core_mood"
        state.last_reply = "最近情绪有没有持续低落或难受？"

        reply = agent.chat(
            [{"role": "user", "text": "心情还可以"}],
            {"mode": "interview"},
            session_id=session,
        )

        self.assertIn("情绪没有明显低落", reply)
        self.assertNotIn("持续多久", reply)
        self.assertNotIn("影响吃饭", reply)
        self.assertIn(
            "mood",
            agent.snapshot(
                {"mode": "interview"},
                session_id=session,
            )["covered_topics"],
        )

    def test_resume_after_screening_complete_does_not_restart_mood(self):
        agent = AgentAdapter(api_key=None)
        session = "scenario-post-screening-resume"
        state = agent._session(session, {"mode": "interview"})
        state.covered.update(
            {
                "sleep",
                "interest",
                "mood",
                "somatic",
                "cognition",
                "social",
                "negative_cognition",
            }
        )
        state.current_topic = "negative_cognition"
        state.pending_topic = "negative_cognition"
        state.pending_slot = "generic_followup_negative_cognition"

        reply = agent.chat(
            [{"role": "user", "text": "继续聊身体和心情"}],
            {"mode": "interview"},
            session_id=session,
        )

        self.assertIn("不会重新逐项问", reply)
        self.assertNotIn("持续低落", reply)
        self.assertNotIn("出现多久", reply)
        self.assertIsNone(state.pending_slot)
        self.assertIsNone(state.pending_topic)

    def test_repeated_user_message_does_not_switch_to_unrelated_topic(self):
        agent = AgentAdapter(api_key=None)
        session = "scenario-repeated-loneliness"
        text = "有时候会孤单，大部分时间还好"
        first = agent.chat(
            [{"role": "user", "text": text}],
            {"mode": "interview"},
            session_id=session,
        )
        second = agent.chat(
            [
                {"role": "user", "text": text},
                {"role": "assistant", "text": first},
                {"role": "user", "text": text},
            ],
            {"mode": "interview"},
            session_id=session,
        )

        self.assertIn("不用重新回答", second)
        self.assertNotIn("入睡困难", second)
        self.assertNotIn("生活没盼头", second)
        self.assertNotIn("成了一种负担", second)

    def test_generic_followup_clears_pending_state_at_closure(self):
        agent = AgentAdapter(api_key=None)
        session = "scenario-generic-closure"
        state = agent._session(session, {"mode": "interview"})
        state.covered.update(
            {
                "sleep",
                "interest",
                "mood",
                "somatic",
                "cognition",
                "social",
                "negative_cognition",
            }
        )
        state.current_topic = "negative_cognition"
        state.pending_topic = "negative_cognition"
        state.pending_slot = "generic_followup_negative_cognition"
        state.last_reply = "这种想法最近大概多久出现一次？"

        reply = agent.chat(
            [{"role": "user", "text": "没有"}],
            {"mode": "interview"},
            session_id=session,
        )

        self.assertIn("不再重复逐项追问", reply)
        self.assertEqual(reply.count("这些基础问题"), 1)
        self.assertIsNone(state.pending_slot)
        self.assertIsNone(state.pending_topic)

    def test_third_party_crisis_does_not_ask_about_user_safety(self):
        agent = AgentAdapter(api_key=None)
        for mode in ("interview", "companion"):
            with self.subTest(mode=mode):
                reply = agent.chat(
                    [
                        {
                            "role": "user",
                            "text": "孩子有自杀倾向，觉得活着没意思，怎么办？",
                        }
                    ],
                    {"mode": mode},
                    session_id=f"scenario-third-party-crisis-{mode}",
                )
                snapshot = agent.snapshot(
                    {"mode": mode},
                    session_id=f"scenario-third-party-crisis-{mode}",
                )

                self.assertIn("孩子", reply)
                self.assertIn("孩子现在安全吗", reply)
                self.assertNotIn("您现在安全吗", reply)
                self.assertNotIn("自杀意念", snapshot["risk_cues"])
                self.assertFalse(snapshot["safety_alert"])
                self.assertEqual(reply.count("？"), 1)

    def test_third_party_risk_requires_same_clause(self):
        self.assertEqual(
            _third_party_risk_relation(
                "我今年14岁。父母经常吵架，有时候我会想到自杀。"
            ),
            "",
        )
        self.assertEqual(
            _third_party_risk_relation("孩子有自杀倾向，我不知道怎么办。"),
            "孩子",
        )

    def test_general_psychological_questions_are_not_routed_to_screening(self):
        cases = [
            ("为什么家长老说别人家的孩子比我好？", ["比较", "委屈"], "睡眠"),
            (
                "男方是领导，女方不想暧昧，男人这种表现是什么心理？",
                ["关系", "边界", "期待"],
                "入睡困难",
            ),
            (
                "怎样去理解对待不同朋友的不同态度？",
                ["朋友", "关系", "相处"],
                "熟悉的人见面",
            ),
            (
                "女生，没有暗恋过男生，如何确定自己是无性恋？",
                ["自我认同", "亲密需求", "吸引", "身份"],
                "入睡困难",
            ),
        ]
        for index, (text, expected, forbidden) in enumerate(cases):
            with self.subTest(index=index):
                agent = AgentAdapter(api_key=None)
                reply = agent.chat(
                    [{"role": "user", "text": text}],
                    {"mode": "companion"},
                    session_id=f"scenario-general-question-{index}",
                )
                self.assertTrue(
                    any(phrase in reply for phrase in expected),
                    reply,
                )
                self.assertNotIn(forbidden, reply)
                self.assertEqual(reply.count("？"), 1)


if __name__ == "__main__":
    unittest.main()
