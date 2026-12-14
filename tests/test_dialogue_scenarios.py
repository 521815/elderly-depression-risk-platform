import unittest

from backend_api.agent_adapter import (
    AgentAdapter,
    _third_party_risk_relation,
    build_clinical_agenda,
)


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

    def test_sleep_not_enough_preempts_pending_interest_question(self):
        agent = AgentAdapter(api_key=None)
        session = "scenario-interest-to-sleep-short"
        context = {
            "mode": "interview",
            "age": 74,
            "gender": "female",
            "comorbidity_count": 2,
            "scale_name": "gds15",
            "scale_score": 10,
            "scale_level": "moderate",
            "focus_topic": "interest",
            "focus_label": "兴趣与愉悦感",
        }
        first = agent.chat(
            [{"role": "user", "text": "可以"}],
            context,
            session_id=session,
        )
        second = agent.chat(
            [
                {"role": "user", "text": "可以"},
                {"role": "assistant", "text": first},
                {"role": "user", "text": "睡觉睡不够"},
            ],
            context,
            session_id=session,
        )
        snapshot = agent.snapshot(context, session_id=session)

        self.assertIn("睡不够", second)
        self.assertIn("夜醒", second)
        self.assertNotIn("以前喜欢的事", second)
        self.assertNotIn("感到有些失落", second)
        self.assertEqual(snapshot["topic"], "sleep")
        self.assertIn("睡眠差", snapshot["risk_cues"])
        self.assertEqual(
            snapshot["topic_decision"]["selected_topic"],
            "sleep",
        )
        self.assertEqual(
            snapshot["topic_decision"]["source"],
            "explicit_topic",
        )
        self.assertTrue(
            snapshot["topic_decision"]["should_clear_pending"],
        )
        self.assertEqual(second.count("？"), 1)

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

    def test_relationship_conflict_gets_specific_communication_guidance(self):
        agent = AgentAdapter(api_key=None)
        text = (
            "不敢和男友直接表达自己的不满，转头就指责？"
            "我们认识五年，每次我嘴上说理解，心里却一直生气，最后因为小事爆发。"
            "前一晚吃得太杂肚子不舒服，但这不是我真正想谈的问题。"
        )
        reply = agent.chat(
            [
                {
                    "role": "user",
                    "text": text,
                }
            ],
            {"mode": "interview"},
            session_id="scenario-relationship-communication",
        )

        self.assertIn("关系", reply)
        self.assertIn("不带指责", reply)
        self.assertNotIn("肚子", reply)
        self.assertLessEqual(reply.count("？"), 1)

    def test_caregiving_transition_gets_family_specific_guidance(self):
        agent = AgentAdapter(api_key=None)
        text = (
            "爷爷奶奶带得过，如何解决女儿不适应小家庭的问题？"
            "女儿从出生起主要由老人照顾，现在接回小家庭后不愿意接受父母管教，"
            "老人也经常干预我们的安排。"
        )
        reply = agent.chat(
            [
                {
                    "role": "user",
                    "text": text,
                }
            ],
            {"mode": "interview"},
            session_id="scenario-caregiving-transition",
        )

        self.assertTrue(
            "老人照护" in reply or "隔代照护" in reply,
            reply,
        )
        self.assertIn("逐步", reply)
        self.assertNotIn("您愿意多说说孩子最近的情况吗", reply)
        self.assertLessEqual(reply.count("？"), 1)

    def test_third_party_safety_followup_does_not_repeat_verbatim(self):
        agent = AgentAdapter(api_key=None)
        session = "scenario-third-party-safety-followup"
        messages = [
            {
                "role": "user",
                "text": "孩子有自杀倾向，觉得活着没意思，怎么办？",
            }
        ]
        first = agent.chat(
            messages,
            {"mode": "interview"},
            session_id=session,
        )
        messages.append({"role": "assistant", "text": first})
        messages.append(
            {
                "role": "user",
                "text": "孩子现在有人陪着，但家里还有药和刀。",
            }
        )
        second = agent.chat(
            messages,
            {"mode": "interview"},
            session_id=session,
        )

        self.assertNotEqual(first, second)
        self.assertIn("补充", second)
        self.assertIn("24 小时", second)
        self.assertIn("120", second)
        self.assertLessEqual(second.count("？"), 1)

    def test_self_harm_detail_keeps_safety_flow_without_repeating_keyword(self):
        agent = AgentAdapter(api_key=None)
        session = "scenario-self-harm-detail-safety"
        messages = [
            {
                "role": "user",
                "text": "被父母长期辱骂，真的熬不下去了，有时候不想活了。",
            }
        ]
        first = agent.chat(
            messages,
            {"mode": "interview"},
            session_id=session,
        )
        messages.append({"role": "assistant", "text": first})
        messages.append(
            {
                "role": "user",
                "text": (
                    "每次吵完架我都一个人在房间哭到头疼，"
                    "真的想一觉睡下去算了，但家里没人能帮我。"
                ),
            }
        )
        second = agent.chat(
            messages,
            {"mode": "interview"},
            session_id=session,
        )

        self.assertIn("安全", second)
        self.assertNotIn("这段关系让您放不下", second)
        self.assertLessEqual(second.count("？"), 1)

    def test_child_meaninglessness_advice_is_not_self_help_triage(self):
        agent = AgentAdapter(api_key=None)
        reply = agent.chat(
            [
                {
                    "role": "user",
                    "text": (
                        "孩子觉得生活没劲，父母很无力，不知道怎么办？"
                        "怎么帮孩子重新找到生活里的价值？"
                    ),
                }
            ],
            {"mode": "interview"},
            session_id="scenario-child-meaninglessness",
        )

        self.assertIn("孩子", reply)
        self.assertNotIn("自身安全、身体急症", reply)
        self.assertIn("两周", reply)
        self.assertLessEqual(reply.count("？"), 1)

    def test_study_and_social_difficulty_is_not_routed_to_thyroid_reply(self):
        agent = AgentAdapter(api_key=None)
        reply = agent.chat(
            [
                {
                    "role": "user",
                    "text": (
                        "16岁女生，不敢和同学说话，学习提不起劲，"
                        "每天浑浑噩噩，想到成绩就心慌，想要具体改善办法。"
                    ),
                }
            ],
            {"mode": "interview"},
            session_id="scenario-study-social-difficulty",
        )

        self.assertNotIn("甲状腺", reply)
        self.assertNotIn("血常规", reply)
        self.assertLessEqual(reply.count("？"), 1)

    def test_maternal_conflict_is_not_self_help_triage(self):
        agent = AgentAdapter(api_key=None)
        reply = agent.chat(
            [
                {
                    "role": "user",
                    "text": (
                        "我和妈妈经常吵架，现在冷战，我想和好却又不知道怎么办，"
                        "也觉得自己太敏感。"
                    ),
                }
            ],
            {"mode": "interview"},
            session_id="scenario-maternal-conflict",
        )

        self.assertNotIn("自身安全、身体急症", reply)
        self.assertTrue("关系" in reply or "妈妈" in reply, reply)
        self.assertLessEqual(reply.count("？"), 1)

    def test_work_and_cognitive_difficulty_does_not_fall_back_to_sleep(self):
        agent = AgentAdapter(api_key=None)
        reply = agent.chat(
            [
                {
                    "role": "user",
                    "text": (
                        "我反应慢，工作上总是没有方法，多次被辞退，"
                        "不知道该怎么把工作做好，怎么办？"
                    ),
                }
            ],
            {"mode": "interview"},
            session_id="scenario-work-cognition",
        )

        self.assertIn("工作", reply)
        self.assertNotIn("入睡困难", reply)
        self.assertLessEqual(reply.count("？"), 1)

    def test_work_role_conflict_is_not_reduced_to_loneliness(self):
        agent = AgentAdapter(api_key=None)
        reply = agent.chat(
            [
                {
                    "role": "user",
                    "text": (
                        "我在家爱说爱笑，到了单位就沉默寡言、拒绝社交，"
                        "工作压力很大又不喜欢频繁换工作。"
                    ),
                }
            ],
            {"mode": "interview"},
            session_id="scenario-work-role-conflict",
        )

        self.assertIn("工作", reply)
        self.assertNotIn("遇到急事有没有能联系的人", reply)
        self.assertLessEqual(reply.count("？"), 1)

    def test_unanswered_message_gets_rumination_guidance(self):
        agent = AgentAdapter(api_key=None)
        reply = agent.chat(
            [
                {
                    "role": "user",
                    "text": (
                        "一个人不回我消息，我还总想着这件事，不能专心学习，"
                        "怎么样才能不去想？"
                    ),
                }
            ],
            {"mode": "interview"},
            session_id="scenario-message-rumination",
        )

        self.assertIn("回复", reply)
        self.assertIn("查看", reply)
        self.assertNotIn("入睡困难", reply)
        self.assertLessEqual(reply.count("？"), 1)

    def test_partner_jealousy_is_not_routed_to_sleep_or_body(self):
        agent = AgentAdapter(api_key=None)
        reply = agent.chat(
            [
                {
                    "role": "user",
                    "text": (
                        "我怀疑男朋友在关注别人，总观察他有没有看那个女生，"
                        "不知道是不是我太敏感，做过几次梦，整个人都受影响。"
                    ),
                }
            ],
            {"mode": "interview"},
            session_id="scenario-partner-jealousy",
        )

        self.assertNotIn("入睡困难", reply)
        self.assertNotIn("身体不舒服", reply)
        self.assertLessEqual(reply.count("？"), 1)

    def test_partner_betrayal_gets_boundary_and_safety_guidance(self):
        agent = AgentAdapter(api_key=None)
        reply = agent.chat(
            [
                {
                    "role": "user",
                    "text": (
                        "男友突然告诉我他已经结婚生子，我们交往时他一直隐瞒，"
                        "现在还说最爱我、想继续联系，我很痛苦又忍不住回复。"
                    ),
                }
            ],
            {"mode": "interview"},
            session_id="scenario-partner-betrayal",
        )

        self.assertIn("边界", reply)
        self.assertIn("信任", reply)
        self.assertNotIn("十分钟能完成", reply)
        self.assertLessEqual(reply.count("？"), 1)

    def test_work_cognitive_detail_does_not_repeat_first_turn(self):
        agent = AgentAdapter(api_key=None)
        session = "scenario-work-cognitive-detail"
        messages = [
            {
                "role": "user",
                "text": "我反应慢，工作上总没有方法，多次被辞退，怎么办？",
            }
        ]
        first = agent.chat(
            messages,
            {"mode": "interview"},
            session_id=session,
        )
        messages.append({"role": "assistant", "text": first})
        messages.append(
            {
                "role": "user",
                "text": (
                    "这种反应慢从学生时期就有，21岁诊断双相障碍后注意力更差，"
                    "工作中经常听不懂要求。"
                ),
            }
        )
        followup = agent.chat(
            messages,
            {"mode": "interview"},
            session_id=session,
        )

        self.assertNotEqual(first, followup)
        self.assertIn("学生时期", followup)
        self.assertLessEqual(followup.count("？"), 1)

    def test_unanswered_message_detail_does_not_repeat_first_turn(self):
        agent = AgentAdapter(api_key=None)
        session = "scenario-message-detail"
        messages = [
            {
                "role": "user",
                "text": "朋友不回消息，我还总想着，不能专心学习，怎么办？",
            }
        ]
        first = agent.chat(
            messages,
            {"mode": "interview"},
            session_id=session,
        )
        messages.append({"role": "assistant", "text": first})
        messages.append(
            {
                "role": "user",
                "text": "我越压着自己别想，就越会反复查看手机，特别影响学习。",
            }
        )
        followup = agent.chat(
            messages,
            {"mode": "interview"},
            session_id=session,
        )

        self.assertNotEqual(first, followup)
        self.assertIn("十五分钟", followup)
        self.assertLessEqual(followup.count("？"), 1)

    def test_child_meaninglessness_detail_gets_new_specific_response(self):
        for mode in ["interview", "companion"]:
            with self.subTest(mode=mode):
                agent = AgentAdapter(api_key=None)
                session = f"scenario-child-detail-{mode}"
                messages = [
                    {
                        "role": "user",
                        "text": "孩子觉得生活没劲，很无力，该怎么解决？",
                    }
                ]
                first = agent.chat(
                    messages,
                    {"mode": mode},
                    session_id=session,
                )
                messages.append({"role": "assistant", "text": first})
                messages.append(
                    {
                        "role": "user",
                        "text": (
                            "11岁的孩子原来喜欢玩游戏和买东西，"
                            "现在新鲜感过去了，消费却越来越高，父母不知道怎么坚持规则。"
                        ),
                    }
                )
                followup = agent.chat(
                    messages,
                    {"mode": mode},
                    session_id=session,
                )

                self.assertNotEqual(first, followup)
                self.assertTrue(
                    "消费" in followup or "每周" in followup,
                    followup,
                )
                self.assertLessEqual(followup.count("？"), 1)

    def test_vague_followup_does_not_repeat_the_same_question(self):
        agent = AgentAdapter(api_key=None)
        session = "scenario-vague-general-followup"
        messages = [
            {
                "role": "user",
                "text": "努力不让自己紧张恐惧，为什么这么敏感？",
            }
        ]
        first = agent.chat(
            messages,
            {"mode": "interview"},
            session_id=session,
        )
        messages.append({"role": "assistant", "text": first})
        messages.append(
            {
                "role": "user",
                "text": "我还是有点说不清，你先陪我把最要紧的一点理一理。",
            }
        )
        followup = agent.chat(
            messages,
            {"mode": "interview"},
            session_id=session,
        )

        self.assertNotEqual(first, followup)
        self.assertIn("不用急着", followup)
        self.assertLessEqual(followup.count("？"), 1)

    def test_repeated_general_question_gets_clarification_not_shutdown(self):
        agent = AgentAdapter(api_key=None)
        session = "scenario-repeated-general"
        question = "为什么害怕被看见、担心吃亏，最后会变成自我封闭？"
        messages = [{"role": "user", "text": question}]
        agent.chat(messages, {"mode": "interview"}, session_id=session)
        messages.append(
            {
                "role": "assistant",
                "text": "听起来您对这个问题很在意。",
            }
        )
        messages.append(
            {
                "role": "user",
                "text": "为什么害怕被看见、担心吃亏，最后会变成自我封闭呢？",
            }
        )
        reply = agent.chat(
            messages,
            {"mode": "interview"},
            session_id=session,
        )

        self.assertIn("明白", reply)
        self.assertNotIn("不用重新回答", reply)
        self.assertLessEqual(reply.count("？"), 1)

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

    def test_near_fall_is_not_treated_as_completed_fall(self):
        agent = AgentAdapter(api_key=None)
        reply = agent.chat(
            [{"role": "user", "text": "最近走路有点不稳，前几天差点摔倒"}],
            {"mode": "interview"},
            session_id="scenario-near-fall",
        )

        self.assertIn("不等同于已经摔伤", reply)
        self.assertIn("最近有没有真的摔倒过", reply)
        self.assertNotIn("现在有没有明显疼痛", reply)

    def test_living_alone_with_anhedonia_checks_both_mood_and_support(self):
        for index, phrase in enumerate(
            ["什么都不想干", "什么都不想做"]
        ):
            with self.subTest(phrase=phrase):
                session = f"scenario-live-alone-anhedonia-{index}"
                agent = AgentAdapter(api_key=None)
                reply = agent.chat(
                    [{"role": "user", "text": f"我一个人住，最近{phrase}"}],
                    {"mode": "interview"},
                    session_id=session,
                )
                snapshot = agent.snapshot(
                    {"mode": "interview"},
                    session_id=session,
                )

                self.assertIn("独居", reply)
                self.assertIn("想做事", reply)
                self.assertIn("持续多久", reply)
                self.assertIn("社交孤立", snapshot["risk_cues"])
                self.assertIn("兴趣减退", snapshot["risk_cues"])
                self.assertEqual(reply.count("？"), 1)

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

    def test_recurrent_late_sleep_ends_with_a_next_step_question(self):
        agent = AgentAdapter(api_key=None)
        session = "scenario-recurrent-late-sleep-guidance"

        reply = agent.chat(
            [
                {
                    "role": "user",
                    "text": "最近我想调整作息但是总是睡不着得比较晚才能睡着",
                }
            ],
            {"mode": "interview"},
            session_id=session,
        )

        self.assertIn("晚睡晚起", reply)
        self.assertIn("几点起床", reply)
        self.assertEqual(reply.count("？"), 1)
        self.assertEqual(
            agent.snapshot(
                {"mode": "interview"},
                session_id=session,
            )["topic"],
            "sleep",
        )

    def test_explicit_sleep_overrides_general_psychological_continuation(self):
        agent = AgentAdapter(api_key=None)
        session = "scenario-general-to-sleep-switch"
        state = agent._session(session, {"mode": "interview"})
        state.turn_count = 2
        state.last_route = "general_psychological_question"
        state.previous_focus_text = "最近心里总是不踏实，这件事让我有压力"
        state.current_topic = "interest"
        state.last_reply = (
            "听起来您不是随便问问，这件事背后应该有真实的压力和困扰。"
            "这件事目前最影响您的是情绪、关系，还是日常状态？"
        )

        reply = agent.chat(
            [
                {
                    "role": "user",
                    "text": "最近心里总是不踏实，这件事让我有压力",
                },
                {"role": "assistant", "text": state.last_reply},
                {
                    "role": "user",
                    "text": "影响不大，主要就是晚上睡得晚",
                },
            ],
            {"mode": "interview"},
            session_id=session,
        )

        self.assertIn("几点睡", reply)
        self.assertNotIn("喜欢的事", reply)
        self.assertEqual(
            agent.snapshot(
                {"mode": "interview"},
                session_id=session,
            )["topic"],
            "sleep",
        )

    def test_clinical_agenda_prioritizes_profile_risks(self):
        agenda = build_clinical_agenda(
            {
                "age": 82,
                "married": False,
                "comorbidity_count": 4,
                "sleep_quality": 4,
                "self_rated_health": 4,
                "scale_level": "moderate",
                "focus_topic": "mood",
            }
        )

        self.assertEqual(agenda[0], "mood")
        self.assertEqual(agenda[1], "interest")
        self.assertLess(agenda.index("interest"), agenda.index("sleep"))
        self.assertLess(agenda.index("sleep"), agenda.index("somatic"))
        self.assertLess(agenda.index("social"), agenda.index("cognition"))

    def test_switch_topic_advances_agenda_and_records_skip(self):
        agent = AgentAdapter(api_key=None)
        session = "scenario-switch-topic-agenda"

        reply = agent.chat(
            [{"role": "user", "text": "我想换个话题。"}],
            {"mode": "interview", "focus_topic": "mood"},
            session_id=session,
        )
        snapshot = agent.snapshot(
            {"mode": "interview", "focus_topic": "mood"},
            session_id=session,
        )

        self.assertIn("换个方向", reply)
        self.assertIn("mood", snapshot["skipped_topics"])
        self.assertNotEqual(snapshot["topic"], "mood")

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
