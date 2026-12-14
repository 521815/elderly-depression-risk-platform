import unittest
from unittest.mock import patch

from backend_api.agent_adapter import AgentAdapter
from elderly_depression.dialogue_understanding import analyze_utterance
from elderly_depression.local_semantic_analyzer import TurnSemantics


class SemanticPlannerIntegrationTests(unittest.TestCase):
    def test_ambiguous_turn_uses_semantic_topic_and_reranked_plan(self):
        agent = AgentAdapter(
            api_key=None,
            enable_local_semantics=True,
            enable_local_action_rerank=True,
        )
        context = {"mode": "interview"}
        semantics = TurnSemantics(
            topics=("sleep",),
            facts=("最近状态不对",),
            temporal="最近",
            risk_cues=("睡眠差",),
            missing_info=("frequency",),
            confidence=0.82,
            source="local_model",
        )
        with (
            patch(
                "backend_api.agent_adapter.analyze_turn_semantics",
                return_value=semantics,
            ),
            patch(
                "backend_api.agent_adapter.rerank_planner_actions",
                return_value=("sleep:frequency", "local_model"),
            ),
        ):
            agent.chat(
                [{"role": "user", "text": "最近状态不太对，帮我理一理"}],
                context,
                session_id="semantic-plan-integration",
            )

        snapshot = agent.snapshot(
            context,
            session_id="semantic-plan-integration",
        )
        self.assertEqual(snapshot["topic"], "sleep")
        self.assertEqual(snapshot["semantic_analysis"]["source"], "local_model")
        self.assertEqual(snapshot["clinical_plan"]["source"], "local_model")
        self.assertEqual(
            snapshot["clinical_plan"]["selected"]["action_id"],
            "sleep:frequency",
        )

    def test_explicit_topic_skips_semantic_model(self):
        agent = AgentAdapter(
            api_key=None,
            enable_local_semantics=True,
            enable_local_action_rerank=True,
        )
        context = {"mode": "interview"}
        with patch(
            "backend_api.agent_adapter.analyze_turn_semantics",
            side_effect=AssertionError("local semantic model should not run"),
        ):
            agent.chat(
                [{"role": "user", "text": "最近睡觉睡不够"}],
                context,
                session_id="explicit-topic-skips-semantics",
            )

        snapshot = agent.snapshot(
            context,
            session_id="explicit-topic-skips-semantics",
        )
        self.assertEqual(snapshot["topic"], "sleep")
        self.assertEqual(
            snapshot["semantic_analysis"]["source"],
            "rules",
        )
        self.assertEqual(
            snapshot["topic_decision"]["source"],
            "explicit_topic",
        )

    def test_positive_topic_expression_skips_semantic_model(self):
        agent = AgentAdapter(
            api_key=None,
            enable_local_semantics=True,
            enable_local_action_rerank=False,
        )
        context = {"mode": "interview"}
        with patch(
            "backend_api.agent_adapter.analyze_turn_semantics",
            side_effect=AssertionError("positive expression should not call model"),
        ):
            agent.chat(
                [{"role": "user", "text": "最近睡得还行，白天也有精神"}],
                context,
                session_id="positive-skips-semantics",
            )

        snapshot = agent.snapshot(
            context,
            session_id="positive-skips-semantics",
        )
        self.assertEqual(snapshot["semantic_analysis"]["source"], "rules")
        self.assertNotIn("情绪低落", snapshot["risk_cues"])

    def test_model_risk_cues_require_lexical_support(self):
        agent = AgentAdapter(
            api_key=None,
            enable_local_semantics=True,
            enable_local_action_rerank=False,
        )
        state = agent._session("semantic-cue-filter", {"mode": "interview"})
        text = "最近整个人的状态都说不上来，不知道怎么回事"
        analysis = analyze_utterance(text)
        semantics = TurnSemantics(
            topics=("sleep",),
            risk_cues=("睡眠差",),
            confidence=0.9,
            source="local_model",
        )
        with patch(
            "backend_api.agent_adapter.analyze_turn_semantics",
            return_value=semantics,
        ):
            result = agent._analyze_turn_semantics(
                state,
                text,
                analysis,
                mentioned=[],
                professional="",
            )

        self.assertEqual(result.topics, ("sleep",))
        self.assertEqual(result.risk_cues, ())
        self.assertNotIn("睡眠差", state.risk_cues)


if __name__ == "__main__":
    unittest.main()
