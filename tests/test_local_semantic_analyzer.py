import unittest
from unittest.mock import patch

from elderly_depression.local_semantic_analyzer import (
    analyze_turn_semantics,
    parse_semantic_response,
    rerank_planner_actions,
)


class LocalSemanticAnalyzerTests(unittest.TestCase):
    def test_response_parser_filters_unknown_topics_and_cues(self):
        result = parse_semantic_response(
            """
            ```json
            {
              "topics": ["sleep", "unknown"],
              "facts": ["睡不够"],
              "negations": [],
              "temporal": "最近一周",
              "risk_cues": ["睡眠差", "不存在"],
              "missing_info": ["夜醒次数"],
              "confidence": 0.86
            }
            ```
            """,
            allowed_topics=["sleep", "interest"],
            allowed_risk_cues=["睡眠差"],
        )

        self.assertEqual(result.topics, ("sleep",))
        self.assertEqual(result.risk_cues, ("睡眠差",))
        self.assertEqual(result.temporal, "最近一周")
        self.assertEqual(result.confidence, 0.86)

    def test_low_confidence_topics_are_not_used(self):
        with (
            patch(
                "elderly_depression.local_semantic_analyzer.semantic_runtime_available",
                return_value=True,
            ),
            patch(
                "elderly_depression.local_semantic_analyzer.request_semantic_completion",
                return_value=(
                    '{"topics":["sleep"],"facts":[],"negations":[],'
                    '"temporal":"","risk_cues":[],"missing_info":[],'
                    '"confidence":0.2}'
                ),
            ),
        ):
            result = analyze_turn_semantics(
                "最近不太舒服",
                allowed_topics=["sleep"],
            )

        self.assertEqual(result.topics, ())
        self.assertEqual(result.error, "low_confidence")

    def test_invalid_json_falls_back_without_exception(self):
        with (
            patch(
                "elderly_depression.local_semantic_analyzer.semantic_runtime_available",
                return_value=True,
            ),
            patch(
                "elderly_depression.local_semantic_analyzer.request_semantic_completion",
                return_value="not json",
            ),
        ):
            result = analyze_turn_semantics(
                "睡不够",
                allowed_topics=["sleep"],
            )

        self.assertEqual(result.source, "fallback")
        self.assertTrue(result.error)

    def test_action_reranker_rejects_unlisted_action(self):
        candidates = [
            {"action_id": "sleep:duration", "goal": "持续时间"},
            {"action_id": "sleep:frequency", "goal": "出现频率"},
        ]
        with (
            patch(
                "elderly_depression.local_semantic_analyzer.semantic_runtime_available",
                return_value=True,
            ),
            patch(
                "elderly_depression.local_semantic_analyzer.request_semantic_completion",
                return_value='{"action_id":"sleep:safety","confidence":0.9}',
            ),
        ):
            action_id, source = rerank_planner_actions(
                "睡不够",
                topic="sleep",
                pending_topic="sleep",
                candidates=candidates,
            )

        self.assertEqual(action_id, "")
        self.assertEqual(source, "fallback")

    def test_action_reranker_accepts_allowed_action(self):
        candidates = [
            {"action_id": "sleep:duration", "goal": "持续时间"},
            {"action_id": "sleep:frequency", "goal": "出现频率"},
        ]
        with (
            patch(
                "elderly_depression.local_semantic_analyzer.semantic_runtime_available",
                return_value=True,
            ),
            patch(
                "elderly_depression.local_semantic_analyzer.request_semantic_completion",
                return_value='{"action_id":"sleep:frequency","confidence":0.9}',
            ),
        ):
            action_id, source = rerank_planner_actions(
                "最近总是睡不够",
                topic="sleep",
                pending_topic="sleep",
                candidates=candidates,
            )

        self.assertEqual(action_id, "sleep:frequency")
        self.assertEqual(source, "local_model")


if __name__ == "__main__":
    unittest.main()
