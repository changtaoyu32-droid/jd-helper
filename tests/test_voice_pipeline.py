import json
import sys
import unittest
from pathlib import Path


SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS_DIR))

from doubao_asr_client import (  # noqa: E402
    DoubaoASRConfig,
    build_start_payload,
    extract_latest_utterance,
)
from voice_pipeline import QuestionFragmentBuffer, QuestionTurnQueue, split_question_turns  # noqa: E402


class ASRConfigurationTests(unittest.TestCase):
    def test_accuracy_features_and_hotwords_are_sent(self) -> None:
        config = DoubaoASRConfig(
            ws_url="wss://example.test/bigmodel_async",
            resource_id="test",
            api_key="test",
            end_window_ms=1800,
            hotwords=("渔业管理", "高并发"),
        )

        request = build_start_payload(config, "test-user")["request"]

        self.assertTrue(request["enable_nonstream"])
        self.assertTrue(request["enable_lid"])
        self.assertEqual(request["result_type"], "single")
        self.assertEqual(request["end_window_size"], 1800)
        context = json.loads(request["corpus"]["context"])
        self.assertEqual(context["hotwords"], [{"word": "渔业管理"}, {"word": "高并发"}])

    def test_definite_second_pass_replaces_partial_wording(self) -> None:
        partial = {"result": {"utterances": [{"text": "鱼跃管理", "definite": False}]}}
        revised = {"result": {"utterances": [{"text": "渔业管理", "definite": True}]}}

        self.assertEqual(extract_latest_utterance(partial), ("鱼跃管理", False))
        self.assertEqual(extract_latest_utterance(revised), ("渔业管理", True))


class QuestionQueueTests(unittest.TestCase):
    def test_slow_fragments_merge_until_question_is_complete(self) -> None:
        fragments = QuestionFragmentBuffer()
        self.assertIsNone(fragments.add("你对"))
        self.assertIsNone(fragments.add("企业管理"))
        self.assertEqual(fragments.add("有什么了解吗？"), "你对企业管理有什么了解吗？")

    def test_incomplete_utterance_can_flush_after_idle(self) -> None:
        fragments = QuestionFragmentBuffer()
        self.assertIsNone(fragments.add("请介绍一下你自己"))
        self.assertEqual(fragments.flush(), "请介绍一下你自己")

    def test_mid_sentence_question_word_does_not_commit_early(self) -> None:
        fragments = QuestionFragmentBuffer()
        self.assertIsNone(fragments.add("你对公司有什么"))
        self.assertEqual(fragments.add("了解吗？"), "你对公司有什么了解吗？")

    def test_second_question_waits_and_is_not_prefixed_with_first(self) -> None:
        turns = QuestionTurnQueue()
        turns.submit("你对产品服务的理解是什么")
        self.assertEqual(turns.start_next(), "你对产品服务的理解是什么")

        turns.submit("你可以接受出差吗")
        self.assertIsNone(turns.start_next())
        turns.finish_active()

        self.assertEqual(turns.start_next(), "你可以接受出差吗")

    def test_two_punctuated_questions_are_split_in_order(self) -> None:
        self.assertEqual(
            split_question_turns("你了解我们公司吗？你可以接受出差吗？"),
            ["你了解我们公司吗？", "你可以接受出差吗？"],
        )

    def test_duplicate_active_question_is_not_queued_twice(self) -> None:
        turns = QuestionTurnQueue()
        turns.submit("什么是质量工程师")
        self.assertEqual(turns.start_next(), "什么是质量工程师")
        self.assertEqual(turns.submit("什么是质量工程师？"), 0)


if __name__ == "__main__":
    unittest.main()
