"""Offline tests for the shared Search-R1 ranking protocol."""

import importlib.util
import inspect
import sys
import unittest
from dataclasses import FrozenInstanceError
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from search_r1 import (
    MODEL_ID,
    MODEL_REVISION,
    AgentConfig,
    BM25Retriever,
    GenerationResult,
    ScriptedBackend,
    TransformersBackend,
    format_prompt,
    parse_first_action,
    rrf_fuse,
    run_search_agent,
)


class TinyRetriever:
    def __init__(self, rankings, corpus=None):
        self.rankings = rankings
        self.corpus = corpus or {}
        self.calls = []

    def search(self, text, depth):
        self.calls.append((text, depth))
        return dict(list(self.rankings[text].items())[:depth])


class RecordingBackend(ScriptedBackend):
    def __init__(self, responses):
        super().__init__(responses)
        self.prompts = []
        self.prefixes = []

    def prepare_prompt(self, prompt):
        self.prompts.append(prompt)
        return super().prepare_prompt(prompt)

    def generate(self, prompt, assistant_prefix, **options):
        self.prefixes.append(assistant_prefix)
        return super().generate(prompt, assistant_prefix, **options)


class ProtocolTests(unittest.TestCase):
    def test_search_then_answer_fuses_original_and_subquery(self):
        retriever = TinyRetriever(
            {"original": {"d1": 9.0, "d2": 8.0}, "expanded": {"d2": 7.0, "d3": 6.0}}
        )
        backend = ScriptedBackend(
            ["<think>x</think><search>expanded</search>", "<think>y</think><answer>done</answer>"]
        )
        result = run_search_agent(
            "original",
            retriever,
            backend,
            AgentConfig(action_budget=4, retrieval_depth=3, fusion_depth=3, rrf_k=60),
        )
        self.assertEqual(list(result.ranking), ["d2", "d1", "d3"])
        self.assertEqual([event.action for event in result.events], ["search", "answer"])
        self.assertEqual(result.answer, "done")
        self.assertEqual(result.stop_reason, "answer")

    def test_parse_first_complete_supported_tag(self):
        cases = [
            ("<think>x</think><search> an\nidea </search><answer>second</answer>", ("search", "an\nidea")),
            ("<search>incomplete<answer> first </answer>", ("answer", "first")),
            ("<answer>first</answer><search>later</search>", ("answer", "first")),
            ("<think>only thinking</think><search>truncated", (None, "")),
        ]
        for text, expected in cases:
            with self.subTest(text=text):
                self.assertEqual(parse_first_action(text), expected)

    def test_invalid_and_truncated_actions_consume_budget(self):
        retriever = TinyRetriever({"original": {"d1": 4.5}})
        backend = ScriptedBackend([
            "untagged content",
            GenerationResult("<search>incomplete", "max_new_tokens", token_count=12),
            "<search>outside the budget</search>",
        ])
        result = run_search_agent("original", retriever, backend, AgentConfig(action_budget=2))
        self.assertEqual([event.status for event in result.events], ["invalid", "truncated"])
        self.assertEqual([event.step for event in result.events], [1, 2])
        self.assertEqual(result.events[-1].generation.token_count, 12)
        self.assertEqual(result.stop_reason, "action_budget_exhausted")
        self.assertEqual(retriever.calls, [("original", 101)])

    def test_timeout_is_recorded_and_ends_generation(self):
        retriever = TinyRetriever({"original": {"d1": 4.5}})
        backend = RecordingBackend([
            GenerationResult("partial thought", "timeout", token_count=3, latency_ms=10.0),
            "<search>unreachable</search>",
        ])
        result = run_search_agent("original", retriever, backend, AgentConfig())
        self.assertEqual([event.status for event in result.events], ["timeout"])
        self.assertEqual(result.stop_reason, "timeout")
        self.assertEqual(backend.prefixes, [""])
        self.assertEqual(dict(result.ranking), {"d1": 4.5})

    def test_blank_duplicate_and_original_searches_do_not_retrieve_again(self):
        retriever = TinyRetriever({
            "original": {"d1": 3.0, "d2": 2.0},
            "new query": {"d2": 7.0},
        })
        backend = ScriptedBackend([
            "<search>   </search>",
            "<search> original </search>",
            "<search>new query</search>",
            "<search> new   query </search>",
        ])
        result = run_search_agent("original", retriever, backend, AgentConfig())
        self.assertEqual(retriever.calls, [("original", 101), ("new query", 101)])
        self.assertEqual([event.status for event in result.events], ["blank", "duplicate", "ok", "duplicate"])
        self.assertEqual(result.ranking["d2"], 1 / 62 + 1 / 61)

    def test_without_unique_valid_search_keeps_original_order_and_scores(self):
        original = {"d2": -0.0, "d1": 0.0, "d3": -0.564321}
        retriever = TinyRetriever({"original": original})
        backend = ScriptedBackend([
            "<search>original</search>", "<search> </search>", "<answer>done</answer>",
        ])
        result = run_search_agent("original", retriever, backend, AgentConfig(fusion_depth=1))
        self.assertEqual(
            [(docid, score.hex()) for docid, score in result.ranking.items()],
            [(docid, score.hex()) for docid, score in original.items()],
        )

    def test_last_budgeted_search_contributes_to_ranking(self):
        retriever = TinyRetriever({"original": {"d1": 4.0}, "expanded": {"d2": 3.0}})
        backend = ScriptedBackend(["<search>expanded</search>", "<answer>unreachable</answer>"])
        result = run_search_agent("original", retriever, backend, AgentConfig(action_budget=1))
        self.assertEqual(list(result.ranking), ["d1", "d2"])
        self.assertEqual([event.action for event in result.events], ["search"])
        self.assertEqual(result.stop_reason, "action_budget_exhausted")
        self.assertIsNone(result.answer)

    def test_official_observations_show_only_three_ranked_documents(self):
        retriever = TinyRetriever(
            {
                "original": {},
                "first": {"a": 4.0, "b": 3.0, "c": 2.0, "d": 1.0},
                "second": {"b": 2.0},
            },
            {
                "a": {"title": "Alpha", "text": "Line one\nLine two"},
                "b": {"title": "Beta", "text": "Second"},
                "c": {"title": "", "text": "Third"},
                "d": {"title": "Hidden", "text": "Fourth"},
            },
        )
        backend = RecordingBackend([
            "<think>Look</think><search>first</search>ignored",
            "<search>second</search>",
            "<answer>done</answer>",
        ])
        result = run_search_agent("original", retriever, backend, AgentConfig())
        first = "<information>Doc 1(Title: Alpha) Line one\nLine two\nDoc 2(Title: Beta) Second\nDoc 3(Title: ) Third\n</information>"
        second = "<information>Doc 1(Title: Beta) Second\n</information>"
        self.assertEqual(result.events[0].observation, first)
        self.assertEqual(result.events[0].document_ids, ("a", "b", "c"))
        self.assertEqual(backend.prompts, [format_prompt("original")])
        prefix = "\n\n<think>Look</think><search>first</search>" + first + "\n\n"
        self.assertEqual(backend.prefixes, [
            "",
            prefix,
            prefix + "\n\n<search>second</search>" + second + "\n\n",
        ])
        self.assertIn("d", result.ranking)

    def test_prompt_matches_the_official_inference_instruction(self):
        self.assertEqual(
            format_prompt("  What happened  "),
            "Answer the given question. "
            "You must conduct reasoning inside <think> and </think> first every time you get new information. "
            "After reasoning, if you find you lack some knowledge, you can call a search engine by <search> query </search> "
            "and it will return the top searched results between <information> and </information>. "
            "You can search as many times as your want. "
            "If you find no further external knowledge needed, you can directly provide the answer inside <answer> and </answer>, "
            "without detailed illustrations. For example, <answer> Beijing </answer>. Question: What happened?\n",
        )

    def test_rrf_uses_rank_and_preserves_first_seen_order_for_ties(self):
        ranking = rrf_fuse(
            [{"b": 42.0, "c": -4.0, "a": 42.0}, {"a": 0.0, "new": 1000.0}],
            rrf_k=60,
        )
        self.assertEqual(list(ranking), ["a", "b", "new", "c"])
        self.assertEqual(list(ranking.values()), [2 / 62, 1 / 61, 1 / 61, 1 / 63])

    def test_default_fusion_retains_101_candidates(self):
        original = {f"d{i}": float(102 - i) for i in range(102)}
        retriever = TinyRetriever({"original": original, "expanded": {"new": 1.0}})
        backend = ScriptedBackend(["<search>expanded</search>", "<answer>done</answer>"])
        result = run_search_agent("original", retriever, backend, AgentConfig())
        self.assertEqual(len(result.ranking), 101)
        self.assertEqual(list(result.ranking)[:2], ["d0", "new"])
        self.assertEqual(retriever.calls, [("original", 101), ("expanded", 101)])

    def test_core_signature_has_no_qid_or_qrels(self):
        self.assertEqual(
            list(inspect.signature(run_search_agent).parameters),
            ["question", "retriever", "backend", "config"],
        )

    def test_scripted_results_keep_fixture_provenance_and_are_immutable(self):
        retriever = TinyRetriever({"original": {"d1": 9.0}})
        backend = ScriptedBackend(["<answer>done</answer>"])
        config = AgentConfig()
        result = run_search_agent("original", retriever, backend, config)
        self.assertEqual(result.provenance, "fixture")
        self.assertEqual(backend.provenance, "fixture")
        with self.assertRaises(FrozenInstanceError):
            config.action_budget = 1
        with self.assertRaises(FrozenInstanceError):
            result.events[0].action = "search"
        with self.assertRaises(FrozenInstanceError):
            result.events[0].generation.text = "changed"
        with self.assertRaises(TypeError):
            result.ranking["d1"] = 0.0
        with self.assertRaisesRegex(RuntimeError, "exhausted"):
            run_search_agent("original", retriever, backend, config)


class BM25Tests(unittest.TestCase):
    def test_preprocessing_and_ranking_match_testbed_for_two_queries(self):
        import nltk
        import testbed

        corpus = {
            "d1": {"title": "Running", "text": "The runners run."},
            "d2": {"title": "Eating", "text": "He eats apples."},
            "d3": {"title": "Notes", "text": " ".join(["prefix"] * 199 + ["running", "apples"])},
            "d4": {"title": "Rest day", "text": "A person walks."},
            "d5": {"title": "Punctuation", "text": "The, an, a."},
        }
        queries = {"q1": "THE running x", "q2": "APples, eating"}
        english = SimpleNamespace(words=lambda language: ["the", "an", "a", "he"])
        with patch.object(nltk.corpus, "stopwords", english), patch.object(nltk, "download"):
            retriever = BM25Retriever(corpus)
            expected = testbed.bm25_search("fixture", corpus, queries)
            for qid, text in queries.items():
                result = retriever.search(text, depth=101)
                with self.subTest(qid=qid):
                    self.assertEqual(list(result), list(expected[qid]))
                    for docid, score in expected[qid].items():
                        self.assertAlmostEqual(result[docid], score)
                    self.assertEqual(retriever.search(text, depth=1), dict(list(expected[qid].items())[:1]))
            self.assertEqual(list(retriever.search(queries["q1"], 1)), ["d1"])
            self.assertEqual(list(retriever.search(queries["q2"], 1)), ["d2"])

    def test_empty_corpus_or_empty_index_can_return_zero_score_rankings(self):
        import nltk

        english = SimpleNamespace(words=lambda language: ["the", "a"])
        with patch.object(nltk.corpus, "stopwords", english):
            self.assertEqual(BM25Retriever({}).search("query", 101), {})
            corpus = {"d2": {"title": "", "text": "a"}, "d1": {"title": "", "text": "the"}}
            self.assertEqual(list(BM25Retriever(corpus).search("query", 101).items()), [("d2", 0.0), ("d1", 0.0)])


class TransformersBackendTests(unittest.TestCase):
    def test_only_the_exact_remote_model_and_revision_are_accepted(self):
        self.assertEqual(MODEL_ID, "PeterJinGo/SearchR1-nq_hotpotqa_train-qwen2.5-3b-em-ppo-v0.2")
        self.assertEqual(MODEL_REVISION, "1f8407f4b3723c8934e6ef4df0d9dea5391b9d59")
        backend = TransformersBackend()
        self.assertEqual(backend.provenance, "live")
        with self.assertRaisesRegex(ValueError, "revision"):
            TransformersBackend(revision="main")
        with self.assertRaisesRegex(ValueError, "snapshot"):
            TransformersBackend(model="another/model")

    def test_chat_template_switch_defaults_to_raw_prompt_for_the_base_checkpoint(self):
        from search_r1 import INSTRUCT_MODEL_ID, INSTRUCT_MODEL_REVISION

        self.assertFalse(TransformersBackend().use_chat_template())
        self.assertTrue(TransformersBackend(chat_template="on").use_chat_template())
        instruct = TransformersBackend(INSTRUCT_MODEL_ID, INSTRUCT_MODEL_REVISION)
        self.assertTrue(instruct.use_chat_template())
        self.assertFalse(TransformersBackend(INSTRUCT_MODEL_ID, INSTRUCT_MODEL_REVISION, chat_template="off").use_chat_template())
        with self.assertRaisesRegex(ValueError, "revision"):
            TransformersBackend(INSTRUCT_MODEL_ID, MODEL_REVISION)
        with self.assertRaisesRegex(ValueError, "chat_template"):
            TransformersBackend(chat_template="maybe")

    @unittest.skipUnless(importlib.util.find_spec("huggingface_hub"), "Hugging Face Hub is unavailable")
    def test_unrelated_qwen2_directory_is_rejected(self):
        from huggingface_hub import constants

        with TemporaryDirectory() as directory:
            root = Path(directory)
            unrelated = root / "unrelated"
            unrelated.mkdir()
            (unrelated / "config.json").write_text('{"model_type": "qwen2"}', encoding="utf-8")
            with patch.object(constants, "HF_HUB_CACHE", str(root / "hub")):
                with self.assertRaisesRegex(ValueError, "pinned.*snapshot"):
                    TransformersBackend(model=unrelated)

    @unittest.skipUnless(importlib.util.find_spec("huggingface_hub"), "Hugging Face Hub is unavailable")
    def test_local_path_resolves_to_the_exact_models_pinned_snapshot(self):
        from huggingface_hub import constants

        with TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            cache = root / "hub"
            repo = cache / ("models--" + MODEL_ID.replace("/", "--"))
            pinned = repo / "snapshots" / MODEL_REVISION
            other_repo = cache / "models--other--qwen" / "snapshots" / MODEL_REVISION
            other_revision = repo / "snapshots" / ("0" * 40)
            for snapshot in (pinned, other_repo, other_revision):
                snapshot.mkdir(parents=True)
                (snapshot / "config.json").write_text('{"model_type": "qwen2"}', encoding="utf-8")
            alias = root / "checkpoint"
            alias.symlink_to(pinned, target_is_directory=True)
            with patch.object(constants, "HF_HUB_CACHE", str(cache)):
                self.assertEqual(TransformersBackend(model=alias).model, str(pinned))
                for rejected in (other_repo, other_revision):
                    with self.subTest(path=rejected), self.assertRaises(ValueError):
                        TransformersBackend(model=rejected)

    @unittest.skipUnless(
        importlib.util.find_spec("torch") and importlib.util.find_spec("transformers"),
        "optional Transformers backend dependencies are unavailable",
    )
    def test_generation_stops_only_on_new_tokens_and_uses_both_official_eos_ids(self):
        import torch
        from tokenizers import Tokenizer
        from tokenizers.models import WordLevel
        from tokenizers.pre_tokenizers import WhitespaceSplit
        from transformers import PreTrainedTokenizerFast, StopStringCriteria

        raw_tokenizer = Tokenizer(
            WordLevel(
                {"[UNK]": 0, "text": 1, "</search>": 2, "</answer>": 3, "overhang": 4, "[EOS]": 5, "abcdef": 6},
                unk_token="[UNK]",
            )
        )
        raw_tokenizer.pre_tokenizer = WhitespaceSplit()
        tokenizer = PreTrainedTokenizerFast(tokenizer_object=raw_tokenizer, eos_token="[EOS]", unk_token="[UNK]")

        class ModelWithoutWeights:
            generation_config = SimpleNamespace(eos_token_id=151643)

            def generate(self, input_ids, stopping_criteria, eos_token_id=None, **options):
                seen_eos_ids.append(eos_token_id)
                output = input_ids
                for token_id in (1, 3, 4):
                    output = torch.cat((output, torch.tensor([[token_id]])), dim=1)
                    if stopping_criteria(output, None).item():
                        break
                return output

        seen_eos_ids = []
        backend = TransformersBackend(device="cpu")
        backend._tokenizer = tokenizer
        backend._model = ModelWithoutWeights()
        backend._stop_strings = StopStringCriteria(tokenizer, ["</search>", "</answer>"])
        result = backend.generate("text </search>", "", config=AgentConfig())
        self.assertEqual(result.text, "text </answer>")
        self.assertEqual(result.matched_stop, "</answer>")
        self.assertEqual(result.token_count, 2)
        self.assertEqual(set(seen_eos_ids[0] or ()), {151645, 151643})


if __name__ == "__main__":
    unittest.main()
