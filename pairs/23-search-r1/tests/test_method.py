"""Offline tests for Search-R1 batch submission and checkpointing."""

import io
import json
import sys
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from method import load_resume, main, run_dataset, save_atomic, validate_complete
from search_r1 import ScriptedBackend


CORPUS = {
    "d1": {"title": "Owls", "text": "Owls prey on rodents."},
    "d2": {"title": "Turtles", "text": "Turtles have protective shells."},
    "d3": {"title": "Beavers", "text": "Beavers construct dams."},
}
QUERIES = {"q1": "what do owls hunt", "q2": "what do beavers build"}


class OfflineLiveBackend(ScriptedBackend):
    provenance = "live"
    model = "PeterJinGo/SearchR1-nq_hotpotqa_train-qwen2.5-3b-em-ppo-v0.2"
    revision = "1f8407f4b3723c8934e6ef4df0d9dea5391b9d59"
    device = "cpu"
    dtype = "float32"

    def __init__(self, responses=None):
        super().__init__(["<answer>done</answer>"] * len(QUERIES) if responses is None else responses)
        self.prompts = []

    def prepare_prompt(self, prompt):
        self.prompts.append(prompt)
        return super().prepare_prompt(prompt)


class BatchTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.run_dir = Path(temp.name) / "runs"
        self.trace_dir = Path(temp.name) / "traces"
        self.path = self.run_dir / "scifact.json"
        self.trace_path = self.trace_dir / "scifact.jsonl"

        # Stopwords ship as a separate NLTK download. Keep tests independent of it.
        import nltk

        stopwords = SimpleNamespace(words=lambda language: ["do", "on", "what"])
        patcher = patch.object(nltk.corpus, "stopwords", stopwords)
        patcher.start()
        self.addCleanup(patcher.stop)

    def read_trace(self, path=None):
        return [json.loads(line) for line in (path or self.trace_path).read_text().splitlines()]

    def run_cli(self, *args):
        output, errors = io.StringIO(), io.StringIO()
        with redirect_stdout(output), redirect_stderr(errors):
            status = main([
                "--datasets", "scifact", "--runs-dir", str(self.run_dir),
                "--trace-dir", str(self.trace_dir), *args,
            ])
        return status, output.getvalue(), errors.getvalue()

    def test_resume_skips_completed_queries_and_finishes_in_dataset_order(self):
        save_atomic({"q2": {"d3": 1.0}}, self.path)
        calls = []

        run_dataset("scifact", CORPUS, QUERIES, OfflineLiveBackend(), self.run_dir,
                    calls.append, trace_dir=self.trace_dir)

        self.assertEqual(calls, ["q1"])
        run = json.loads(self.path.read_text())
        self.assertEqual(list(run), ["q1", "q2"])
        self.assertEqual(run["q2"], {"d3": 1.0})
        self.assertEqual(self.read_trace()[0]["qid"], "q1")

    def test_recovers_a_checkpoint_after_backend_interruption_and_appends_trace(self):
        short_backend = OfflineLiveBackend(["<answer>done</answer>"])
        with self.assertRaisesRegex(RuntimeError, "responses exhausted"):
            run_dataset("scifact", CORPUS, QUERIES, short_backend, self.run_dir,
                        trace_dir=self.trace_dir)
        first_checkpoint = json.loads(self.path.read_text())
        first_trace = self.trace_path.read_bytes()
        self.assertEqual(list(first_checkpoint), ["q1"])

        calls = []
        run_dataset("scifact", CORPUS, QUERIES, OfflineLiveBackend(), self.run_dir,
                    calls.append, trace_dir=self.trace_dir)

        self.assertEqual(calls, ["q2"])
        self.assertTrue(self.trace_path.read_bytes().startswith(first_trace))
        self.assertEqual([row["qid"] for row in self.read_trace()], ["q1", "q2"])
        self.assertEqual(json.loads(self.path.read_text())["q1"], first_checkpoint["q1"])

    def test_resume_repairs_truncated_trace_tail_and_preserves_valid_rows(self):
        run_dataset("scifact", CORPUS, {"q1": QUERIES["q1"]}, OfflineLiveBackend(),
                    self.run_dir, trace_dir=self.trace_dir)
        first_trace = self.trace_path.read_bytes()
        checkpoint = self.path.read_bytes()
        for tail in (b'{"qid":"q2","answer":"\xe2\x82', b'{"qid":"q2"\n'):
            with self.subTest(tail=tail):
                self.path.write_bytes(checkpoint)
                self.trace_path.write_bytes(first_trace + tail)
                calls = []

                run_dataset("scifact", CORPUS, QUERIES, OfflineLiveBackend(["<answer>retry</answer>"]),
                            self.run_dir, calls.append, trace_dir=self.trace_dir)

                self.assertEqual(calls, ["q2"])
                self.assertTrue(self.trace_path.read_bytes().startswith(first_trace))
                self.assertEqual([row["qid"] for row in self.read_trace()], ["q1", "q2"])
                self.assertEqual(list(json.loads(self.path.read_text())), ["q1", "q2"])

    def test_resume_preserves_valid_trace_tail_when_only_newline_is_missing(self):
        run_dataset("scifact", CORPUS, {"q1": QUERIES["q1"]}, OfflineLiveBackend(),
                    self.run_dir, trace_dir=self.trace_dir)
        first_trace = self.trace_path.read_bytes()
        self.trace_path.write_bytes(first_trace.removesuffix(b"\n"))

        run_dataset("scifact", CORPUS, QUERIES, OfflineLiveBackend(["<answer>retry</answer>"]),
                    self.run_dir, trace_dir=self.trace_dir)

        self.assertTrue(self.trace_path.read_bytes().startswith(first_trace))
        self.assertEqual([row["qid"] for row in self.read_trace()], ["q1", "q2"])

    def test_resume_preserves_duplicate_key_trace_tail(self):
        record = b'{"qid":"q1","qid":"q1"}'
        self.trace_dir.mkdir()
        for separator in (b"\n", b""):
            with self.subTest(separator=separator):
                save_atomic({"q1": {"d1": 1.0}}, self.path)
                self.trace_path.write_bytes(record + separator)

                run_dataset("scifact", CORPUS, QUERIES, OfflineLiveBackend(["<answer>retry</answer>"]),
                            self.run_dir, trace_dir=self.trace_dir)

                self.assertTrue(self.trace_path.read_bytes().startswith(record + b"\n"))
                self.assertEqual([row["qid"] for row in self.read_trace()], ["q1", "q2"])

    def test_resume_rejects_earlier_corrupt_trace_record_without_advancing_checkpoint(self):
        run_dataset("scifact", CORPUS, {"q1": QUERIES["q1"]}, OfflineLiveBackend(),
                    self.run_dir, trace_dir=self.trace_dir)
        checkpoint = self.path.read_bytes()
        valid_trace = self.trace_path.read_bytes()
        corrupt_trace = valid_trace + b"{broken}\n" + valid_trace + b'{"qid":'
        self.trace_path.write_bytes(corrupt_trace)
        backend = OfflineLiveBackend()

        with patch("testbed.load", return_value=(CORPUS, QUERIES, {})), \
                patch("method.TransformersBackend", return_value=backend):
            status, _, errors = self.run_cli("--resume")

        self.assertEqual(status, 1)
        self.assertIn("scifact.jsonl", errors)
        self.assertIn("line 2", errors)
        self.assertEqual(self.path.read_bytes(), checkpoint)
        self.assertEqual(self.trace_path.read_bytes(), corrupt_trace)
        self.assertEqual(backend.prompts, [])

    def test_save_atomic_uses_a_sibling_file_and_replaces_checkpoint(self):
        save_atomic({"q1": {"d1": 1.0}}, self.path)
        replacement = {"q1": {"d1": 1.0}, "q2": {"d2": 0.5}}
        original_replace = Path.replace

        def inspect_replace(temp, target):
            self.assertEqual(temp.parent, self.path.parent)
            self.assertNotEqual(temp, target)
            self.assertEqual(json.loads(temp.read_text()), replacement)
            self.assertEqual(json.loads(self.path.read_text()), {"q1": {"d1": 1.0}})
            return original_replace(temp, target)

        with patch.object(Path, "replace", inspect_replace):
            save_atomic(replacement, self.path)

        self.assertEqual(json.loads(self.path.read_text()), replacement)
        self.assertEqual(list(self.run_dir.iterdir()), [self.path])

    def test_failed_atomic_replace_preserves_checkpoint_and_cleans_temporary_file(self):
        save_atomic({"q1": {"d1": 1.0}}, self.path)
        checkpoint = self.path.read_bytes()

        with patch.object(Path, "replace", side_effect=OSError("replace failed")):
            with self.assertRaisesRegex(OSError, "replace failed"):
                save_atomic({"q2": {"d2": 1.0}}, self.path)

        self.assertEqual(self.path.read_bytes(), checkpoint)
        self.assertEqual(list(self.run_dir.iterdir()), [self.path])

    def test_resume_rejects_corrupt_and_incompatible_checkpoints(self):
        self.run_dir.mkdir()
        for invalid in (
            "{", '[]', '{"elsewhere":{"d1":1}}', '{"q1":[]}', '{"q1":{"unknown":1}}',
            '{"q1":{"d1":true}}', '{"q1":{"d1":"1"}}', '{"q1":{"d1":1e500}}',
            '{"q1":{"d1":1},"q1":{"d2":2}}', '{"q1":{"d1":1,"d1":2}}',
        ):
            with self.subTest(checkpoint=invalid):
                self.path.write_text(invalid)
                with self.assertRaises(ValueError):
                    load_resume(self.path, QUERIES, CORPUS)
                self.assertEqual(self.path.read_text(), invalid)

    def test_complete_run_requires_every_expected_query(self):
        with self.assertRaisesRegex(ValueError, "q2"):
            validate_complete({"q1": {"d1": 1.0}}, QUERIES)
        with self.assertRaisesRegex(ValueError, "unexpected"):
            validate_complete({"q1": {}, "q2": {}, "unexpected": {}}, QUERIES)
        validate_complete({"q1": {"d1": 1.0}, "q2": {"d2": 0.5}}, QUERIES)

    def test_full_cli_discards_qrels_and_only_prompts_on_question_text(self):
        class UnreadableQrels(dict):
            def __getitem__(self, key):
                self.fail()
            def __iter__(self):
                self.fail()
            def fail(self):
                raise AssertionError("ranking accessed qrels")

        backend = OfflineLiveBackend()
        with patch("testbed.load", return_value=(CORPUS, QUERIES, UnreadableQrels())), \
                patch("method.TransformersBackend", return_value=backend):
            status, _, errors = self.run_cli("--device", "cpu")

        self.assertEqual((status, errors), (0, ""))
        self.assertEqual([prompt.rsplit("Question: ", 1)[1].strip() for prompt in backend.prompts],
                         ["what do owls hunt?", "what do beavers build?"])
        self.assertEqual(list(json.loads(self.path.read_text())), ["q1", "q2"])
        self.assertEqual([row["qid"] for row in self.read_trace()], ["q1", "q2"])
        for record in self.read_trace():
            self.assertEqual(record["provenance"], "live")
            self.assertEqual(record["model"], backend.model)
            self.assertEqual(record["revision"], backend.revision)
            self.assertEqual(record["device"], "cpu")
            self.assertEqual(record["dtype"], "float32")
            self.assertEqual(record["config"]["retrieval_depth"], 101)
            self.assertEqual(record["config"]["rrf_k"], 60)
            self.assertEqual(record["events"][0]["generation"]["matched_stop"], "</answer>")
            self.assertNotIn("qrels", record)

    def test_cli_resume_only_processes_missing_queries(self):
        save_atomic({"q1": {"d1": 1.0}}, self.path)
        backend = OfflineLiveBackend(["<answer>done</answer>"])
        with patch("testbed.load", return_value=(CORPUS, QUERIES, {})), \
                patch("method.TransformersBackend", return_value=backend):
            status, _, errors = self.run_cli("--resume")

        self.assertEqual((status, errors), (0, ""))
        self.assertEqual([row["qid"] for row in self.read_trace()], ["q2"])
        self.assertEqual(json.loads(self.path.read_text())["q1"], {"d1": 1.0})

    def test_live_backend_failure_exits_one_without_fixture_output(self):
        with patch("testbed.load", return_value=(CORPUS, QUERIES, {})), \
                patch("method.TransformersBackend", side_effect=RuntimeError("checkpoint unavailable")):
            status, _, errors = self.run_cli()

        self.assertEqual(status, 1)
        self.assertIn("checkpoint unavailable", errors)
        self.assertFalse(self.run_dir.exists())

    def test_limited_run_uses_smoke_name_even_when_limit_covers_every_query(self):
        with patch("testbed.load", return_value=(CORPUS, QUERIES, {})), \
                patch("method.TransformersBackend", return_value=OfflineLiveBackend()):
            status, output, errors = self.run_cli("--limit", "2")

        self.assertEqual((status, errors), (3, ""))
        self.assertIn("smoke", output.lower())
        self.assertFalse(self.path.exists())
        self.assertFalse(self.trace_path.exists())
        self.assertEqual(list(json.loads((self.run_dir / "scifact.smoke.json").read_text())), list(QUERIES))

    def test_fixture_cli_uses_synthetic_data_and_labels_every_trace(self):
        with patch("testbed.load", side_effect=AssertionError("fixture loaded BEIR")), \
                patch("method.TransformersBackend", side_effect=AssertionError("fixture loaded model")):
            status, output, errors = self.run_cli("--fixture", "--limit", "1")

        self.assertEqual((status, errors), (3, ""))
        self.assertIn("fixture", output.lower())
        self.assertFalse(self.path.exists())
        run = json.loads((self.run_dir / "scifact.fixture.json").read_text())
        self.assertEqual(len(run), 1)
        records = self.read_trace(self.trace_dir / "scifact.fixture.jsonl")
        self.assertEqual([row["qid"] for row in records], list(run))
        row = records[0]
        self.assertEqual(row["provenance"], "fixture")
        self.assertEqual(row["dataset"], "scifact")
        self.assertEqual(row["stop_reason"], "answer")
        self.assertEqual([event["action"] for event in row["events"]], ["search", "answer"])

    def test_arguana_retains_101_candidates_including_the_query_document(self):
        corpus = {f"d{n}": {"title": "", "text": f"Filler {n}"} for n in range(102)}
        corpus["q1"] = {"title": "Axolotl", "text": ""}
        run_dataset("arguana", corpus, {"q1": "axolotl"}, OfflineLiveBackend(), self.run_dir,
                    trace_dir=self.trace_dir)

        ranking = json.loads((self.run_dir / "arguana.json").read_text())["q1"]
        self.assertEqual(len(ranking), 101)
        self.assertEqual(next(iter(ranking)), "q1")


if __name__ == "__main__":
    unittest.main()
