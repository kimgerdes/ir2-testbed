import io
import json
import subprocess
import sys
import tempfile
import unittest
from http.client import HTTPResponse
from pathlib import Path
from unittest.mock import MagicMock, patch

PAIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PAIR))
import demo


class DemoTests(unittest.TestCase):
    def setUp(self):
        self.engine = demo.DemoEngine.fixture()
        self.status = self.engine.status()
        self.preset = self.status["presets"][0]
        self.payload = {"dataset": self.preset["dataset"], "mode": "benchmark",
                        "qid": self.preset["qid"], "methods": list(demo.METHODS)}

    def test_graded_metrics_cutoffs_and_arguana_self_removal(self):
        # Linear (trec_eval) gains. Four positives at ranks 10, 11, 100 and 101.
        ranking = dict.fromkeys(["self"] + [str(i) for i in range(1, 102)], 0.5)
        grades = {"10": 3, "11": 1, "100": 1, "101": 1}
        scores = demo.score_one("arguana", "self", ranking, grades)
        self.assertAlmostEqual(scores["ndcg10"], 0.1901072604051544, places=8)
        self.assertEqual(scores["recall10"], 0.25)
        self.assertEqual(scores["recall100"], 0.75)

    def test_three_recordings_all_methods_and_free_text(self):
        self.assertEqual(len(self.status["presets"]), 3)
        for preset in self.status["presets"]:
            payload = dict(self.payload, dataset=preset["dataset"], qid=preset["qid"])
            for mode in ("benchmark", "free_text"):
                if mode == "free_text":
                    payload.pop("qid")
                    payload.update(mode=mode, text=preset["text"])
                result = self.engine.search(payload)
                self.assertEqual(result["provenance"], "fixture")
                self.assertEqual(set(result["methods"]), set(demo.METHODS))
                for row in result["methods"].values():
                    self.assertEqual(row["status"], "ok")
                    self.assertEqual(row["source"], "fixture")
                    self.assertIsNone(row["metrics"])
                    self.assertTrue(row["ranking"])
                    self.assertTrue(all(doc["relevance"] == "unjudged" for doc in row["ranking"]))
                self.assertTrue(result["methods"]["search-r1"]["events"])

    def test_live_scores_independent_of_display_and_no_free_text_judging(self):
        source = MagicMock(dataset="scifact", provenance="live", presets=[])
        source.queries = {"q": "known text"}
        source.corpus = {d: {"title": d, "text": d} for d in ("first", "hit")}
        source.qrels = {"q": {"hit": 2}}
        source.run.return_value = demo.MethodRun({"first": 3.0, "hit": 2.0}, "bm25", "live")
        engine = demo.DemoEngine(source)
        request = {"dataset": "scifact", "mode": "benchmark", "qid": "q", "methods": ["bm25"]}
        for k in (1, 2):
            result = engine.search(dict(request, top_k=k))["methods"]["bm25"]
            self.assertEqual(len(result["ranking"]), k)
            self.assertAlmostEqual(result["metrics"]["ndcg10"], 0.6309297536)
        source.qrels = MagicMock()
        result = engine.search({"dataset": "scifact", "mode": "free_text", "text": "known text", "methods": ["bm25"]})
        source.qrels.__getitem__.assert_not_called()
        source.qrels.get.assert_not_called()
        self.assertEqual(source.run.call_args.args, ("bm25", "known text", None))
        row = result["methods"]["bm25"]
        self.assertIsNone(row["metrics"])
        self.assertTrue(all(doc["relevance"] == "unjudged" for doc in row["ranking"]))

    def test_malformed_unknown_and_unrecorded(self):
        for updates, status in [
            ({"text": "mixed"}, 400), ({"qid": "bad"}, 404),
            ({"mode": "free_text", "text": self.preset["text"]}, 400),
            ({"methods": []}, 400), ({"methods": "bm25"}, 400), ({"methods": ["other"]}, 400),
            ({"methods": [["nested"]]}, 400), ({"top_k": True}, 400),
        ]:
            with self.subTest(updates=updates), self.assertRaises(demo.APIError) as ctx:
                self.engine.search(dict(self.payload, **updates))
            self.assertEqual(ctx.exception.status, status)
        for key in ("methods", "qid"):
            with self.assertRaises(demo.APIError) as ctx:
                self.engine.search({k: v for k, v in self.payload.items() if k != key})
            self.assertEqual(ctx.exception.status, 400)
        with self.assertRaises(demo.APIError) as ctx:
            self.engine.search({"dataset": self.preset["dataset"], "mode": "free_text",
                                "text": "unrecorded", "methods": ["bm25"]})
        self.assertEqual(ctx.exception.code, "unrecorded_query")

    def test_partial_success_and_busy(self):
        with self.engine.inference_lock:
            self.assertTrue(self.engine.status()["busy"])
            result = self.engine.search(dict(self.payload, methods=["bm25", "search-r1"]))
            self.assertEqual(result["methods"]["bm25"]["status"], "ok")
            self.assertEqual(result["methods"]["search-r1"]["status"], "busy")
            with self.assertRaises(demo.APIError) as ctx:
                self.engine.search(dict(self.payload, methods=["search-r1"]))
            self.assertEqual(ctx.exception.status, 429)

    def test_fixture_without_model_dataset_or_network_imports(self):
        code = """
import sys
class Guard:
    def find_spec(self, name, *args):
        if name.split('.')[0] in {'torch', 'testbed', 'huggingface_hub', 'transformers', 'pytrec_eval'}:
            raise AssertionError(name)
sys.meta_path.insert(0, Guard())
from demo import DemoEngine, METHODS
e = DemoEngine.fixture()
p = e.status()['presets'][0]
e.search(dict(dataset=p['dataset'], qid=p['qid'], mode='benchmark', methods=list(METHODS)))
"""
        subprocess.run([sys.executable, "-c", code], cwd=PAIR, check=True)

    def test_query_time_baselines_reuse_resources_and_testbed_fusion(self):
        import numpy as np
        live = demo.LiveResources.__new__(demo.LiveResources)
        live.dataset, live.unavailable = "scifact", {}
        live.ids, live.texts = ["a", "b"], {"a": "Alpha", "b": "Beta"}
        encoder = MagicMock()
        encoder.encode.return_value = np.array([[0.0, 1.0]])
        bm25 = MagicMock()
        bm25.search.return_value = {"a": 4.2, "b": 2.2}
        ce = MagicMock()
        ce.predict.return_value = [-3, 7]
        live.resources = {"bm25": bm25, "minilm": (encoder, np.eye(2)), "bge": (encoder, np.eye(2)),
                          "ce": ce, "cache/bm25": {"q": {"a": 77}}}
        self.assertEqual(live.run("bm25", "new", "q").scores, {"a": 77})
        self.assertEqual(live.run("bm25", "new", None).scores, {"a": 4.2, "b": 2.2})
        self.assertEqual(live.run("minilm", "new", None).scores, {"b": 1.0, "a": 0.0})
        self.assertEqual(live.run("bge", "new", None).scores, {"b": 1.0, "a": 0.0})
        self.assertEqual(encoder.encode.call_args.args[0], [demo._testbed().BGE_QUERY + "new"])
        fused = live.run("rrf", "new", None).scores
        self.assertAlmostEqual(fused["a"], 1 / 61 + 1 / 62)
        self.assertEqual(fused["a"], fused["b"])
        self.assertEqual(live.run("ce", "new", None).scores, {"a": -3, "b": 7})
        self.assertEqual(ce.predict.call_args.args[0], [["new", "Alpha"], ["new", "Beta"]])

    def test_timeout_preserves_trace_and_withholds_metrics(self):
        source = MagicMock(dataset="scifact", provenance="live", presets=[])
        source.queries = {"q": "question"}
        source.corpus = {"a": {"title": "A", "text": "passage"}}
        source.qrels = {"q": {"a": 1}}
        for stop, status in [("timeout", "timeout"), ("action_budget_exhausted", "incomplete")]:
            source.run.return_value = demo.MethodRun({"a": 3.0}, "BM25", "live", [{"step": 1}], None, stop)
            row = demo.DemoEngine(source).search({"dataset": "scifact", "mode": "benchmark", "qid": "q",
                                                  "methods": ["search-r1"]})["methods"]["search-r1"]
            self.assertEqual((row["status"], row["stop_reason"]), (status, stop))
            self.assertIsNone(row["metrics"])
            self.assertTrue(row["events"])

    def test_prepare_only_requested_systems(self):
        with patch.object(demo, "_testbed") as get_testbed:
            demo.prepare(["nfcorpus"], ["bm25", "minilm"])
            testbed = get_testbed.return_value
            testbed.load.assert_called_once_with("nfcorpus")
            self.assertEqual([call.args for call in testbed.baseline_run.call_args_list],
                             [("nfcorpus", "bm25"), ("nfcorpus", "minilm")])

    def test_handler_errors_and_static_while_busy(self):
        def request(path, body=None):
            raw = (f"GET {path} HTTP/1.0\r\n\r\n".encode() if body is None else
                   f"POST {path} HTTP/1.0\r\nContent-Type: application/json\r\nContent-Length: {len(body)}\r\n\r\n".encode() + body)
            sock = MagicMock()
            sock.makefile.return_value = io.BytesIO(raw)
            out = io.BytesIO()
            sock.sendall.side_effect = out.write
            demo.handler_for(self.engine, Path(folder))(sock, ("127.0.0.1", 1), MagicMock())
            reader = MagicMock()
            reader.makefile.return_value = io.BytesIO(out.getvalue())
            response = HTTPResponse(reader)
            response.begin()
            return response.status, response.read()

        with tempfile.TemporaryDirectory() as folder:
            Path(folder, "index.html").write_text("fixture")
            with self.engine.inference_lock:
                self.assertEqual(request("/"), (200, b"fixture"))
                self.assertEqual(json.loads(request("/api/status")[1])["busy"], True)
                status, body = request("/api/search", json.dumps(dict(self.payload, methods=["search-r1"])).encode())
                self.assertEqual((status, json.loads(body)["error"]["code"]), (429, "busy"))
            self.assertEqual(request("/api/search", b"{")[0], 400)
            self.assertEqual(request("/api/search", json.dumps(dict(self.payload, qid="absent")).encode())[0], 404)
            with patch.object(self.engine.resources, "run", side_effect=demo.APIError(503, "unavailable", "Prepare cache")):
                self.assertEqual(request("/api/search", json.dumps(self.payload).encode())[0], 503)
            with patch.object(self.engine.resources, "run", side_effect=RuntimeError("private detail")), self.assertLogs(level="ERROR"):
                status, body = request("/api/search", json.dumps(self.payload).encode())
                self.assertEqual(status, 500)
                self.assertNotIn(b"private detail", body)
