"""Local Search-R1 comparison service. Run 'prepare' before serving live data."""

from __future__ import annotations

import argparse
import json
import logging
import math
import sys
import threading
import time
from dataclasses import asdict, dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

from search_r1 import (
    AgentConfig, BM25Retriever, MODEL_ID, MODEL_REVISION, ScriptedBackend,
    TransformersBackend, run_search_agent,
)

PAIR = Path(__file__).resolve().parent
DATASETS = ("scifact", "nfcorpus", "arguana")
BASELINES = ("bm25", "minilm", "bge", "rrf", "ce")
METHODS = (*BASELINES, "search-r1")
SCORE_TYPES = {"bm25": "BM25", "minilm": "cosine", "bge": "cosine",
               "rrf": "RRF", "ce": "cross-encoder", "search-r1": "RRF"}
LIVE_PRESETS = {
    "scifact": [
        ("1266", "Hero #1 · Rank 2→1 (+0.369)"),
        ("1395", "Hero #2 · Rank 69→10 (+0.289)"),
        ("1344", "Failure · Drift Rank 2→7 (-0.298)"),
        ("1132", "Backup wildcard · Rank 6→3 (+0.088)"),
    ],
}
LOG = logging.getLogger(__name__)


class APIError(Exception):
    def __init__(self, status, code, message):
        super().__init__(message)
        self.status = status
        self.code = code


def _bad(message):
    return APIError(400, "invalid_request", message)


def _unavailable(message):
    return APIError(503, "unavailable", message)


def _testbed():
    root = str(PAIR.parents[1])
    if root not in sys.path:
        sys.path.insert(0, root)
    import testbed
    return testbed


def prepare(datasets, systems):
    if not datasets or any(d not in DATASETS for d in datasets):
        raise ValueError("Select at least one supported dataset.")
    if not systems or any(m not in BASELINES for m in systems):
        raise ValueError("Select at least one supported baseline.")
    tb = _testbed()
    for dataset in datasets:
        tb.load(dataset)
        for system in systems:
            tb.baseline_run(dataset, system)


def _ranked(dataset, qid, scores):
    return [doc for doc in sorted(scores, key=scores.__getitem__, reverse=True)
            if not (dataset == "arguana" and doc == qid)]


def score_one(dataset, qid, ranking, grades):
    import pytrec_eval
    docs = _ranked(dataset, qid, ranking)[:100]
    evaluator = pytrec_eval.RelevanceEvaluator({qid: grades}, {"ndcg_cut.10", "recall.10", "recall.100"})
    values = evaluator.evaluate({qid: {doc: float(100 - i) for i, doc in enumerate(docs)}})[qid]
    return {"ndcg10": values["ndcg_cut_10"], "recall10": values["recall_10"], "recall100": values["recall_100"]}


@dataclass
class MethodRun:
    scores: dict
    score_type: str
    source: str
    events: list | None = None
    answer: str | None = None
    stop_reason: str | None = None


def _agent_run(text, retriever, backend, config):
    result = run_search_agent(text, retriever, backend, config)
    fused = any(e.action == "search" and e.status == "ok" for e in result.events)
    return MethodRun(dict(result.ranking), "RRF" if fused else "BM25", result.provenance,
                     [asdict(e) for e in result.events], result.answer, result.stop_reason)


class RecordedRetriever:
    def __init__(self, preset, corpus):
        self.corpus = corpus
        self.runs = {preset["text"]: preset["runs"]["bm25"], **preset["searches"]}

    def search(self, text, depth):
        return dict(list(self.runs[text].items())[:depth])


class FixtureResources:
    provenance = "fixture"

    def __init__(self):
        data = json.loads((PAIR / "fixtures" / "demo.json").read_text(encoding="utf-8"))
        self.dataset, self.corpus = data["dataset"], data["corpus"]
        self.queries = {p["qid"]: p["text"] for p in data["presets"]}
        self.by_text = {p["text"]: p for p in data["presets"]}
        self.presets = [dict(dataset=self.dataset, qid=p["qid"], text=p["text"], label=p["label"])
                        for p in data["presets"]]
        self.unavailable = {}

    def run(self, method, text, qid):
        # Exact-text replay dispatch never resolves a qid or accesses judgments.
        preset = self.by_text.get(text)
        if preset is None:
            raise APIError(400, "unrecorded_query", "Fixture mode supports only the three recorded texts.")
        if method == "search-r1":
            return _agent_run(text, RecordedRetriever(preset, self.corpus),
                              ScriptedBackend(preset["script"]), AgentConfig())
        return MethodRun(preset["runs"][method], SCORE_TYPES[method], "fixture")


class LiveResources:
    provenance = "live"

    def __init__(self, dataset, model, device, config, *, lazy_model=False):
        self.dataset, self.config = dataset, config
        self._model_spec = (model, device)
        self.presets, self.queries, self.unavailable = [], {}, {}
        self.resources = {}
        tb = _testbed()
        self._load("data", lambda: tb.load(dataset))
        if "data" not in self.resources:
            return
        self.corpus, raw_queries, self.qrels = self.resources.pop("data")
        preset_specs = [(q, lbl) for q, lbl in LIVE_PRESETS.get(dataset, []) if q in raw_queries]
        self.presets = [dict(dataset=dataset, qid=q, text=raw_queries[q], label=lbl) for q, lbl in preset_specs]
        preset_qids = [q for q, _ in preset_specs]
        self.queries = {q: raw_queries[q] for q in preset_qids}
        self.queries.update((q, t) for q, t in raw_queries.items() if q not in self.queries)
        self.ids = list(self.corpus)
        self.texts = dict(zip(self.ids, tb.doc_texts(self.corpus)))
        self._load("bm25", lambda: BM25Retriever(self.corpus))
        for system in BASELINES:
            if (tb.BASE_RUNS / dataset / f"{system}.json").is_file():
                self._load("cache/" + system, lambda s=system: tb.baseline_run(dataset, s))
            else:
                self.unavailable["cache/" + system] = f"Run prepare --datasets {dataset} --systems {system}."
        run_file = PAIR / "runs" / f"{dataset}.json"
        trace_file = PAIR / "traces" / f"{dataset}.jsonl"
        if run_file.is_file() and trace_file.is_file():
            def _load_official_sr1():
                runs = json.loads(run_file.read_text(encoding="utf-8"))
                traces = {}
                with trace_file.open(encoding="utf-8") as fh:
                    for line in fh:
                        if line.strip():
                            rec = json.loads(line)
                            traces[rec["qid"]] = rec
                return runs, traces
            self._load("cache/search-r1", _load_official_sr1)

        def dense(model_id):
            from sentence_transformers import SentenceTransformer
            encoder = SentenceTransformer(model_id, device=tb.device())
            embeddings = encoder.encode(list(self.texts.values()), batch_size=64, normalize_embeddings=True,
                                        show_progress_bar=False, convert_to_numpy=True)
            return encoder, embeddings

        def cross_encoder():
            from sentence_transformers import CrossEncoder
            return CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2", device=tb.device())

        def agent():
            backend = TransformersBackend(model=model, revision=MODEL_REVISION, device=device)
            backend.load()
            return backend

        self._load("minilm", lambda: dense("all-MiniLM-L6-v2"))
        self._load("bge", lambda: dense("BAAI/bge-small-en-v1.5"))
        self._load("ce", cross_encoder)
        if not lazy_model:
            self._load("search-r1", agent)

    def _load(self, name, load):
        try:
            self.resources[name] = load()
        except Exception:
            LOG.exception("Cannot load %s for %s", name, self.dataset)
            self.unavailable[name] = f"{name} could not be loaded. Check the server log."

    def get(self, key):
        if key in self.unavailable:
            raise _unavailable(self.unavailable[key])
        return self.resources[key]

    def run(self, method, text, qid):
        if method == "search-r1":
            if qid is not None and "cache/search-r1" in self.resources:
                runs, traces = self.resources["cache/search-r1"]
                if qid in runs and qid in traces:
                    tr = traces[qid]
                    events = tr.get("events", [])
                    fused = any(e.get("action") == "search" and e.get("status") == "ok" for e in events)
                    return MethodRun(runs[qid], "RRF" if fused else "BM25", "cached official run",
                                     events, tr.get("answer"), tr.get("stop_reason"))
            if "search-r1" not in self.resources and "search-r1" not in self.unavailable and hasattr(self, "_model_spec"):
                model, device = self._model_spec
                def _lazy_agent():
                    backend = TransformersBackend(model=model, revision=MODEL_REVISION, device=device)
                    backend.load()
                    return backend
                self._load("search-r1", _lazy_agent)
            return _agent_run(text, self.get("bm25"), self.get(method), self.config)
        if qid is not None:
            cache = self.get("cache/" + method)
            if qid not in cache:
                raise _unavailable(f"The {method} cache has no ranking for this query.")
            return MethodRun(cache[qid], SCORE_TYPES[method], "cached baseline")
        scores = self._free_text(method, text)
        return MethodRun(scores, SCORE_TYPES[method], "live")

    def _free_text(self, method, text):
        import numpy as np
        tb = _testbed()
        if method == "bm25":
            return self.get("bm25").search(text, tb.K + 1)
        if method in ("minilm", "bge"):
            encoder, embeddings = self.get(method)
            prefix = tb.BGE_QUERY if method == "bge" else ""
            query = encoder.encode([prefix + text], normalize_embeddings=True, show_progress_bar=False,
                                   convert_to_numpy=True)
            scores = (query @ embeddings.T)[0]
            return {self.ids[i]: float(scores[i]) for i in np.argsort(-scores)[:tb.K + 1]}
        bm25 = self._free_text("bm25", text)
        if method == "rrf":
            return tb.rrf([{"query": bm25}, {"query": self._free_text("minilm", text)}])["query"]
        candidates = list(bm25)[:tb.K]
        predictions = self.get("ce").predict([[text, self.texts[d]] for d in candidates],
                                             batch_size=64, show_progress_bar=False)
        return {doc: float(score) for doc, score in zip(candidates, predictions)}


class DemoEngine:
    def __init__(self, resources):
        self.resources = resources
        self.provenance = resources.provenance
        self.inference_lock = threading.Lock()

    @classmethod
    def fixture(cls):
        return cls(FixtureResources())

    @classmethod
    def live(cls, dataset="scifact", model=MODEL_ID, device="auto", config=None, *, lazy_model=False):
        if dataset not in DATASETS:
            raise ValueError("Unknown live dataset")
        return cls(LiveResources(dataset, model, device, config or AgentConfig(max_new_tokens=256, temperature=0.0),
                                 lazy_model=lazy_model))

    def status(self):
        r = self.resources
        return {"provenance": self.provenance, "dataset": r.dataset, "datasets": [r.dataset],
                "methods": list(METHODS), "busy": self.inference_lock.locked(),
                "presets": r.presets, "queries": [{"qid": q, "text": t} for q, t in r.queries.items()],
                "unavailable": r.unavailable}

    def _request(self, payload):
        if not isinstance(payload, dict):
            raise _bad("Expected a JSON object.")
        r = self.resources
        if payload.get("dataset") != r.dataset:
            raise _bad("Select the dataset loaded by this server.")
        mode = payload.get("mode")
        if mode not in ("benchmark", "free_text"):
            raise _bad("Select benchmark or free_text mode.")
        key = "qid" if mode == "benchmark" else "text"
        if set(payload) - {"dataset", "mode", key, "methods", "top_k"}:
            raise _bad(f"{mode} mode accepts {key} as its only query field.")
        value = payload.get(key)
        if not isinstance(value, str) or not value.strip():
            raise _bad(f"Provide a nonempty {key}.")
        methods, k = payload.get("methods"), payload.get("top_k", 10)
        if (not isinstance(methods, list) or not methods or any(m not in METHODS for m in methods)
                or len(set(methods)) != len(methods)):
            raise _bad("Provide a nonempty array of distinct supported methods.")
        if type(k) is not int or not 1 <= k <= 100:
            raise _bad("top_k must be an integer from 1 through 100.")
        if "data" in r.unavailable:
            raise _unavailable(r.unavailable["data"])
        if mode == "free_text":
            return mode, None, value.strip(), methods, k
        if value not in r.queries:
            raise APIError(404, "unknown_qid", "Unknown benchmark query ID.")
        return mode, value, r.queries[value], methods, k

    def _run(self, method, text, qid):
        if method != "search-r1":
            return self.resources.run(method, text, qid)
        if not self.inference_lock.acquire(blocking=False):
            raise APIError(429, "busy", "Search-R1 is processing another query.")
        try:
            return self.resources.run(method, text, qid)
        finally:
            self.inference_lock.release()

    def search(self, payload):
        mode, qid, text, methods, k = self._request(payload)
        r = self.resources
        rows, completed, failures = {}, {}, []

        def record_error(method, exc):
            if not isinstance(exc, APIError):
                LOG.exception("Unexpected error in %s on %s", method, r.dataset)
                exc = APIError(500, "internal_error", "The method failed unexpectedly.")
            failures.append(exc)
            rows[method] = {"status": exc.code, "source": self.provenance, "latency_ms": None,
                            "ranking": [], "metrics": None, "error": {"code": exc.code, "message": str(exc)}}
            if method == "search-r1":
                rows[method]["events"] = []

        # Run every selected method before consulting the benchmark judgments.
        for method in methods:
            started = time.perf_counter()
            try:
                run = self._run(method, text, qid)
                elapsed = (time.perf_counter() - started) * 1000
                completed[method] = run, elapsed
            except Exception as exc:
                record_error(method, exc)
        for method, (run, elapsed) in completed.items():
            try:
                grades = r.qrels[qid] if qid is not None and self.provenance == "live" else None
                docs = _ranked(r.dataset, qid, run.scores)
                if any(d not in r.corpus or not math.isfinite(run.scores[d]) for d in docs):
                    raise _unavailable("The ranking is incompatible with the selected corpus.")
                status = "ok"
                if run.stop_reason == "timeout":
                    status = "timeout"
                elif run.events is not None and run.stop_reason != "answer":
                    status = "incomplete"
                if not docs and status == "ok":
                    status = "incomplete"
                ranking = []
                for rank, docid in enumerate(docs[:k], 1):
                    doc = r.corpus[docid]
                    grade = grades.get(docid) if grades is not None else None
                    ranking.append({"rank": rank, "docid": docid, "title": doc["title"],
                                    "snippet": doc["text"][:360], "score": run.scores[docid],
                                    "grade": grade, "relevance": "unjudged" if grade is None else
                                    ("relevant" if grade > 0 else "nonrelevant")})
                metrics = score_one(r.dataset, qid, run.scores, grades) if grades is not None and status == "ok" else None
                rows[method] = {"status": status, "source": run.source, "score_type": run.score_type,
                                "latency_ms": elapsed if self.provenance == "live" else None,
                                "ranking": ranking, "metrics": metrics}
                if run.events is not None:
                    rows[method].update(events=run.events, answer=run.answer, stop_reason=run.stop_reason)
            except Exception as exc:
                record_error(method, exc)
        if len(failures) == len(methods):
            raise max(failures, key=lambda exc: exc.status)
        return {"mode": mode, "provenance": self.provenance, "dataset": r.dataset,
                "query": {"qid": qid, "text": text}, "methods": {m: rows[m] for m in methods}}


def handler_for(engine, web_root=PAIR / "web"):
    static = {"/": ("index.html", "text/html"), "/index.html": ("index.html", "text/html"),
              "/styles.css": ("styles.css", "text/css"), "/app.js": ("app.js", "text/javascript")}

    class Handler(BaseHTTPRequestHandler):
        def _send(self, status, body, mime):
            self.send_response(status)
            self.send_header("Content-Type", mime + "; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _json(self, status, obj):
            self._send(status, json.dumps(obj, ensure_ascii=False, allow_nan=False).encode(), "application/json")

        def _handle(self, action):
            try:
                action()
            except APIError as exc:
                self._json(exc.status, {"provenance": engine.provenance,
                                        "error": {"code": exc.code, "message": str(exc)}})
            except (BrokenPipeError, ConnectionResetError):
                return
            except Exception:
                LOG.exception("Unexpected request failure")
                self._json(500, {"provenance": engine.provenance,
                                 "error": {"code": "internal_error", "message": "The request failed unexpectedly."}})

        def do_GET(self):
            def get():
                path = urlsplit(self.path).path
                if path == "/api/status":
                    self._json(200, engine.status())
                    return
                if path in static:
                    filename, mime = static[path]
                    file = web_root / filename
                    if file.is_file():
                        self._send(200, file.read_bytes(), mime)
                        return
                raise APIError(404, "not_found", "Resource not found.")
            self._handle(get)

        def do_POST(self):
            def post():
                if urlsplit(self.path).path != "/api/search":
                    raise APIError(404, "not_found", "Resource not found.")
                try:
                    size = int(self.headers.get("Content-Length", ""))
                    if not 0 < size <= 128 * 1024:
                        raise ValueError
                    payload = json.loads(self.rfile.read(size).decode("utf-8"))
                except (ValueError, RecursionError):
                    raise _bad("Provide a UTF-8 JSON body of at most 128 KiB.")
                self._json(200, engine.search(payload))
            self._handle(post)
    return Handler


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    prep = sub.add_parser("prepare", help="download datasets and materialize baseline caches")
    prep.add_argument("--datasets", nargs="+", choices=DATASETS, required=True)
    prep.add_argument("--systems", nargs="+", choices=BASELINES, required=True)
    serve = sub.add_parser("serve", help="start the local HTTP server")
    serve.add_argument("--fixture", action="store_true", help="use the three offline rehearsal records")
    serve.add_argument("--dataset", choices=DATASETS, default="scifact")
    serve.add_argument("--model", default=MODEL_ID)
    serve.add_argument("--device", choices=["auto", "cuda", "mps", "cpu"], default="auto")
    serve.add_argument("--port", type=int, default=8000)
    serve.add_argument("--lazy-model", action="store_true", help="defer loading Search-R1 weights until an uncached query runs")
    args = parser.parse_args(argv)
    if args.command == "prepare":
        prepare(args.datasets, args.systems)
        return
    engine = DemoEngine.fixture() if args.fixture else DemoEngine.live(
        args.dataset, args.model, args.device, lazy_model=args.lazy_model
    )
    with ThreadingHTTPServer(("127.0.0.1", args.port), handler_for(engine)) as server:
        print(f"{engine.provenance} demo at http://127.0.0.1:{server.server_port}/", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
