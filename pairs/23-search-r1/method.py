"""Run the pinned Search-R1 ranking method over the IR2 testbed."""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict
from pathlib import Path
from tempfile import NamedTemporaryFile

from search_r1 import (
    MODEL_ID,
    MODEL_REVISION,
    AgentConfig,
    BM25Retriever,
    GenerationBackend,
    ScriptedBackend,
    TransformersBackend,
    run_search_agent,
)

PAIR = Path(__file__).resolve().parent
ROOT = PAIR.parents[1]
DATASETS = ("scifact", "nfcorpus", "arguana")
SMOKE_EXIT = 3

FIXTURE_CORPUS = {
    "fixture-otter": {"title": "River otters", "text": "River otters hunt fish and crayfish."},
    "fixture-heron": {"title": "Herons", "text": "Herons wade in wetlands and hunt fish."},
    "fixture-marsh": {"title": "Marshes", "text": "Marshes are wetland habitats."},
}
FIXTURE_QUERIES = {
    "fixture-1": "What do river otters eat?",
    "fixture-2": "Where do herons hunt?",
}
FIXTURE_ACTIONS = ("<search>wetland habitats</search>", "<answer>Fixture answer.</answer>")

# Batch decoding: greedy and bounded, so a full run is reproducible without a seed.
BATCH_CONFIG = AgentConfig(max_new_tokens=256, temperature=0.0)

Ranking = Mapping[str, float]
Run = dict[str, dict[str, float]]
Corpus = Mapping[str, Mapping[str, str]]
Queries = Mapping[str, str]


def save_atomic(run: Mapping[str, Ranking], path: Path) -> None:
    """Serialize a checkpoint next to its destination and atomically replace it."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    stream = NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=path.parent, prefix=f".{path.name}.", suffix=".tmp", delete=False
    )
    temporary = Path(stream.name)
    try:
        with stream:
            json.dump(run, stream, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def _unique_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("duplicate JSON key")
    return result


def load_resume(path: Path, queries: Queries, corpus: Corpus) -> Run:
    """Load a checkpoint with known query/document IDs and finite numeric scores."""
    path = Path(path)
    try:
        with path.open(encoding="utf-8") as stream:
            raw = json.load(stream, object_pairs_hook=_unique_object)
        if not isinstance(raw, dict):
            raise ValueError("expected a query-to-ranking object")
        run: Run = {}
        for qid, ranking in raw.items():
            if qid not in queries:
                raise ValueError(f"unknown query ID {qid!r}")
            if not isinstance(ranking, dict):
                raise ValueError(f"expected a document-to-score object for {qid!r}")
            scores = {}
            for docid, score in ranking.items():
                if docid not in corpus:
                    raise ValueError(f"unknown document ID {docid!r} for {qid!r}")
                if type(score) not in (int, float) or not math.isfinite(score):
                    raise ValueError(f"expected a finite numeric score for {qid!r}/{docid!r}")
                scores[docid] = float(score)
            run[qid] = scores
        return run
    except FileNotFoundError:
        return {}
    except (ValueError, OverflowError) as exc:
        raise ValueError(f"Invalid checkpoint {path}: {exc}") from exc


def validate_complete(run: Mapping[str, Ranking], queries: Queries) -> None:
    """Require exactly the expected query IDs before reporting completion."""
    missing = [qid for qid in queries if qid not in run]
    unexpected = [qid for qid in run if qid not in queries]
    if missing or unexpected:
        raise ValueError(
            f"Incomplete run: {len(missing)} missing query IDs {missing[:3]}, "
            f"{len(unexpected)} unexpected query IDs {unexpected[:3]}"
        )


def _reject_trace_constant(value: str) -> None:
    raise ValueError(f"invalid JSON constant {value}")


def _repair_trace_tail(path: Path) -> None:
    """Check existing trace rows and repair only the last physical line."""
    try:
        stream = path.open("r+b")
    except FileNotFoundError:
        return

    with stream:
        for line_number, line in enumerate(stream, 1):
            start = stream.tell() - len(line)
            try:
                record = json.loads(line.decode("utf-8"), parse_constant=_reject_trace_constant)
                if not isinstance(record, dict):
                    raise ValueError("expected a JSON object")
            except ValueError as exc:
                if stream.read(1):
                    raise ValueError(f"Invalid trace {path}, line {line_number}: {exc}") from exc
                stream.truncate(start)
                break
            if not line.endswith(b"\n"):
                stream.write(b"\n")
                break
        else:
            return

        stream.flush()
        os.fsync(stream.fileno())


def _append_trace(path: Path, record: dict) -> None:
    line = json.dumps(record, ensure_ascii=False, allow_nan=False)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as stream:
        stream.write(line + "\n")
        stream.flush()
        os.fsync(stream.fileno())


def run_dataset(
    dataset: str,
    corpus: Corpus,
    queries: Queries,
    backend: GenerationBackend,
    runs_dir: Path,
    on_query: Callable[[str], None] | None = None,
    *,
    trace_dir: Path | None = None,
    resume: bool = True,
    limit: int | None = None,
    config: AgentConfig = AgentConfig(),
) -> Run:
    """Rank selected queries and checkpoint each result in dataset order."""
    if limit is not None and limit < 1:
        raise ValueError("Query limit must be positive")
    selected = queries if limit is None else dict(list(queries.items())[:limit])
    kind = "fixture" if backend.provenance == "fixture" else "full" if limit is None else "smoke"
    stem = dataset if kind == "full" else f"{dataset}.{kind}"
    runs_dir = Path(runs_dir)
    run_path = runs_dir / f"{stem}.json"
    trace_path = Path(trace_dir if trace_dir is not None else runs_dir.parent / "traces") / f"{stem}.jsonl"
    if not resume and (run_path.exists() or trace_path.exists()):
        raise ValueError(f"Artifacts already exist for {stem}. Use --resume or new output directories.")
    run = load_resume(run_path, selected, corpus) if resume else {}
    if resume:
        _repair_trace_tail(trace_path)
    missing = [qid for qid in selected if qid not in run]
    if missing:
        retriever = BM25Retriever(corpus)

    for qid in missing:
        question = selected[qid]
        started = time.monotonic()
        result = run_search_agent(question, retriever, backend, config)
        run[qid] = dict(result.ranking)
        # Flush the trace first so a completed checkpoint always has its trace.
        _append_trace(trace_path, {
            "dataset": dataset,
            "qid": qid,
            "question": question,
            "provenance": result.provenance,
            "run_type": kind,
            "model": getattr(backend, "model", None),
            "revision": getattr(backend, "revision", None),
            "device": getattr(backend, "device", None),
            "dtype": getattr(backend, "dtype", None),
            "chat_template": getattr(backend, "chat_template", None),
            "config": asdict(config),
            "latency_ms": (time.monotonic() - started) * 1000,
            "answer": result.answer,
            "stop_reason": result.stop_reason,
            "events": [asdict(event) for event in result.events],
        })
        run = {query_id: run[query_id] for query_id in selected if query_id in run}
        save_atomic(run, run_path)
        if on_query is not None:
            on_query(qid)

    ordered = {qid: run[qid] for qid in selected if qid in run}
    if list(ordered) != list(run) or not run_path.exists():
        save_atomic(ordered, run_path)
    validate_complete(ordered, selected)
    return ordered


def _load_live_dataset(dataset: str) -> tuple[Corpus, Queries]:
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    import testbed

    corpus, queries, _ = testbed.load(dataset)
    del _
    return corpus, queries


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", nargs="+", choices=DATASETS, default=DATASETS)
    parser.add_argument("--model", default=MODEL_ID, help="pinned model ID or its local Hub cache snapshot")
    parser.add_argument("--revision", default=MODEL_REVISION, help="pinned checkpoint revision")
    parser.add_argument("--chat-template", choices=("auto", "on", "off"), default="auto",
                        help="auto: raw prompt for Base checkpoints, chat template for Instruct ones")
    parser.add_argument("--device", choices=("auto", "cuda", "mps", "cpu"), default="auto")
    parser.add_argument("--runs-dir", type=Path, default=PAIR / "runs")
    parser.add_argument("--trace-dir", type=Path, default=PAIR / "traces")
    parser.add_argument("--resume", action="store_true", help="skip queries already saved in a compatible checkpoint")
    parser.add_argument("--limit", type=int, help="smoke only: select the first N queries per dataset")
    parser.add_argument("--fixture", action="store_true", help="run synthetic queries with scripted generation")
    parser.epilog = "Exit 0 indicates a full live run. Exit 3 indicates a successful nonofficial smoke run."
    args = parser.parse_args(argv)
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")

    try:
        if not args.fixture:
            backend = TransformersBackend(args.model, args.revision, args.device, chat_template=args.chat_template)
        for dataset in dict.fromkeys(args.datasets):
            if args.fixture:
                corpus, queries = FIXTURE_CORPUS, FIXTURE_QUERIES
                backend = ScriptedBackend(FIXTURE_ACTIONS * len(queries))
            else:
                corpus, queries = _load_live_dataset(dataset)
            print(f"{dataset}: ranking", flush=True)

            def progress(qid: str) -> None:
                print(f"{dataset}: saved {qid}", flush=True)

            run = run_dataset(
                dataset, corpus, queries, backend, args.runs_dir, progress,
                trace_dir=args.trace_dir, resume=args.resume, limit=args.limit, config=BATCH_CONFIG,
            )
            outcome = "fixture smoke" if args.fixture else "live smoke" if args.limit is not None else "complete live"
            print(f"{dataset}: {outcome} ({len(run)}/{len(queries)} queries)", flush=True)
    except (ImportError, LookupError, OSError, RuntimeError, ValueError) as exc:
        print(f"Search-R1 {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1

    return SMOKE_EXIT if args.fixture or args.limit is not None else 0


if __name__ == "__main__":
    raise SystemExit(main())
