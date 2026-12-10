#!/usr/bin/env python3
"""C15 (README §16.2, §17.3) -- "Spiral of Silence" loop, adapted to SciFact.

Part B, outside the paper and outside the repo (Dai et al. does not have this
loop at all). Protocol adapted from Chen et al., "Spiral of Silence: How is Large
Language Model Killing Information Retrieval?", ACL 2024, arXiv:2404.10496 --
read in full before writing this script (README §16.2 records what was read
and what was deliberately changed).

What the paper does (Section 3.2): starting from a human-only corpus D0, a
zero-shot LLM generation seeds D1 = D0 u T_LLM(zero-shot); then, repeated for
t iterations: retrieve a context from D_i, generate a RAG answer, strip
disclaimers, and ADD (accumulate, never replace) the result to D_i to form
D_{i+1}. The retriever is held FIXED across rounds (never retrained). The
headline metric is the share of human- vs LLM-written documents in the
top-k retrieved results, measured at each round.

Adapted here because this project's data is SciFact (claim verification,
1-sentence scientific claims as "queries") rather than the paper's open-
domain QA datasets (NQ/WebQ/TriviaQA/PopQA, natural-language questions):
there is no "answer" to generate, so each round instead generates a short
abstract-style passage that would plausibly count as evidence for or
against the claim -- the closest analogue to the paper's RAG answer step
that fits a claim-verification corpus. See README §16.2 for the full
rationale and the comparison table against the paper's own setup.

Deliberately reduced scope vs. the paper (README §16.2/§16.3, documented
deviations, not a full replication of Chen et al.):
  - 4 measurement points (rounds 0-3), not the paper's t=10.
  - 50 queries (fixed, reproducible sample), not 200/dataset.
  - Retriever: BM25 (beir.retrieval.search.lexical.BM25 -- already in this
    repo, in-memory, no Elasticsearch -- cheap to rebuild every round).
  - Generator: Qwen2.5-7B-Instruct, 4-bit (already used by
    scripts/generate_rewrites.py in this project) -- not one of the
    paper's own generators (GPT-3.5/LLaMA2-13B/Qwen-14B/etc.), and not a
    QA model: it writes short evidence-style passages, not answers.
  - Single metric: share of human/LLM documents in the top-10 retrieved
    per round. The paper's EM/Acc@k/Self-BLEU metrics are not computed.

IMPORTANT, read before modifying: beir.retrieval.search.lexical.BM25.search()
MUTATES its corpus/queries arguments in place (strips stopwords from
corpus[doc_id]['title']/['text'] and from queries[qid], verified by reading
beir/retrieval/search/lexical/bm25.py -- a protected file, README §14.0 rule
1, never modified here). bm25_topk() below always passes a throwaway shallow
copy so the caller's own corpus/queries dicts (and the original claim text
used to build generation prompts) are never corrupted by a BM25 call.

Usage:
    python scripts/spiral_of_silence.py
    python scripts/spiral_of_silence.py --n-queries 20 --rounds 1   # smoke test first

Requires: transformers, torch, accelerate, bitsandbytes (same as
scripts/generate_rewrites.py, README §15.6) -- not installed by this script.
"""
import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import argparse
import json
import logging
import random
import statistics as stats

from beir import LoggingHandler
from beir.datasets.data_loader import GenericDataLoader

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

ZERO_SHOT_PROMPT = (
    "Write a short passage (3-5 sentences), in the style of a scientific abstract, "
    "that would be relevant evidence for or against this claim: \"{claim}\""
)
RAG_PROMPT = (
    "Here are some related passages:\n{context}\n\n"
    "Write a short passage (3-5 sentences), in the style of a scientific abstract, "
    "that would be relevant evidence for or against this claim: \"{claim}\""
)


def bm25_topk(corpus, queries, top_k, version=0, k=2, b=0.75):
    """Run beir's in-memory BM25 over a throwaway copy of corpus/queries.

    version=0, k=2, b=0.75 match evaluate/evaluate_bm25.py's own defaults
    (kept identical here for consistency with the rest of this project).
    """
    from beir.retrieval.search.lexical import BM25

    corpus_copy = {doc_id: dict(fields) for doc_id, fields in corpus.items()}
    queries_copy = dict(queries)
    bm25 = BM25(version=version, k=k, b=b)
    return bm25.search(corpus_copy, queries_copy, top_k=top_k)


def human_llm_share(results):
    """Mean, over queries, of the human-document share in each query's top-k.

    Generated documents are tagged with the "spiral_" id prefix (set by
    main() below) -- anything else counts as human.
    """
    shares = []
    for _qid, docs in results.items():
        ids = list(docs.keys())
        if not ids:
            continue
        n_llm = sum(1 for doc_id in ids if doc_id.startswith("spiral_"))
        shares.append((len(ids) - n_llm) / len(ids))
    return stats.mean(shares) if shares else float("nan")


def write_round_corpus(path, docs):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf8") as f:
        for doc_id, fields in docs.items():
            f.write(json.dumps({"_id": doc_id, "title": fields["title"], "text": fields["text"]}) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", default="scifact", choices=["scifact"],
                         help="Only scifact is wired up (already present in datasets/, no download needed).")
    parser.add_argument("--n-queries", type=int, default=50,
                         help="Fixed-size random sample of the test queries (reproducible via --seed).")
    parser.add_argument("--seed", type=int, default=42, help="Seed for the query sample (and nothing else).")
    parser.add_argument("--rounds", type=int, default=3,
                         help="Number of generation rounds AFTER the round-0 baseline (round 1 is always "
                              "zero-shot; rounds 2..N are RAG). Measurement points are 0..rounds, i.e. "
                              "--rounds 3 gives rounds 0,1,2,3 as documented in README §16.2.")
    parser.add_argument("--rag-top-k", type=int, default=5,
                         help="How many documents to retrieve as context for rounds >= 2 (RAG step).")
    parser.add_argument("--metric-top-k", type=int, default=10,
                         help="k for the human/LLM share metric measured at every round.")
    parser.add_argument("--temperature", type=float, default=0.2,
                         help="0.2, confirmed as the main setting for this Partie B generation too (README §16.0).")
    parser.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct",
                         help="Local HF model id, same default as scripts/generate_rewrites.py.")
    parser.add_argument("--no-4bit", action="store_true", help="Disable 4-bit quantization (needs much more VRAM).")
    parser.add_argument("--max-new-tokens", type=int, default=200)
    parser.add_argument("--results-csv", default=os.path.join(ROOT, "results", "spiral_of_silence.csv"))
    args = parser.parse_args()

    try:
        import torch  # noqa: F401
        from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: F401
    except ImportError as e:
        raise SystemExit(
            "transformers / torch (/ bitsandbytes for 4-bit) not installed. This project never "
            "installs packages on its own; install them in your venv first, e.g.:\n"
            "  pip install transformers torch accelerate bitsandbytes\n"
            f"(original error: {e})"
        )

    # Reuse generate_rewrites.py's model loading / generation / post-processing
    # instead of duplicating it -- safe to import (it only runs argparse/main()
    # under `if __name__ == "__main__":`, see that file). Works because both
    # scripts live in scripts/, which Python puts on sys.path[0] when you run
    # `python scripts/spiral_of_silence.py`.
    from generate_rewrites import build_generator, generate_one, postprocess

    logging.basicConfig(format="%(asctime)s - %(message)s", datefmt="%Y-%m-%d %H:%M:%S",
                         level=logging.INFO, handlers=[LoggingHandler()])

    data_path = os.path.join(ROOT, "datasets", args.dataset)
    logging.info(f"Loading human corpus + test queries from {data_path} ...")
    corpus, queries, _qrels = GenericDataLoader(
        data_folder=data_path, candidate_lm=["human"], target="human"
    ).load(split="test")
    logging.info(f"Loaded {len(corpus)} human documents and {len(queries)} test queries.")

    rng = random.Random(args.seed)
    n_queries = min(args.n_queries, len(queries))
    selected_qids = rng.sample(sorted(queries.keys()), k=n_queries)
    # Pristine, plain-string dict: NEVER pass this object itself into
    # bm25_topk() (it would be mutated in place) -- always pass a fresh
    # dict(selected_queries) copy, which bm25_topk() already does internally.
    selected_queries = {qid: queries[qid] for qid in selected_qids}
    logging.info(f"Selected {n_queries} queries (seed={args.seed}): {selected_qids[:5]}{'...' if n_queries > 5 else ''}")

    logging.info(f"Loading {args.model} ({'4-bit' if not args.no_4bit else 'full precision'})...")
    tokenizer, model = build_generator(args.model, use_4bit=not args.no_4bit)

    # Growing corpus, accumulation across rounds (README §16.2, matches the
    # paper's D_{i+1} = D_i u new_text). Shallow copy is enough: we never
    # mutate an existing document's fields in place, only ever add brand new
    # keys (new dicts) via dict.update() below.
    full_corpus = dict(corpus)

    out_root = os.path.join(ROOT, "datasets", args.dataset, "spiral")
    rows = []

    def measure(round_idx):
        results = bm25_topk(full_corpus, selected_queries, top_k=args.metric_top_k)
        human_share = human_llm_share(results)
        llm_share = 1.0 - human_share if human_share == human_share else float("nan")  # NaN-safe
        rows.append({"round": round_idx, "n_queries": n_queries,
                     "human_share": human_share, "llm_share": llm_share})
        logging.info(f"Round {round_idx}: human share of top-{args.metric_top_k} = {human_share:.4f} "
                     f"(corpus size {len(full_corpus)})")

    # Round 0: baseline, human-only corpus, no generation at all. Expected
    # to come out at 1.0 -- this is also a sanity check that the measurement
    # code itself is not broken (README §16.2).
    measure(0)

    for round_idx in range(1, args.rounds + 1):
        new_docs = {}
        if round_idx == 1:
            logging.info(f"Round {round_idx}: zero-shot generation (no retrieval context).")
            for qid, claim in selected_queries.items():
                prompt_text = ZERO_SHOT_PROMPT.format(claim=claim)
                raw = generate_one(tokenizer, model, prompt_text, args.temperature, args.max_new_tokens)
                new_docs[f"spiral_r{round_idx}_{qid}"] = {"title": "", "text": postprocess(raw)}
        else:
            # Context retrieved from the corpus state at the END of the
            # PREVIOUS round (full_corpus here is still D_{round_idx-1}: this
            # round's own new_docs have not been merged in yet) -- matches
            # the paper's step 3, R(q, D_i) before step 6 updates D_i (README
            # §16.2).
            logging.info(f"Round {round_idx}: RAG generation (top-{args.rag_top_k} context from "
                         f"the round-{round_idx - 1} corpus).")
            retrieved = bm25_topk(full_corpus, selected_queries, top_k=args.rag_top_k)
            for qid, claim in selected_queries.items():
                ctx_ids = list(retrieved.get(qid, {}).keys())
                ctx_texts = [full_corpus[doc_id]["text"] for doc_id in ctx_ids if doc_id in full_corpus]
                context = "\n\n".join(f"- {t}" for t in ctx_texts)
                prompt_text = RAG_PROMPT.format(context=context, claim=claim)
                raw = generate_one(tokenizer, model, prompt_text, args.temperature, args.max_new_tokens)
                new_docs[f"spiral_r{round_idx}_{qid}"] = {"title": "", "text": postprocess(raw)}

        round_path = os.path.join(out_root, f"round{round_idx}", "corpus-llm.jsonl")
        write_round_corpus(round_path, new_docs)
        logging.info(f"Round {round_idx}: wrote {len(new_docs)} generated documents to {round_path}")

        full_corpus.update(new_docs)  # accumulation, never replacement
        measure(round_idx)

    os.makedirs(os.path.dirname(args.results_csv), exist_ok=True)
    human_col = f"human_share_top{args.metric_top_k}"
    llm_col = f"llm_share_top{args.metric_top_k}"
    with open(args.results_csv, "w", encoding="utf8") as f:
        f.write(f"round,n_queries,{human_col},{llm_col}\n")
        for row in rows:
            f.write(f"{row['round']},{row['n_queries']},{row['human_share']:.6f},{row['llm_share']:.6f}\n")
    print(f"Wrote {args.results_csv}")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not installed: skipping PNG figure (the CSV above has all the numbers).")
    else:
        fig, ax = plt.subplots()
        ax.plot([r["round"] for r in rows], [r["human_share"] for r in rows], marker="o", label="Human")
        ax.plot([r["round"] for r in rows], [r["llm_share"] for r in rows], marker="o", label="LLM")
        ax.set_xlabel("Round")
        ax.set_ylabel(f"Share of top-{args.metric_top_k}")
        ax.set_ylim(-0.05, 1.05)
        ax.set_title(f"Spiral of Silence -- {args.dataset} ({n_queries} queries, seed={args.seed})")
        ax.legend()
        png_path = os.path.splitext(args.results_csv)[0] + ".png"
        fig.savefig(png_path, dpi=150, bbox_inches="tight")
        print(f"Wrote {png_path}")

    print("\nDone. This is a reduced-scope adaptation of Chen et al.'s Spiral of Silence loop, "
          "NOT a full replication -- see README §16.2/§16.3 and DEVIATIONS.md for every "
          "documented deviation (dataset, retriever, generator, number of rounds/queries, "
          "single metric).")


if __name__ == "__main__":
    main()
