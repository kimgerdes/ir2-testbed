#!/usr/bin/env python3
"""C14 (README §16.1, §17.2) -- "meaning check" for a locally-generated LLM
rewrite corpus (NFCorpus/ArguAna via scripts/generate_rewrites.py, or any
other dataset/tag that follows the same datasets/<dataset>/<temperature>/
corpus-<tag>.jsonl convention, e.g. scifact + a custom tag).

The paper's own released rewrites (llama-2-7b-chat, gpt-3.5-turbo-0613,
already shipped in datasets/scifact and datasets/nq320k) settle the general
question of whether a rewrite keeps the meaning of the original -- that is
not re-litigated here. This script exists specifically to check OUR OWN
rewrites (produced locally with Qwen2.5-7B-Instruct, a different model from
the paper's -- see generate_rewrites.py's docstring and DEVIATIONS.md),
since there is no a priori guarantee they behave the same way.

Two numbers, as requested (README §16.0 point 2 -- a number, not just a
sentence):
  1. Mean cosine similarity between each human document and its rewrite,
     embedded with a generic semantic-similarity model (NOT one of this
     project's retrieval backbones -- deliberately a different, standard
     choice for this kind of check, see README §16.1).
  2. Mean length ratio (rewrite / original), in words (str.split()).

Plus a handful of (human, rewrite) pairs written to a plain-text file for a
manual spot check -- a cosine similarity number alone can hide a rewrite
that kept the vocabulary but inverted the meaning (e.g. negation), which is
exactly the kind of error a human spot check catches and a single average
number cannot.

Usage:
    python scripts/check_rewrite_meaning.py --dataset nfcorpus --temperature 0.2 \\
        --candidate-lm qwen2.5-7b-instruct

Requires: sentence-transformers (already needed by this project, §4/§15.0).
This script never installs anything itself.
"""
import argparse
import json
import os
import random
import statistics as stats

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Deliberately NOT one of this project's retrieval backbones (ANCE/TAS-B/
# Contriever/BGE) -- those are tuned for ranking, not for general semantic
# similarity. all-MiniLM-L6-v2 is the standard, widely-used default for
# exactly this kind of similarity check.
DEFAULT_EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


def load_jsonl_by_id(path):
    docs = {}
    with open(path, encoding="utf8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            d = json.loads(line)
            docs[d["_id"]] = d
    return docs


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", required=True,
                         help="Folder name under datasets/, e.g. nfcorpus, arguana, scifact.")
    parser.add_argument("--temperature", type=float, default=0.2,
                         help="Matches the <temperature>/ subfolder generate_rewrites.py wrote the rewrite corpus into.")
    parser.add_argument("--candidate-lm", required=True,
                         help="Tag of the rewrite corpus to check, e.g. qwen2.5-7b-instruct "
                              "(reads datasets/<dataset>/<temperature>/corpus-<candidate-lm>.jsonl).")
    parser.add_argument("--embedding-model", default=DEFAULT_EMBEDDING_MODEL,
                         help="HuggingFace/sentence-transformers model id used only for this meaning check "
                              "(not a retrieval backbone -- see module docstring).")
    parser.add_argument("--n-examples", type=int, default=5,
                         help="Number of (human, rewrite) pairs to dump for manual spot-checking.")
    parser.add_argument("--seed", type=int, default=42,
                         help="Fixed seed for which documents are sampled into the spot-check file (reproducible).")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--results-dir", default=os.path.join(ROOT, "results"))
    args = parser.parse_args()

    try:
        from sentence_transformers import SentenceTransformer
    except ImportError as e:
        raise SystemExit(
            "sentence-transformers not installed. This project never installs packages on "
            "its own; install it in your venv first, e.g.:\n  pip install sentence-transformers\n"
            f"(original error: {e})"
        )

    human_path = os.path.join(ROOT, "datasets", args.dataset, "corpus-human.jsonl")
    rewrite_path = os.path.join(
        ROOT, "datasets", args.dataset, str(args.temperature), f"corpus-{args.candidate_lm}.jsonl"
    )
    for p in (human_path, rewrite_path):
        if not os.path.exists(p):
            raise SystemExit(f"File not found: {p} -- run scripts/generate_rewrites.py first (README §17.1/§17.2).")

    print(f"Loading human corpus from {human_path} ...")
    human_docs = load_jsonl_by_id(human_path)
    print(f"Loading rewrite corpus from {rewrite_path} ...")
    rewrite_docs = load_jsonl_by_id(rewrite_path)

    # Pairs matched by _id (both corpora share the same _id per document,
    # same convention as every other LLM corpus in this project -- README §3.1).
    common_ids = sorted(set(human_docs) & set(rewrite_docs))
    missing_human = sorted(set(rewrite_docs) - set(human_docs))
    missing_rewrite = sorted(set(human_docs) - set(rewrite_docs))
    if missing_human:
        print(f"WARNING: {len(missing_human)} rewrite ids have no matching human document (ignored).")
    if missing_rewrite:
        print(f"WARNING: {len(missing_rewrite)} human ids have no matching rewrite (ignored, "
              f"check --max-docs was not used when generating, or generation did not finish).")
    if not common_ids:
        raise SystemExit("No matching (human, rewrite) _id pairs found -- cannot compute anything.")
    print(f"{len(common_ids)} matched (human, rewrite) pairs.")

    human_texts = [human_docs[i]["text"] for i in common_ids]
    rewrite_texts = [rewrite_docs[i]["text"] for i in common_ids]

    # 1) Length ratio (words, str.split() -- same tokenization already used
    # elsewhere in this project for a quick length check, e.g. README §3.1).
    length_ratios = []
    for h, r in zip(human_texts, rewrite_texts):
        h_len = len(h.split())
        r_len = len(r.split())
        if h_len == 0:
            continue
        length_ratios.append(r_len / h_len)
    mean_length_ratio = stats.mean(length_ratios)
    std_length_ratio = stats.pstdev(length_ratios) if len(length_ratios) > 1 else 0.0

    # 2) Cosine similarity, embeddings computed once for each side.
    print(f"Loading embedding model {args.embedding_model} ...")
    model = SentenceTransformer(args.embedding_model)
    print("Encoding human documents...")
    human_emb = model.encode(human_texts, batch_size=args.batch_size, show_progress_bar=True, convert_to_tensor=True)
    print("Encoding rewrites...")
    rewrite_emb = model.encode(rewrite_texts, batch_size=args.batch_size, show_progress_bar=True, convert_to_tensor=True)

    # Only the matched pair human[i]/rewrite[i] is needed, never the full
    # NxN cross-similarity matrix (which would be wasteful in memory for a
    # corpus the size of ArguAna, ~8.6k docs) -- normalize then dot product
    # row-by-row instead of computing a full similarity matrix and taking
    # its diagonal.
    human_emb = human_emb / human_emb.norm(dim=1, keepdim=True)
    rewrite_emb = rewrite_emb / rewrite_emb.norm(dim=1, keepdim=True)
    sims = (human_emb * rewrite_emb).sum(dim=1).tolist()
    mean_sim = stats.mean(sims)
    std_sim = stats.pstdev(sims) if len(sims) > 1 else 0.0

    print("\n=== Meaning check: "
          f"{args.dataset} / human vs {args.candidate_lm} (temperature={args.temperature}) ===")
    print(f"  Pairs checked:              {len(common_ids)}")
    print(f"  Mean cosine similarity:     {mean_sim:.4f} (std {std_sim:.4f})")
    print(f"  Mean length ratio (rw/orig): {mean_length_ratio:.4f} (std {std_length_ratio:.4f})")

    # Per-document CSV (stdlib only, no new dependency -- same convention as
    # scripts/make_figures.py: always write the numbers, plotting is extra).
    os.makedirs(args.results_dir, exist_ok=True)
    csv_path = os.path.join(
        args.results_dir, f"meaning_check_{args.dataset}_{args.candidate_lm}.csv"
    )
    with open(csv_path, "w", encoding="utf8") as f:
        f.write("doc_id,cosine_similarity,length_ratio,human_len_words,rewrite_len_words\n")
        for doc_id, sim, h, r in zip(common_ids, sims, human_texts, rewrite_texts):
            h_len = len(h.split())
            r_len = len(r.split())
            ratio = r_len / h_len if h_len else float("nan")
            f.write(f"{doc_id},{sim:.6f},{ratio:.6f},{h_len},{r_len}\n")
    print(f"Per-document numbers written to {csv_path}")

    # Summary line, appended (not overwritten) so multiple datasets/tags
    # accumulate into one place to compare at a glance.
    summary_path = os.path.join(args.results_dir, "meaning_check_summary.csv")
    write_header = not os.path.exists(summary_path)
    with open(summary_path, "a", encoding="utf8") as f:
        if write_header:
            f.write("dataset,candidate_lm,temperature,n_pairs,mean_cosine_similarity,"
                    "std_cosine_similarity,mean_length_ratio,std_length_ratio\n")
        f.write(f"{args.dataset},{args.candidate_lm},{args.temperature},{len(common_ids)},"
                f"{mean_sim:.6f},{std_sim:.6f},{mean_length_ratio:.6f},{std_length_ratio:.6f}\n")
    print(f"Summary line appended to {summary_path}")

    # Manual spot check: a fixed, reproducible random sample (seed), written
    # as plain text for easy reading (not CSV -- this one is for eyeballing).
    rng = random.Random(args.seed)
    sample_ids = rng.sample(common_ids, k=min(args.n_examples, len(common_ids)))
    examples_path = os.path.join(
        args.results_dir, f"meaning_check_{args.dataset}_{args.candidate_lm}_examples.txt"
    )
    with open(examples_path, "w", encoding="utf8") as f:
        f.write(f"Manual spot-check examples -- {args.dataset} / human vs {args.candidate_lm} "
                f"(temperature={args.temperature}), seed={args.seed}\n")
        f.write("=" * 80 + "\n")
        for doc_id in sample_ids:
            sim = sims[common_ids.index(doc_id)]
            f.write(f"\n--- _id={doc_id}  (cosine similarity={sim:.4f}) ---\n")
            f.write(f"[HUMAN]\n{human_docs[doc_id]['text']}\n")
            f.write(f"\n[REWRITE]\n{rewrite_docs[doc_id]['text']}\n")
            f.write("-" * 80 + "\n")
    print(f"{len(sample_ids)} spot-check examples written to {examples_path} -- read them by eye "
          "before trusting the averages above (DEVIATIONS.md / README §16.1).")


if __name__ == "__main__":
    main()
