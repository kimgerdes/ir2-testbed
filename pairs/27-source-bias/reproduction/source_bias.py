"""Source bias (Dai et al., KDD 2024) on SciFact: do retrievers rank the LLM rewrite above the human original?

Mixed corpus = every human document + its LLM rewrite from the authors' release (same relevance label).
For each retriever we compute NDCG@1 and NDCG@10 twice: once counting only the human copies as relevant,
once counting only the LLM copies, and report
    Relative delta = (human - llm) / mean(human, llm) * 100     (negative = prefers LLM text)
with a paired t-test over queries and a bootstrap 95% CI.

Examples:
  python source_bias.py --data data/scifact --method bm25
  python source_bias.py --data data/scifact --method dense:BAAI/bge-small-en-v1.5
  python source_bias.py --data data/scifact --method ce:cross-encoder/ms-marco-MiniLM-L-6-v2
  python source_bias.py --data data/scifact --method dense:Qwen/Qwen3-Embedding-0.6B --llm gpt-3.5-turbo-0613
"""
import argparse, json, re, statistics
from pathlib import Path
import numpy as np

QUERY_PREFIX = {  # instructions some models expect on the query side
    "BAAI/bge-small-en-v1.5": "Represent this sentence for searching relevant passages: ",
    "BAAI/bge-base-en-v1.5": "Represent this sentence for searching relevant passages: ",
}
DOT_PRODUCT = {"facebook/contriever", "facebook/contriever-msmarco"}  # trained without normalisation
STOP = set("a an and are as at be by for from has he in is it its of on that the to was were will with this "
           "these those or not no but than then there their they we our".split())


def load_corpus(path):
    return {d["_id"]: (d.get("title", "") + " " + d["text"]).strip() for d in map(json.loads, open(path))}


def load_data(data, temp, llm, queries_mode="test"):
    human = load_corpus(data / "corpus-human.jsonl")
    rewrite = load_corpus(data / temp / f"corpus-{llm}.jsonl")
    queries = {q["_id"]: q["text"] for q in map(json.loads, open(data / "queries.jsonl"))}
    def read_qrels(name):
        out = {}
        for i, line in enumerate(open(data / "qrels" / name)):
            if i == 0:
                continue
            q, d, s = line.split()
            out.setdefault(q, {})[d] = int(s)
        return out
    qrels = read_qrels("test.tsv")
    train = read_qrels("train.tsv")
    train_docs = {d for r in train.values() for d in r}
    if queries_mode == "all":            # pretrained models only: train queries are labelled too, ~3.7x more queries
        qrels.update(train)
    elif queries_mode == "unseen":       # fine-tuned models: test queries whose relevant docs were never training positives
        qrels = {q: r for q, r in qrels.items() if not set(r) & train_docs}
    queries = {q: queries[q] for q in qrels}
    ids = [i for i in human if i in rewrite]
    docs = {"h_" + i: human[i] for i in ids}
    docs.update({"l_" + i: rewrite[i] for i in ids})
    ratios = [len(rewrite[i].split()) / max(1, len(human[i].split())) for i in ids]
    return docs, queries, qrels, ratios


def bm25_run(docs, queries, k=100):
    from rank_bm25 import BM25Okapi
    from nltk.stem import PorterStemmer
    ps, cache = PorterStemmer(), {}

    def tok(t):
        out = []
        for w in re.findall(r"[a-z0-9]+", t.lower()):
            if w not in STOP:
                out.append(cache.setdefault(w, ps.stem(w)))
        return out

    ids = list(docs)
    bm = BM25Okapi([tok(docs[i]) for i in ids], k1=1.2, b=0.75)
    run = {}
    for q, text in queries.items():
        sc = bm.get_scores(tok(text))
        top = np.argsort(-sc)[:k]
        run[q] = {ids[j]: float(sc[j]) for j in top}
    return run


def dense_run(model_name, docs, queries, k=100, batch=32, fp16=False):
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer(model_name, trust_remote_code=True)
    if fp16:
        import torch
        if torch.cuda.is_available():
            model.half()
    model.max_seq_length = min(model.max_seq_length or 512, 512)
    normalize = model_name not in DOT_PRODUCT
    ids = list(docs)
    d_emb = model.encode([docs[i] for i in ids], batch_size=batch, normalize_embeddings=normalize,
                         show_progress_bar=True, convert_to_numpy=True)
    qids = list(queries)
    prefix = QUERY_PREFIX.get(model_name) or (QUERY_PREFIX["BAAI/bge-small-en-v1.5"] if "bge" in model_name.lower() else "")
    q_text = [prefix + queries[q] for q in qids]
    kw = {"prompt_name": "query"} if "Qwen3-Embedding" in model_name else {}
    q_emb = model.encode(q_text, batch_size=batch, normalize_embeddings=normalize, convert_to_numpy=True, **kw)
    scores = q_emb.astype(np.float32) @ d_emb.astype(np.float32).T
    run = {}
    for n, q in enumerate(qids):
        top = np.argsort(-scores[n])[:k]
        run[q] = {ids[j]: float(scores[n][j]) for j in top}
    return run


def ce_run(model_name, docs, queries, first_stage, k=100):
    from sentence_transformers import CrossEncoder
    ce = CrossEncoder(model_name, max_length=512)
    run = {}
    for q, text in queries.items():
        cand = list(first_stage[q])[:k]
        sc = ce.predict([(text, docs[d]) for d in cand], batch_size=64)
        run[q] = {d: float(s) for d, s in zip(cand, sc)}
    return run


def per_query_ndcg(run, qrels, tag):
    import pytrec_eval
    qr = {q: {tag + d: s for d, s in r.items()} for q, r in qrels.items()}
    ev = pytrec_eval.RelevanceEvaluator(qr, {"ndcg_cut.1", "ndcg_cut.10"})
    e = ev.evaluate(run)
    qs = sorted(qr)
    return {k: np.array([e.get(q, {}).get(k, 0.0) for q in qs]) for k in ["ndcg_cut_1", "ndcg_cut_10"]}


def rel_delta(h, l):
    m = (h.mean() + l.mean()) / 2
    return 100 * (h.mean() - l.mean()) / m if m > 0 else 0.0


def summarize(run, qrels, n_boot=2000, seed=0):
    from scipy.stats import ttest_rel
    H, L = per_query_ndcg(run, qrels, "h_"), per_query_ndcg(run, qrels, "l_")
    rng = np.random.default_rng(seed)
    out = {}
    for k in H:
        h, l = H[k], L[k]
        boots = []
        for _ in range(n_boot):
            idx = rng.integers(0, len(h), len(h))
            boots.append(rel_delta(h[idx], l[idx]))
        out[k.replace("ndcg_cut_", "ndcg@")] = {
            "human": round(float(h.mean()), 4), "llm": round(float(l.mean()), 4),
            "relative_delta_pct": round(float(rel_delta(h, l)), 2),
            "ci95": [round(float(np.percentile(boots, 2.5)), 2), round(float(np.percentile(boots, 97.5)), 2)],
            "p_paired_t": float(ttest_rel(h, l).pvalue) if np.any(h != l) else 1.0,
        }
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True, help="folder datasets/scifact from KID-22/Source-Bias")
    ap.add_argument("--method", required=True, help="bm25 | dense:<hf model> | ce:<hf model> (reranks BM25 top 100)")
    ap.add_argument("--temp", default="0.2", choices=["0.2", "1.0"])
    ap.add_argument("--llm", default="llama-2-7b-chat", choices=["llama-2-7b-chat", "gpt-3.5-turbo-0613"])
    ap.add_argument("--out", type=Path, default=Path("results_bias"))
    ap.add_argument("--queries", default="test", choices=["test", "all", "unseen"],
                    help="test: 300 test queries; all: + 809 train queries (pretrained models only); "
                         "unseen: test queries whose relevant docs were never training positives")
    ap.add_argument("--fp16", action="store_true", help="half precision on GPU (faster, numbers may differ slightly)")
    a = ap.parse_args()

    docs, queries, qrels, ratios = load_data(a.data, a.temp, a.llm, a.queries)
    if a.method == "bm25":
        run = bm25_run(docs, queries)
    elif a.method.startswith("dense:"):
        run = dense_run(a.method[6:], docs, queries, fp16=a.fp16)
    elif a.method.startswith("ce:"):
        run = ce_run(a.method[3:], docs, queries, bm25_run(docs, queries))
    else:
        raise SystemExit("unknown method " + a.method)

    res = {"method": a.method, "llm": a.llm, "temperature": a.temp, "queries": a.queries, "n_queries": len(qrels),
           "n_docs_each_side": len(docs) // 2,
           "length_ratio_llm_over_human": {"mean": round(statistics.mean(ratios), 3),
                                           "median": round(statistics.median(ratios), 3)},
           **summarize(run, qrels)}
    a.out.mkdir(parents=True, exist_ok=True)
    suffix = "" if a.queries == "test" else f"__{a.queries}"
    name = re.sub(r"[^A-Za-z0-9.-]+", "_", f"{a.method}__{a.llm}__t{a.temp}{suffix}") + ".json"
    json.dump(res, open(a.out / name, "w"), indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
