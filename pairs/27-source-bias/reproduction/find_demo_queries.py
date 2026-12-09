"""Find demo queries about the bias itself (not search quality).

For every SciFact test claim, in the top 10 of each model: the pairs (both copies of a paper in the top 10)
and in how many of them the LLM copy is ranked above the human one. Uses the embeddings cached by demo_app.py.

  python find_demo_queries.py --data data/scifact --models BAAI/bge-small-en-v1.5,../models/bge-small-debias_alpha0.01
"""
import argparse, re
from pathlib import Path
import numpy as np
from source_bias import load_data, QUERY_PREFIX

ap = argparse.ArgumentParser()
ap.add_argument("--data", type=Path, required=True)
ap.add_argument("--models", required=True)
ap.add_argument("--llm", default="llama-2-7b-chat")
ap.add_argument("--min-pairs", type=int, default=3)
a = ap.parse_args()

docs, queries, qrels, _ = load_data(a.data, "0.2", a.llm, "test")
ids = list(docs)
names = [m for m in a.models.split(",") if m]
assert len(names) == 2, "give the original model first, then the fine-tuned one"

from sentence_transformers import SentenceTransformer
stats = {}
for name in names:
    f = Path("emb_cache") / (re.sub(r"[^A-Za-z0-9.-]+", "_", name) + f"_{a.llm}.npy")
    D = np.load(f) if f.exists() else None
    model = SentenceTransformer(name)
    if D is None:
        D = np.asarray(model.encode([docs[i] for i in ids], batch_size=32, normalize_embeddings=True, show_progress_bar=True), dtype=np.float32)
    prefix = QUERY_PREFIX.get(name) or (QUERY_PREFIX["BAAI/bge-small-en-v1.5"] if "bge" in name.lower() else "")
    qids = list(queries)
    Q = model.encode([prefix + queries[q] for q in qids], batch_size=64, normalize_embeddings=True)
    S = Q @ D.T
    for n, q in enumerate(qids):
        order = np.argsort(-S[n])
        top = [ids[j] for j in order[:10]]
        rank = {ids[j]: r for r, j in enumerate(order[:200])}
        papers = {d[2:] for d in top}
        pairs = [p for p in papers if ("h_" + p) in top and ("l_" + p) in top]
        llm_first = sum(rank["l_" + p] < rank["h_" + p] for p in pairs)
        stats.setdefault(q, []).append((llm_first, len(pairs)))


def show(title, rows):
    print("\n" + title)
    for q, (b, d) in rows[:8]:
        print(f"  claim {q:>5}: BGE {b[0]}/{b[1]}  ->  debias {d[0]}/{d[1]}  | {queries[q][:80]}")


ok = [(q, s) for q, s in stats.items() if s[0][1] >= a.min_pairs and s[1][1] >= a.min_pairs]
hero = sorted([r for r in ok if r[1][0][0] / r[1][0][1] >= 0.75 and r[1][1][0] / r[1][1][1] <= 0.25],
              key=lambda r: -(r[1][0][1] + r[1][1][1]))
fail = sorted([r for r in ok if r[1][1][0] / r[1][1][1] >= 0.75],
              key=lambda r: (-r[1][1][0] / r[1][1][1], -r[1][1][1]))
show("HERO candidates: BGE puts the LLM copy first in most pairs, the fine-tuned model in few", hero)
show("FAILURE candidates: the fine-tuned model still puts the LLM copy first in most pairs", fail)
