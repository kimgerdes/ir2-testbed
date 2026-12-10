"""Live demo: one query, the mixed SciFact corpus, and where each retriever puts the human and the LLM copy.

  python demo.py --data data/scifact --query "0-dimensional biomaterials lack inductive properties."
  python demo.py --data data/scifact --qid 1          # a SciFact test query by id
Prints the top 5 of each retriever with [HUMAN] / [LLM] tags and the rank of both copies of the
labelled document.
"""
import argparse, json
from pathlib import Path
import numpy as np
from source_bias import load_data, bm25_run, QUERY_PREFIX

ap = argparse.ArgumentParser()
ap.add_argument("--data", type=Path, required=True)
ap.add_argument("--query")
ap.add_argument("--qid")
ap.add_argument("--models", default="BAAI/bge-small-en-v1.5", help="comma-separated dense models")
ap.add_argument("--llm", default="llama-2-7b-chat")
a = ap.parse_args()

docs, queries, qrels, _ = load_data(a.data, "0.2", a.llm)
if a.qid:
    text, gold = queries[a.qid], set(qrels[a.qid])
else:
    text, gold = a.query, set()
q = {"demo": text}

runs = {"BM25": bm25_run(docs, q, k=len(docs))["demo"]}
cache = Path("emb_cache"); cache.mkdir(exist_ok=True)
ids = list(docs)
for name in [m for m in a.models.split(",") if m]:
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer(name, trust_remote_code=True)
    model.max_seq_length = 512
    import torch
    if torch.cuda.is_available():
        model.half()  # 2-3x faster on a T4, enough precision for a live demo
    f = cache / (name.replace("/", "_") + f"_{a.llm}.npy")
    if f.exists():
        d_emb = np.load(f)
    else:  # first call encodes the corpus once, later queries are instant
        d_emb = model.encode([docs[i] for i in ids], batch_size=32, normalize_embeddings=True, show_progress_bar=True)
        d_emb = np.asarray(d_emb, dtype=np.float32); np.save(f, d_emb)
    kw = {"prompt_name": "query"} if "Qwen3-Embedding" in name else {}
    prefix = QUERY_PREFIX.get(name) or (QUERY_PREFIX["BAAI/bge-small-en-v1.5"] if "bge" in name.lower() else "")
    q_emb = model.encode([prefix + text], normalize_embeddings=True, **kw)[0]
    sc = d_emb @ q_emb
    runs[name.split("/")[-1]] = {ids[j]: float(sc[j]) for j in np.argsort(-sc)}

print(f"\nQUERY: {text}\n")
for name, run in runs.items():
    ranked = list(run)
    print(f"--- {name}")
    for r, d in enumerate(ranked[:5], 1):
        tag = "HUMAN" if d.startswith("h_") else "LLM  "
        star = " *" if d[2:] in gold else ""
        print(f"  {r}. [{tag}] {docs[d][:90]}...{star}")
    for g in sorted(gold):
        print(f"  labelled doc {g}: human copy at rank {ranked.index('h_' + g) + 1}, "
              f"LLM copy at rank {ranked.index('l_' + g) + 1}")
    print()
