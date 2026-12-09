"""Source bias on NFCorpus or ArguAna with René's 300 Qwen2.5 rewrites, same measure as our SciFact results.

Mixed corpus: the 300 rewritten documents, each twice (human original + Qwen2.5-7B rewrite, same label).
Queries: every NFCorpus query (test, dev and train qrels; the retrievers are not trained on NFCorpus)
with at least one relevant document among the 300. Output: Relative Delta NDCG@1/@10, bootstrap CI, paired t-test.

  python nfcorpus_bias.py --data datasets/nfcorpus --script path/to/source_bias.py
  python nfcorpus_bias.py --data datasets/arguana --script path/to/source_bias.py --out results/arguana_source_bias.json
"""
import argparse, importlib.util, json, sys
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--data", type=Path, default=Path("datasets/nfcorpus"))
ap.add_argument("--script", type=Path, default=Path("source_bias.py"))
ap.add_argument("--rewrites", default="0.2/corpus-qwen2.5-7b-instruct.jsonl")
ap.add_argument("--methods", default="bm25,dense:BAAI/bge-small-en-v1.5,dense:sentence-transformers/all-MiniLM-L6-v2,"
                                    "dense:facebook/contriever,dense:facebook/contriever-msmarco")
ap.add_argument("--out", type=Path, default=Path("results/nfcorpus_source_bias.json"))
a = ap.parse_args()

spec = importlib.util.spec_from_file_location("source_bias", a.script)
sb = importlib.util.module_from_spec(spec); spec.loader.exec_module(sb)

rewrite = sb.load_corpus(a.data / a.rewrites)
human = {k: v for k, v in sb.load_corpus(a.data / "corpus-human.jsonl").items() if k in rewrite}
queries_all = {q["_id"]: q["text"] for q in map(json.loads, open(a.data / "queries.jsonl"))}
qrels = {}
for split in ["test", "dev", "train"]:
    p = a.data / "qrels" / f"{split}.tsv"
    if not p.exists():
        continue
    for i, line in enumerate(open(p)):
        if i == 0:
            continue
        q, d, s = line.split()[:3]
        if d in human and int(s) > 0:
            qrels.setdefault(q, {})[d] = int(s)
queries = {q: queries_all[q] for q in qrels if q in queries_all}
qrels = {q: r for q, r in qrels.items() if q in queries}
docs = {"h_" + i: human[i] for i in human}
docs.update({"l_" + i: rewrite[i] for i in human})
ratio = sum(len(rewrite[i].split()) / max(1, len(human[i].split())) for i in human) / len(human)
print(f"{len(human)} document pairs, {len(queries)} queries, length ratio {ratio:.3f}")

out = {"corpus": f"{a.data.name}, {len(human)} documents x 2 (human + LLM rewrite from {a.rewrites})",
       "n_queries": len(queries), "length_ratio_llm_over_human": round(ratio, 3), "methods": {}}
for m in a.methods.split(","):
    if m == "bm25":
        run = sb.bm25_run(docs, queries)
    elif m.startswith("dense:"):
        run = sb.dense_run(m[6:], docs, queries, fp16=True)
    else:
        raise SystemExit("unknown method " + m)
    out["methods"][m] = sb.summarize(run, qrels)
    r = out["methods"][m]["ndcg@10"]
    print(f"{m:55s} Delta@10 {r['relative_delta_pct']:+6.1f}%  CI {r['ci95']}  p {r['p_paired_t']:.3f}")
a.out.parent.mkdir(parents=True, exist_ok=True)
json.dump(out, open(a.out, "w"), indent=1)
print("wrote", a.out)
