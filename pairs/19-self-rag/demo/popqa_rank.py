"""Self-RAG as a reranker on PopQA, for the demo's PopQA tab: the first 12 questions of our run (seed 42) where some but
not all of the top 10 Contriever passages hold a gold answer (the paper's match, as in examples.py). The cross-encoder
and Self-RAG's IsREL score every passage. Writes cache/popqa_rank.json, which demo.py turns into a tab. From the
testbed root (GPU, or CPU through llama.cpp: about 20 min):
python pairs/19-self-rag/demo/popqa_rank.py"""
import json, random, sys, time
from pathlib import Path
from datasets import load_dataset
from sentence_transformers import CrossEncoder
sys.path.insert(0, str(Path(__file__).absolute().parent))
from examples import HERE, SelfRAG, backend, save, testbed

N, TOP = 12, 10
PATH = HERE / "cache" / "popqa_rank.json"


def questions():
    ds = load_dataset("awinml/popqa_longtail", split="train")
    random.seed(42)
    for i in random.sample(range(len(ds)), len(ds)):
        x = ds[i]
        p = [[c["title"], c["text"].strip()] for c in x["ctxs"][:TOP]]
        labels = [int(any(a in t + " " + s for a in x["answers"])) for t, s in p]
        if 0 < sum(labels) < TOP:
            yield {"id": str(x["id"]), "q": x["question"], "passages": p, "labels": labels}


def main():
    out = json.loads(PATH.read_text(encoding="utf-8")) if PATH.exists() else {}
    ce, sr, start = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2", device=testbed.device()), None, time.time()
    for k, r in zip(range(N), questions()):
        if r["id"] in out:
            continue
        sr = sr or SelfRAG(backend("selfrag7b"))
        r["ce"] = [round(x, 3) for x in ce.predict([[r["q"], t + " " + s] for t, s in r["passages"]], show_progress_bar=False).tolist()]
        r["isrel"] = [round(sr.relevance(r["q"], p, sep="\n"), 4) for p in r["passages"]]  # the paper's passage format
        out[r["id"]] = r
        save(out, PATH)
        print(f"{k + 1}/{N} {r['id']} {time.time() - start:.0f} s", flush=True)


if __name__ == "__main__":
    main()
