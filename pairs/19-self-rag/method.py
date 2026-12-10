"""Self-RAG reflection tokens as a reranker of the BM25 top-k. From the testbed root:
python pairs/19-self-rag/method.py [--top-k 20] [--queries 20] [--variant isrel]
python pairs/19-self-rag/method.py --show scifact <query id>"""
import argparse, functools, json, math, sys
from pathlib import Path

HERE = Path(__file__).absolute().parent
sys.path.insert(0, str(HERE.parents[1]))
import testbed

MODEL = "selfrag/selfrag_llama2_7b"
DATASETS = ["scifact", "nfcorpus"]
VARIANTS = {"isrel": lambda s: s[0],
            "issup": lambda s: s[1],
            "isrel+issup": lambda s: 1 / (1 + math.exp(-s[0])) + s[1]}


@functools.cache
def load_model(name=MODEL):
    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.float16, bnb_4bit_quant_type="nf4")
    return AutoTokenizer.from_pretrained(name), AutoModelForCausalLM.from_pretrained(name, quantization_config=bnb, device_map="auto").eval()


@functools.cache
def load_scorer():
    import torch
    tok, model = load_model()
    rel, irr = tok.convert_tokens_to_ids(["[Relevant]", "[Irrelevant]"])
    sup = tok.convert_tokens_to_ids(["[Fully supported]", "[Partially supported]", "[No support / Contradictory]"])

    @torch.no_grad()
    def score(pairs):
        """[IsREL logit difference, IsSUP] for each (query, passage), in one forward pass."""
        seqs, ends = [], []
        for q, p in pairs:
            prompt = tok(f"### Instruction:\n{q}\n\n### Response:\n[Retrieval]<paragraph>{p}</paragraph>").input_ids
            seqs.append(prompt + [rel] + tok(q, add_special_tokens=False).input_ids)
            ends.append(len(prompt) - 1)
        ids = torch.zeros(len(seqs), max(map(len, seqs)), dtype=torch.long)
        mask = torch.zeros_like(ids)
        for i, s in enumerate(seqs):
            ids[i, :len(s)], mask[i, :len(s)] = torch.tensor(s), 1
        logits = model(input_ids=ids.to(model.device), attention_mask=mask.to(model.device)).logits
        out = []
        for i, s in enumerate(seqs):
            r = logits[i, ends[i]].float()
            p = logits[i, len(s) - 1, sup].float().softmax(-1)
            out.append([(r[rel] - r[irr]).item(), (p[0] + 0.5 * p[1]).item()])
        return out
    return score


def ranking(run, q):
    return sorted(run[q], key=run[q].get, reverse=True)


def scores(name, qids, queries, texts, bm25, top_k, batch):
    """Self-RAG scores of the BM25 top-k, cached in cache/<dataset>.json: an interrupted run continues."""
    path = HERE / "cache" / f"{name}.json"
    path.parent.mkdir(exist_ok=True)
    cache = json.load(open(path)) if path.exists() else {}
    todo = [(q, d) for q in qids for d in ranking(bm25, q)[:top_k] if f"{q} {d}" not in cache]
    if todo:
        from tqdm import tqdm
        score = load_scorer()
        for i in tqdm(range(0, len(todo), batch), desc=name):
            chunk = todo[i:i + batch]
            for (q, d), s in zip(chunk, score([(queries[q], texts[d]) for q, d in chunk])):
                cache[f"{q} {d}"] = s
            if i % (50 * batch) == 0:
                save(cache, path)
        save(cache, path)
    return cache


def save(cache, path):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(cache))
    tmp.replace(path)


def rerank(bm25, qids, top_k, key):
    """The BM25 top-k of each query in qids sorted by key(q, d); the rest of the ranking, and ties, keep the BM25 order."""
    run = {}
    for q in bm25:
        docs = ranking(bm25, q)
        head = sorted(docs[:top_k], key=lambda d: -key(q, d)) if q in qids else docs[:top_k]
        run[q] = {d: len(docs) - r for r, d in enumerate(head + docs[top_k:])}
    return run


def systems(name, args, qids=None):
    corpus, queries, qrels = testbed.load(name)
    texts = dict(zip(corpus, testbed.doc_texts(corpus)))
    bm25, ce = testbed.baseline_run(name, "bm25"), testbed.baseline_run(name, "ce")
    qids = qids or list(queries)[:args.queries]
    cache = scores(name, qids, queries, texts, bm25, args.top_k, args.batch)
    keys = {"bm25": lambda q, d: 0, "ce": lambda q, d: ce[q][d]}
    keys |= {v: lambda q, d, f=f: f(cache[f"{q} {d}"]) for v, f in VARIANTS.items()}
    runs = {s: rerank(bm25, set(qids), args.top_k, k) for s, k in keys.items()}
    return queries, qrels, texts, qids, runs


def main(args):
    for name in DATASETS:
        queries, _, _, qids, runs = systems(name, args)
        ndcg = {s: testbed.score_run(run, name)[1][:len(qids)] for s, run in runs.items()}
        print(f"\n{name}: {len(qids)} queries, BM25 top-{args.top_k} reranked by each system, nDCG@10 vs ce on the same top-{args.top_k}")
        for s, x in ndcg.items():
            c = testbed.compare(x, ndcg["ce"]) if s != "ce" else {"delta": 0, "ci95": "", "p": float("nan")}
            print(f"  {s:12} {x.mean():.3f}  {c['delta']:+.3f} {c['ci95']} p={c['p']:.3g}")
        diff = ndcg[args.variant] - ndcg["ce"]
        for label, x in (("hero", diff.max()), ("failure", diff.min())):
            for i in (diff == x).nonzero()[0]:
                print(f"  {label} ({x:+.2f}): {qids[i]}  {queries[qids[i]]}")
        testbed.save_run(runs[args.variant], HERE / "runs" / f"{name}.json")


def show(args):
    name, q = args.show
    queries, qrels, texts, _, runs = systems(name, args, [q])
    print(f"{name} {q}: {queries[q]}   (* = relevant)")
    for s in ("bm25", "ce", args.variant):
        print(f"\n{s}")
        for r, d in enumerate(ranking(runs[s], q)[:5], 1):
            print(f"  {r}. {'*' if qrels[q].get(d) else ' '} {texts[d][:120]}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--top-k", type=int, default=20)
    p.add_argument("--queries", type=int, help="only the first n test queries, for a timing run")
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--variant", choices=VARIANTS, default="isrel", help="the run written to runs/")
    p.add_argument("--show", nargs=2, metavar=("DATASET", "QID"))
    args = p.parse_args()
    show(args) if args.show else main(args)
