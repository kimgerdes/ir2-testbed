"""Data of the live demo: BM25, the spring cross-encoder (ce) and Self-RAG side by side on every test query, plus
the PopQA tab of popqa_rank.py if it ran.
Writes demo_data.js; demo.html then opens offline in any browser. From the testbed root, after method.py:
python pairs/19-self-rag/demo/demo.py [--top-k 20] [--pins scifact:QID nfcorpus:QID ...]   (hero, failure, backups)"""
import argparse, json, math, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).absolute().parents[1]))
from method import HERE, DATASETS, VARIANTS, systems, ranking, testbed

TOP, SNIPPET = 10, 400
LABELS = {"scifact": "SciFact", "nfcorpus": "NFCorpus"}


def dataset(name, args):
    corpus = testbed.load(name)[0]
    queries, qrels, _, qids, runs = systems(name, args)
    cache = json.load(open(HERE / "cache" / f"{name}.json"))
    bm25, ce = testbed.baseline_run(name, "bm25"), testbed.baseline_run(name, "ce")
    shown = ["bm25", "ce", args.variant]
    ndcg = [testbed.score_run(runs[s], name)[1] for s in shown]
    out, docs = {}, {}
    for i, q in enumerate(qids):
        lists = [ranking(runs[s], q) for s in shown]
        pos = [{d: r for r, d in enumerate(l, 1)} for l in lists]
        rel = sorted((d for d, g in qrels[q].items() if g > 0), key=lambda d: min(p.get(d, 1e9) for p in pos))
        top = {d for l in lists for d in l[:TOP]}
        docs |= {d: [corpus[d]["title"]] for d in rel if d not in docs}
        docs |= {d: [corpus[d]["title"], corpus[d]["text"][:SNIPPET]] for d in top}
        isrel = {d: cache[f"{q} {d}"] for d in top}
        out[q] = {"t": queries[q], "n": [round(float(x[i]), 3) for x in ndcg], "r": [l[:TOP] for l in lists],
                  "s": {d: [pos[0][d], round(bm25[q][d], 1), round(ce[q][d], 2),
                            round(1 / (1 + math.exp(-isrel[d][0])), 3), round(isrel[d][1], 3)] for d in top},
                  "g": [[d, qrels[q][d], [p.get(d) for p in pos]] for d in rel]}
    same = {}
    for d, c in corpus.items():
        same.setdefault((c["title"], c["text"]), []).append(d)
    twins = {d: next(e for e in ids if e != d) for ids in same.values() if len(ids) > 1 for d in ids if d in docs}
    return {"label": LABELS[name], "q": out, "docs": docs, "twins": twins}


def ndcg(order, labels):
    ideal = sum(1 / math.log2(r + 2) for r in range(sum(labels)))
    return round(sum(labels[i] / math.log2(r + 2) for r, i in enumerate(order[:TOP])) / ideal, 3)


def popqa(rows):
    """The tab of popqa_rank.py: Contriever's top 10, reordered by the cross-encoder and by Self-RAG."""
    out, docs = {}, {}
    for q, r in rows.items():
        ids, n = [f"{q}:{i}" for i in range(len(r["passages"]))], range(len(r["passages"]))
        orders = [list(n), sorted(n, key=lambda i: -r["ce"][i]), sorted(n, key=lambda i: -r["isrel"][i])]
        pos = [{i: k for k, i in enumerate(o, 1)} for o in orders]
        docs |= dict(zip(ids, r["passages"]))
        out[q] = {"t": r["q"], "n": [ndcg(o, r["labels"]) for o in orders], "r": [[ids[i] for i in o] for o in orders],
                  "s": {ids[i]: [i + 1, None, r["ce"][i], r["isrel"][i], None] for i in n},
                  "g": [[ids[i], 1, [p[i] for p in pos]] for i in sorted(n, key=lambda i: min(p[i] for p in pos)) if r["labels"][i]]}
    return {"label": "PopQA", "first": ["Contriever", "the paper's retriever"], "sep": "\n", "q": out, "docs": docs, "twins": {}}


def main(args):
    sets = {name: dataset(name, args) for name in DATASETS}
    if (HERE / "cache" / "popqa_rank.json").exists():
        sets["popqa"] = popqa(json.load(open(HERE / "cache" / "popqa_rank.json", encoding="utf-8")))
    deltas = sorted((q["n"][2] - q["n"][1], name, qid) for name, s in sets.items() for qid, q in s["q"].items())
    for label, rows in (("hero", deltas[:-6:-1]), ("failure", deltas[:5])):
        print(f"{label} candidates, nDCG@10 Self-RAG - ce:")
        for d, name, q in rows:
            print(f"  {d:+.2f}  {name}:{q}  {sets[name]['q'][q]['t']}")
    pins = [p.split(":", 1) for p in args.pins] or [deltas[-1][1:], deltas[0][1:]]
    data = {"top_k": args.top_k, "variant": args.variant, "pins": pins, "sets": sets}
    (Path(__file__).parent / "demo_data.js").write_text("const DATA = " + json.dumps(data, separators=(",", ":")) + ";\n", encoding="utf-8")
    print("open", Path(__file__).absolute().parent / "demo.html")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--top-k", type=int, default=20)
    p.add_argument("--variant", choices=VARIANTS, default="isrel")
    p.add_argument("--pins", nargs="*", default=[], metavar="DATASET:QID")
    p.set_defaults(queries=None, batch=8)
    main(p.parse_args())
