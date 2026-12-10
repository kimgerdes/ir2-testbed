"""Choosing alpha on a dev split, never on test queries (course rule I4).

1. Split SciFact *train* queries: ~20% become dev. Every train query that shares a relevant paper with a dev
   query is dropped from training, so dev papers are never training positives (like the 104 "unseen" test queries).
2. For each variant, fine-tune BGE-small on the remaining train pairs (same loss and settings as method.py).
3. Measure source bias (Relative Delta, NDCG@10 and @1, bootstrap CI, paired t-test) on dev, and also on the
   104 unseen test queries. The variant is chosen on dev only: smallest |Delta NDCG@10|.

Variants: alpha in {0, 0.01, 0.05, 0.1, 0.5}, plus "both": no penalty, and the LLM copy is a second positive
(each pair is trained twice, once with each copy as the positive), so the model is never taught that only the
human copy is right.

  python pairs/27-source-bias/sweep_alpha.py            # ~20-25 min on a T4, writes results_alpha_sweep.json
"""
import argparse, json, random, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "reproduction"))
import method  # noqa: E402
import source_bias as sb  # noqa: E402
import testbed  # noqa: E402

DATA = method.SB_DATA


def read_qrels(name):
    out = {}
    for i, line in enumerate(open(DATA / "qrels" / name)):
        if i == 0:
            continue
        q, d, s = line.split()
        out.setdefault(q, {})[d] = int(s)
    return out


def split_train(train, dev_frac=0.2, seed=0):
    qs = sorted(train)
    random.Random(seed).shuffle(qs)
    dev = qs[: int(len(qs) * dev_frac)]
    dev_docs = {d for q in dev for d in train[q]}
    keep = [q for q in qs[len(dev):] if not set(train[q]) & dev_docs]
    return keep, dev


def triples_for(qids, train, both=False):
    human = {d["_id"]: method.text_of(d) for d in map(json.loads, open(DATA / "corpus-human.jsonl"))}
    rewrite = {d["_id"]: method.text_of(d) for d in map(json.loads, open(DATA / "0.2" / "corpus-llama-2-7b-chat.jsonl"))}
    queries = {q["_id"]: q["text"] for q in map(json.loads, open(DATA / "queries.jsonl"))}
    out = []
    for q in qids:
        for d in train[q]:
            if d in human and d in rewrite:
                out.append((testbed.BGE_QUERY + queries[q], human[d], rewrite[d], d))
                if both:
                    out.append((testbed.BGE_QUERY + queries[q], rewrite[d], human[d], d))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--alphas", default="0,0.01,0.05,0.1,0.5")
    ap.add_argument("--no-both", action="store_true")
    ap.add_argument("--out", type=Path, default=HERE / "results_alpha_sweep.json")
    a = ap.parse_args()

    method.get_source_bias_data()
    train = read_qrels("train.tsv")
    keep, dev = split_train(train)
    dev_qrels = {q: train[q] for q in dev}
    docs, _, unseen_qrels, _ = sb.load_data(DATA, "0.2", "llama-2-7b-chat", "unseen")
    all_q = {q["_id"]: q["text"] for q in map(json.loads, open(DATA / "queries.jsonl"))}
    eval_queries = {q: all_q[q] for q in list(dev_qrels) + list(unseen_qrels)}
    print(f"train queries kept: {len(keep)}, dev queries: {len(dev)}, unseen test queries: {len(unseen_qrels)}")

    variants = [(f"alpha={x}", float(x), False) for x in a.alphas.split(",")]
    if not a.no_both:
        variants.append(("both copies positive", 0.0, True))

    results = {"dev_queries": len(dev), "train_queries": len(keep), "unseen_test_queries": len(unseen_qrels),
               "selection": "smallest |Delta NDCG@10| on dev", "variants": {}}
    tmp = HERE / "models" / "bge-sweep-tmp"  # "bge" in the path -> source_bias adds the BGE query prefix
    for name, alpha, both in [("BGE-small, no fine-tuning", None, False)] + variants:
        print("=====", name)
        if alpha is None:
            run = sb.dense_run("BAAI/bge-small-en-v1.5", docs, eval_queries, fp16=True)
        else:
            model = method.train(alpha, triples=triples_for(keep, train, both))
            model.save(str(tmp))
            del model
            run = sb.dense_run(str(tmp), docs, eval_queries, fp16=True)
        results["variants"][name] = {
            "dev": sb.summarize({q: run[q] for q in dev_qrels}, dev_qrels),
            "unseen_test": sb.summarize({q: run[q] for q in unseen_qrels}, unseen_qrels),
        }
        r = results["variants"][name]
        print(f"{name}: dev Delta@10 {r['dev']['ndcg@10']['relative_delta_pct']:+.1f}%  "
              f"unseen test Delta@10 {r['unseen_test']['ndcg@10']['relative_delta_pct']:+.1f}%")
        json.dump(results, open(a.out, "w"), indent=1)  # save after every variant

    best = min([k for k in results["variants"] if "no fine-tuning" not in k], key=lambda k: abs(results["variants"][k]["dev"]["ndcg@10"]["relative_delta_pct"]))
    results["chosen_on_dev"] = best
    json.dump(results, open(a.out, "w"), indent=1)

    print("\nvariant                 dev D@10 [CI]  p        | unseen test D@10 [CI]  p     | dev NDCG@10 human")
    for k, r in results["variants"].items():
        d, t = r["dev"]["ndcg@10"], r["unseen_test"]["ndcg@10"]
        print(f"{k:22s} {d['relative_delta_pct']:+6.1f} {d['ci95']} {d['p_paired_t']:.3f} | "
              f"{t['relative_delta_pct']:+6.1f} {t['ci95']} {t['p_paired_t']:.3f} | {d['human']:.3f}")
    print("chosen on dev:", best)


if __name__ == "__main__":
    main()
