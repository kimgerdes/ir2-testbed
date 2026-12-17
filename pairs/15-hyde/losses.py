"""The 20 SciFact claims where HyDE + BGE-small loses most nDCG@10 against bge, written to losses_scifact.md for reading:
the claim, its gold abstracts with the SciFact stance label (NEI: cited, no rationale), the gold ranks,
the abstract HyDE ranks first when it is not gold, and the first two generated documents.
Needs runs/scifact.json (method.py) and the SciFact dev claims, whose ids are the BEIR test query ids:
mkdir -p pairs/15-hyde/runs/scifact_release && curl -L https://scifact.s3-us-west-2.amazonaws.com/release/latest/data.tar.gz | tar xz -C pairs/15-hyde/runs/scifact_release"""
import json
import sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
import testbed
import hyde

corpus, queries, qrels = testbed.load("scifact")
hyde_run = json.load(open(HERE / "runs" / "scifact.json"))
bge_run = testbed.baseline_run("scifact", "bge")
qids, nd, _ = testbed.score_run(hyde_run, "scifact")
base = np.array(testbed.stored()["scifact"]["bge"]["ndcg10"])
claims = {str(c["id"]): c for c in map(json.loads, open(HERE / "runs" / "scifact_release" / "data" / "claims_dev.jsonl"))}
gens = hyde.load_generations("scifact")


def rank(run, q, d):
    ranked = sorted(run[q], key=run[q].get, reverse=True)
    return ranked.index(d) + 1 if d in ranked else ">101"


lines = ["# The 20 largest SciFact losses of HyDE + BGE-small against bge (nDCG@10)", ""]
for n, i in enumerate(np.argsort(nd - base, kind="stable")[:20], 1):
    q = qids[i]
    lines += [f"## {n}. Claim {q}: {queries[q]}", "", f"nDCG@10: bge {base[i]:.3f}, HyDE {nd[i]:.3f}", ""]
    for d in qrels[q]:
        label = claims[q]["evidence"].get(d, [{"label": "NEI"}])[0]["label"]
        lines += [f"**Gold {d}, {label}, rank bge {rank(bge_run, q, d)}, HyDE {rank(hyde_run, q, d)}.** "
                  f"*{corpus[d]['title']}* {corpus[d]['text']}", ""]
    top = max(hyde_run[q], key=hyde_run[q].get)
    if top not in qrels[q]:
        lines += [f"**HyDE rank 1, {top}, not gold.** *{corpus[top]['title']}* " + " ".join(corpus[top]["text"].split()[:80]) + " ...", ""]
    for k in range(2):
        lines += [f"**Generated {k + 1}.** " + " ".join(gens[q][k].split()), ""]
(HERE / "losses_scifact.md").write_text("\n".join(lines))
print("ties at the cut:", int(((nd - base) == np.sort(nd - base)[19]).sum()), "claims share the 20th loss",
      "| claim text matches SciFact dev:", all(claims[q]["claim"].strip() == queries[q].strip() for q in qids))
