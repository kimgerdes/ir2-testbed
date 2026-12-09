"""Our method on the shared testbed: BGE-small fine-tuned with the debiasing loss of Dai et al. (KDD 2024).

Training data: SciFact *train* queries (809, never the test queries) with the authors' released corpus,
where every document exists twice, human-written and rewritten by Llama-2 (temperature 0.2).
For each (query, relevant document) pair:
    L = InfoNCE(q, human copy; in-batch negatives)  +  alpha * max(0, s(q, LLM copy) - s(q, human copy))
The second term is the paper's debiasing penalty: the model is punished whenever it scores the LLM copy above
the human one. alpha = 0 is the control (same fine-tuning, no penalty). alpha = 0.01 was chosen on a dev split of
the train queries (sweep_alpha.py), never on test queries.

Caveat: SciFact train and test share one corpus, so SciFact is not a clean test of whether debiasing costs
quality; NFCorpus and ArguAna are.

  python pairs/27-source-bias/method.py                 # alpha = 0.01 (chosen on dev, sweep_alpha.py), writes runs/
  python pairs/27-source-bias/method.py --alpha 0       # control, writes runs_alpha0/
  python pairs/27-source-bias/method.py --alpha 0.5     # first run, fixed in advance, writes runs_alpha0.5/
  python testbed.py score pairs/27-source-bias/runs --method "BGE-small + debias loss, alpha 0.01 (chosen on dev)" --pair 27-source-bias --against bge
"""
import argparse, json, random, subprocess, sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sentence_transformers import SentenceTransformer

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
import testbed  # noqa: E402

SB_DATA = HERE / "reproduction" / "data" / "scifact"


def get_source_bias_data():
    """The authors' SciFact release: human corpus + LLM rewrites + train/test qrels."""
    if (SB_DATA / "corpus-human.jsonl").exists():
        return
    tmp = HERE / "reproduction" / "sb"
    if not tmp.exists():
        subprocess.run(["git", "clone", "-q", "--depth", "1", "--filter=blob:none", "--sparse",
                        "https://github.com/KID-22/Source-Bias", str(tmp)], check=True)
    subprocess.run(["git", "-C", str(tmp), "sparse-checkout", "set", "datasets/scifact"], check=True)
    SB_DATA.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(["cp", "-r", str(tmp / "datasets" / "scifact"), str(SB_DATA)], check=True)


def text_of(d):
    return " ".join((d.get("title", "") + " " + d["text"]).split()[:testbed.MAX_WORDS])


def training_triples(llm="llama-2-7b-chat", temp="0.2"):
    human = {d["_id"]: text_of(d) for d in map(json.loads, open(SB_DATA / "corpus-human.jsonl"))}
    rewrite = {d["_id"]: text_of(d) for d in map(json.loads, open(SB_DATA / temp / f"corpus-{llm}.jsonl"))}
    queries = {q["_id"]: q["text"] for q in map(json.loads, open(SB_DATA / "queries.jsonl"))}
    triples = []
    for i, line in enumerate(open(SB_DATA / "qrels" / "train.tsv")):  # train only, never test
        if i == 0:
            continue
        q, d, _ = line.split()
        if d in human and d in rewrite:
            triples.append((testbed.BGE_QUERY + queries[q], human[d], rewrite[d], d))
    return triples


def embed(model, texts):
    feats = model.tokenize(texts)
    # newer sentence-transformers also return non-tensor entries (e.g. strings): move only tensors
    feats = {k: (v.to(model.device) if hasattr(v, "to") else v) for k, v in feats.items()}
    return F.normalize(model(feats)["sentence_embedding"], dim=-1)


def train(alpha, epochs=3, batch=32, lr=2e-5, tau=0.05, seed=42, triples=None):
    """triples: (query, positive, other copy, doc id); default = all SciFact train pairs, human copy positive."""
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    model = SentenceTransformer("BAAI/bge-small-en-v1.5", device=testbed.device())
    model.max_seq_length = 512
    triples = list(triples) if triples is not None else training_triples()
    print(f"{len(triples)} training pairs from SciFact train, alpha = {alpha}")
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    model.train()
    for ep in range(epochs):
        random.shuffle(triples)
        tot, hinge_tot, n = 0.0, 0.0, 0
        for s in range(0, len(triples), batch):
            b = triples[s:s + batch]
            q = embed(model, [t[0] for t in b])
            h = embed(model, [t[1] for t in b])
            l = embed(model, [t[2] for t in b])
            # candidates: every human and every LLM copy in the batch; positive = own human copy;
            # the own LLM copy is also relevant, so it is masked out of the negatives
            cand = torch.cat([h, l])                                      # 2B x dim
            logits = q @ cand.T / tau                                     # B x 2B
            B = len(b)
            ids = [t[3] for t in b]
            mask = torch.zeros_like(logits, dtype=torch.bool)
            for i in range(B):
                for j in range(B):  # the same document can appear twice in a batch: never a negative
                    if ids[j] == ids[i] and j != i:
                        mask[i, j] = True
                    if ids[j] == ids[i]:
                        mask[i, B + j] = True
            logits = logits.masked_fill(mask, -1e4)
            loss_rank = F.cross_entropy(logits, torch.arange(B, device=logits.device))
            s_h = (q * h).sum(-1) / tau
            s_l = (q * l).sum(-1) / tau
            hinge = F.relu(s_l - s_h).mean()
            loss = loss_rank + alpha * hinge
            opt.zero_grad(); loss.backward(); opt.step()
            tot += loss_rank.item(); hinge_tot += hinge.item(); n += 1
        print(f"epoch {ep + 1}: ranking loss {tot / n:.3f}, LLM-over-human hinge {hinge_tot / n:.3f}")
    model.eval()
    return model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--alpha", type=float, default=0.01)
    ap.add_argument("--epochs", type=int, default=3)
    a = ap.parse_args()

    get_source_bias_data()
    tag = "" if a.alpha == 0.01 else f"_alpha{a.alpha:g}"
    out_model = HERE / "models" / f"bge-small-debias_alpha{a.alpha:g}"
    model = train(a.alpha, epochs=a.epochs)
    model.save(str(out_model))
    print("model saved to", out_model)

    for name in testbed.DATASETS:
        corpus, queries, qrels = testbed.load(name)  # test qrels are only used later by testbed.py score
        run = testbed.dense_search(model, corpus, queries, query_prefix=testbed.BGE_QUERY)
        testbed.save_run(run, HERE / f"runs{tag}" / f"{name}.json")
        print("run written:", name)


if __name__ == "__main__":
    main()
