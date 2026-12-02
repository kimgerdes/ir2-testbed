# Self-RAG: Learning to Retrieve, Generate, and Critique through Self-Reflection (Asai et al., ICLR 2024)

Pair 19: Dominika Chojnacka, Youssef El Otmani. Method: Self-RAG 7B (`selfrag/selfrag_llama2_7b`, 4-bit, no training) reranks the BM25 top 20 by its relevance token, P([Relevant]) after reading each document as a retrieved passage. We also reproduce the paper's PopQA and ASQA results. [arXiv](https://arxiv.org/abs/2310.11511) · [code](https://github.com/AkariAsai/self-rag)

How to run, from the root of the [testbed](https://github.com/kimgerdes/ir2-testbed) on a CUDA GPU with about 60 GB of free disk for the models (on Windows, `set PYTHONUTF8=1` first), in 9 lines. On Windows, `run_all.ps1` runs lines 1 to 8 unattended and continues after a stop:

```
pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt -r pairs/19-self-rag/requirements.txt
python pairs/19-self-rag/method.py
python testbed.py score pairs/19-self-rag/runs --method "Self-RAG IsREL (llama2-7b 4-bit), BM25 top-20" --pair 19-self-rag --against ce
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 pairs/19-self-rag/reproduce.ipynb
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 pairs/19-self-rag/asqa.ipynb
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 pairs/19-self-rag/asqa_citations.ipynb
python pairs/19-self-rag/ci.py
python pairs/19-self-rag/demo/live.py
```

The data and the models download on first use. `method.py` reads the Self-RAG scores from `cache/`, so it needs no GPU and gives the same numbers. On a new testbed it first computes the `ce` baseline: minutes on a GPU, about 35 min per dataset on a CPU. The notebooks continue from the per-question results in `outputs/`, which hold our 514 PopQA and 300 ASQA questions. With `N=514` before the PopQA notebook and `N=300` before the ASQA one, they print our numbers without generating anything new. Without `N` they go on to all 1,399 and 948 questions, about 5 and 4.5 more hours on our 6 GB GPU. An empty `outputs/` starts over. `asqa_citations.ipynb` scores every answer in `outputs/asqa_on.jsonl`, with its 11B model in two halves to fit a 6 GB GPU. The demo (line 9) runs on the GPU. Without a GPU, skip line 1 and add `-r pairs/19-self-rag/demo/requirements-cpu.txt` to line 2: lines 2, 3, 4, 8 and 9 then work on a CPU, the demo included.

## Results

**Testbed, nDCG@10.** Self-RAG reorders the BM25 top 20 and the spring cross-encoder the top 100, so both keep BM25's Recall@100 (0.918 and 0.246). Against the cross-encoder on the same top 20 (0.690 and 0.341), the conclusions do not change: +0.007 (p = 0.64) and −0.022 (p = 0.0002).

| | Self-RAG IsREL | cross-encoder | Δ | 95% CI | p |
|---|---|---|---|---|---|
| SciFact (300 claims) | 0.697 | 0.688 | +0.009 | [−0.024, +0.041] | 0.59 |
| NFCorpus (323 queries) | 0.319 | 0.347 | −0.028 | [−0.043, −0.013] | 0.0003 |

A tie on SciFact, a significant loss on NFCorpus, where IsREL is no better than BM25's own order of the top 20 (0.321).

**Reproduction, Self-RAG 7B** (Table 2 of the paper). 95% bootstrap CIs from `ci.py`.

| | paper | ours | 95% CI | questions |
|---|---|---|---|---|
| PopQA accuracy | 54.9 | 53.5 | [49.0, 57.8] | 514 of 1,399, random |
| PopQA, no retrieval | | 29.6 | [25.7, 33.5] | same |
| ASQA str-em | 30.0 | 27.0 | [23.8, 30.4] | first 300 of 948 |
| ASQA ROUGE-L | 35.7 | 35.4 | | same |
| ASQA citation precision | 66.9 | 68.2 | [63.3, 73.2] | same |
| ASQA citation recall | 67.8 | 67.5 | [62.5, 72.4] | same |

Retrieval adds 23.9 points on PopQA (p < 10⁻²³). Choosing among the 5 passages with the critique score adds 2.7 points over always using the first one (CI [0.2, 5.3], p = 0.04). Over the three paired tests of `ci.py`, a Bonferroni threshold is p < 0.017, so this gain is suggestive only. Adaptive retrieval (δ = 0.2) retrieves for 90% of the questions and scores 52.9.

## How Self-RAG answers

![How Self-RAG answers a PopQA question](figures/selfrag-answer.png)

Self-RAG is Llama 2 fine-tuned to write reflection tokens in its normal output. Before answering, it predicts whether to retrieve (P([Retrieval]) above δ = 0.2). It then writes one answer per retrieved passage, each preceded by IsREL (is the passage relevant?) and followed by IsSUP (does the passage support the answer?) and IsUSE (how useful is the answer, 1 to 5). The answer with the best score, fluency + IsREL + IsSUP + ½ IsUSE, is kept. The authors trained it on answers labelled by a critic model that learned from GPT-4. We use their released weights. The figure shows one of the demo's precomputed answers, made with a 4-bit GGUF copy on a laptop CPU.

## Self-RAG as a reranker

![Self-RAG reranking the BM25 top 20 of a SciFact claim](figures/reranker.png)

For each (query, document) pair of the BM25 top 20, Self-RAG reads the query as its instruction and the document as a retrieved passage. We keep the probability of `[Relevant]` against `[Irrelevant]` at the next token: one forward pass, no generation, about 2 s per pair on a 6 GB laptop GPU. `method.py` also prints two variants, IsSUP and IsREL + IsSUP. We looked at all three on the same test queries, so the variants are exploratory. The row we report is IsREL, the paper's relevance token. Over the 6 comparisons (3 variants, 2 datasets), a Bonferroni threshold is p < 0.008. Only the NFCorpus losses pass it.

## Pipeline

![Files and what each one produces](figures/pipeline.png)

| | |
|---|---|
| `method.py` | Self-RAG scores of the BM25 top 20, the reranked runs in `runs/` (`--show scifact 768`: one query's three top 5) |
| `reproduce.ipynb` | PopQA: retrieval off, first passage only, best of 5 by the critique score, adaptive |
| `asqa.ipynb` | ASQA: retrieval off, and on with the paper's segment-level beam search and citations, scored with str-em, ROUGE-L and MAUVE |
| `asqa_citations.ipynb` | ALCE's citation precision and recall, with its 11B NLI model in two halves to fit a small GPU |
| `ci.py` | 95% bootstrap CIs and paired tests from `outputs/` |
| `demo/` | `demo.html` (opens offline), `live.py` (the same page plus any question, on the GPU, or on a CPU), `demo.py`, `examples.py` and `popqa_rank.py` (its data), `fallback.mp4` (the 2-minute recording) |
| `demo.md` | The three demo queries, the Generation and Experiment examples, the recording |
| `run_all.ps1`, `logs/` | Our unattended GPU run and its logs |

![The demo: BM25, the cross-encoder and Self-RAG on the same query](figures/demo-rank.png)

![The demo's Generation tab: Llama2 with and without passages, then Self-RAG's answer per passage with its critique and score](figures/demo-generation.png)

## What we did not do

- **Top 20, not top 100**, as in our reading plan. At about 2 s per pair, the top 100 of both datasets would take about 35 h on our GPU. The cross-encoder moves by at most 0.006 nDCG@10 between its top 20 and its top 100.
- **ArguAna**, listed for Track A on the grading sheet but not in the paper's entry or our reading plan: about 16 h at top 20.
- **Subsets**: PopQA 514 of 1,399 questions (random, seed 42), ASQA the first 300 of 948, both for GPU time. MAUVE (95.4 against the paper's 74.3) is unstable on 300 answers and not compared.
- **4-bit weights and Hugging Face `generate`** instead of the paper's 16-bit vLLM. Greedy decoding as in the paper.
- **Self-RAG 13B, ChatGPT, Llama2-FT**: not run (10 GB GPU, an API key, weights not released).
- **No training**: the critic and the generator are the authors' checkpoints.
