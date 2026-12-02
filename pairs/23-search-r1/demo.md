# Search-R1 Classroom Demo (Pair 23 — Ran Lu & Hao Xiao)

Interactive local web demo comparing **Search-R1 (`Qwen2.5-3B-Instruct PPO`) + BM25** against all five IR 2 testbed baselines (**BM25**, **MiniLM**, **BGE**, **RRF**, **BM25 + Cross-Encoder**), displaying per-query metrics, Search-R1's full `<think> → <search> → <information> → <answer>` reasoning trajectory, and side-by-side Top-10 document rankings.

## 1. Real Verified Classroom Cases (SciFact)

All benchmark presets below come from our frozen full evaluation (`results.json`, `error_analysis.md`) with zero cherry-picked hyperparameters. Clicking any preset button in live mode displays all six systems side by side; clicking **Live Audience Wildcard (Free text)** runs the 5 pre-indexed baselines immediately and invokes Search-R1 live on the local checkpoint (with metrics cleanly marked `N/A` and documents `unjudged`).

| Role | Dataset / QID | Query | Search-R1 nDCG@10 | BM25 | MiniLM | BGE | RRF | CE | First Rel Rank (BM25 → S-R1) |
|---|---|---|---:|---:|---:|---:|---:|---:|---|
| **Hero #1** | `scifact / 1266` | *The risk of breast cancer among parous women increases with placental weight of pregnancies, and this association is strongest for premenopausal breast cancer.* | **1.000** | 0.631 | 0.387 | 0.631 | 1.000 | 0.356 | **2 → 1** (`+0.369`) |
| **Hero #2** | `scifact / 1395` | *p16INK4A accumulation is linked to an abnormal wound response caused by the microinvasive step of advanced Oral Potentially Malignant Lesions (OPMLs).* | **0.289** | 0.000 | 0.500 | 0.500 | 0.387 | 1.000 | **69 → 10** (`+0.289`) |
| **Failure** | `scifact / 1344` | *Up-regulation of the p53 pathway and related molecular events causes cancer resistance and results in a significantly shortened lifespan marked by senescent cells and accelerated organismal aging.* | **0.333** | 0.631 | 0.631 | 0.631 | 0.631 | 0.500 | **2 → 7** (`-0.298`) |
| **Backup Wildcard** | `scifact / 1132` | *TCR/CD3 microdomains are a required to induce the immunologic synapse to activate T cells.* | **0.307** | 0.218 | 0.237 | 0.193 | 0.307 | 0.613 | **6 → 3** (`+0.088`) |

### Why Each Case Behaves This Way
- **Hero #1 (`scifact / 1266`) — Targeted two-hop medical refinement**:
  - Gold doc `37480103` (*"Pregnancy characteristics and maternal risk of breast cancer"*).
  - Turn 1 searches `"The risk of breast cancer among parous women and placental weight of pregnancies"`, reads the evidence, notices it has not yet confirmed the menopausal split, and issues Turn 2: `"premenopausal and postmenopausal women and placental weight of pregnancies and breast cancer risk"`.
  - Fusing both focused sub-queries with BM25 lifts doc `37480103` from **Rank 2 → Rank 1** (`nDCG@10 = 1.000`), beating BM25, MiniLM, BGE, and Cross-Encoder.
- **Hero #2 (`scifact / 1395`) — Noise stripping lifts a missed paper by 59 ranks**:
  - Gold doc `17717391` (*"Monitoring Tumorigenesis and Senescence In Vivo with a p16INK4a-Luciferase Model"*).
  - BM25 buries the gold paper at **Rank 69** (`nDCG@10 = 0.000`). Search-R1 strips syntactic clutter into focused biomedical sub-queries (`"p16INK4A abnormal wound response microinvasive step OPMLs"`), lifting doc `17717391` **59 ranks into the Top-10 (Rank 10, `0.289`)**. *(Note: because the agent used all 4 action steps without emitting `<answer>`, the UI transparently flags `status = incomplete` while still showing the full trace and Rank-10 document.)*
- **Failure (`scifact / 1344`) — Classic query drift & QA-vs-ranking objective mismatch**:
  - Gold doc `9559146` (*"Senescent Cells, Tumor Suppression, and Organismal Aging: Good Citizens, Bad Neighbors"*).
  - After a reasonable Turn 1 (`"up-regulation of the p53 pathway and cancer resistance"`), Turn 2 drifts to the overly broad query **`"p53 and aging"`**, flooding RRF with generic aging papers and demoting doc `9559146` from **Rank 2 → Rank 7** (`-0.298`).
  - Tellingly, Search-R1 still outputs the correct QA answer (`"Yes"`), exposing the core mismatch: RL-trained QA agents optimize for *sufficient evidence to answer*, not *top-10 ranking precision*.
- **Backup Wildcard (`scifact / 1132`) — Multi-term biomedical reformulation**:
  - Issues `"TCR/CD3 microdomains and immunologic synapse T cell activation"` + `"TCR/CD3 microdomains and T cell activation"`, lifting gold doc `33499189` from **Rank 6 → Rank 3** (`+0.088`), outperforming BM25, MiniLM, and BGE.

## 2. How to Launch Locally (100% Local on Laptop, Zero Cloud Dependency)

Run from the `ir2-testbed/` repository root:

```sh
python3 -m pip install -r pairs/23-search-r1/requirements.txt
python3 -m nltk.downloader stopwords
python3 pairs/23-search-r1/demo.py prepare --datasets scifact --systems bm25 minilm bge rrf ce
python3 pairs/23-search-r1/demo.py serve --dataset scifact --device auto --port 8000
```

Then open `http://127.0.0.1:8000/` in a browser:
- Click the **Quick cases** pills (`Hero #1`, `Hero #2`, `Failure`, `Backup wildcard`) to load all 6 systems and expand **Search-R1 trace**.
- Click **Live Audience Wildcard (Free text)** to enter any live question from the discussants or audience (the 5 pre-indexed baselines render immediately; Search-R1 runs live on the local checkpoint and renders its full trace right after, with metrics marked `N/A` and documents `unjudged`).

## 3. Offline Rehearsal & Fallback Plan

- **Zero-network / zero-GPU rehearsal** (standard library + committed synthetic fixtures):
  ```sh
  python3 pairs/23-search-r1/demo.py serve --fixture --port 8000
  ```
- **Cached live presets fallback**: All four verified SciFact classroom cases (`1266`, `1395`, `1344`, `1132`) load instantaneously in live mode from the precomputed baseline caches and official `runs/` + `traces/` without requiring live GPU/network access; the offline `--fixture` server above serves as an additional zero-dependency fallback.
