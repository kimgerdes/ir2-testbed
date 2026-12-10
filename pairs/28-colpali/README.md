# Pair 28: ColPali (Faysse et al., ICLR 2025)

**Team:** Eman Sarfraz & Mouhamed Nourou Dine Cisse | **Model:** `vidore/colqwen2-v1.0` (Byaldi MaxSim) vs. `BM25Okapi` (Docling) & `Mean Pool` (`v1.0` same-checkpoint control + `v0.1`-query FAISS run)

## How to Run

```bash
pip install -r requirements.txt
python testbed/download_papers.py                # 14 arXiv PDFs -> data/pdfs/
python testbed/pdf_preprocessing.py              # 310 page PNGs + Docling pages_text.csv
jupyter notebook reproduce.ipynb                 # ViDoRe DocVQA & ArxivQA (N=500 each)
jupyter notebook testbed/evaluate_testbed.ipynb  # 310-page PDF testbed + testbed.compare
python testbed/compare_stats.py                  # offline 95% CIs & paired t-test check
```

*No BEIR `results.json`: ColPali retrieves rendered PDF page images, not plain-text passages. We evaluate on our 310-page PDF testbed (14 arXiv papers, 50 typed queries, blind-audited `+31` relevant pages across `25/50` queries) using the repo's `testbed.compare(a, b, seed=0)`.*

## 1. ViDoRe Reproduction (`reproduce.ipynb`, N = 500 each)

| Dataset | Paper ColPali-v1.0 | Paper ColQwen2-v1.0 | Ours (ColQwen2-v1.0) | Delta vs. ColQwen2-v1.0 |
| :--- | :---: | :---: | :---: | :---: |
| **DocVQA** (`test_subsampled`) | 0.544 | 0.558 | **0.5514** | -0.0066 |
| **ArxivQA** (`test_subsampled`) | 0.791 | 0.864 | **0.8811** | +0.0171 |

## 2. 310-Page PDF Testbed (`testbed/evaluate_testbed.ipynb`, Audited `nDCG@5`)

| Slice (N) | Multivector (`v1.0`) [95% CI] | BM25 [95% CI] | Mean Pool (`v0.1` q / `v1.0` doc) [95% CI] | Mean Pool (`v1.0` same-ckpt, single-gold) | MV - BM25 (`p`) | MV - MP (`p`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Overall (50)** | **0.7526** [0.664, 0.833] | 0.5340 [0.428, 0.638] | 0.4096 [0.312, 0.510] | **0.5290** | **+0.2186** (`0.0006`*) | **+0.3430** (`<0.0001`*) |
| **Text (18)** | **0.8112** [0.712, 0.901] | 0.5896 [0.450, 0.717] | 0.4739 [0.294, 0.652] | **0.6478** | **+0.2216** (`0.0048`*) | **+0.3373** (`0.0014`*) |
| **Table (17)** | **0.6769** [0.492, 0.843] | 0.4622 [0.235, 0.685] | 0.3353 [0.195, 0.479] | **0.3973** | **+0.2147** (`0.0409`*) | **+0.3416** (`0.0025`*) |
| **Figure (15)** | **0.7681** [0.602, 0.917] | 0.5488 [0.377, 0.721] | 0.4166 [0.247, 0.595] | **0.5357** | +0.2193 (`0.1700`) | **+0.3515** (`0.0096`*) |

*\*Statistically significant at `alpha = 0.05` (`testbed.compare(a, b, seed=0)`). Single-gold overall `nDCG@5`: Multivector `v1.0` `0.6861`, BM25 `0.4649`, Mean Pool `v0.1`-query `0.3656`, Mean Pool `v1.0` same-checkpoint `0.5290`. `BM25 - Mean Pool (v0.1)` overall: `+0.1244`, `p = 0.0767` (NS).*

**Mean Pool Checkpoint Disclosure (Transparency Note):** In `testbed/evaluate_testbed.ipynb`, the FAISS Mean Pool index averages the saved `vidore/colqwen2-v1.0` document patch vectors (`embeddings_0.pt`), while Cell 5 encodes queries with `vidore/colqwen2-v0.1`. That `v1.0`-doc / `v0.1`-query mismatch lowers the FAISS score (`0.3656` single-gold / `0.4096` audited). To isolate the pure late-interaction effect without any checkpoint mismatch, we also report our controlled **same-checkpoint `vidore/colqwen2-v1.0` Mean Pool** run (both docs and queries from `v1.0`, single-gold): **`0.5290`** overall (`Text 0.6478`, `Table 0.3973`, `Figure 0.5357`), where MaxSim still outperforms Mean Pool significantly (**`+0.1330`**, Wilcoxon **`p = 0.0381`**; `22` wins / `16` ties / `12` losses). We keep `evaluate_testbed.ipynb` pinned to the exact run that generated the blind-audited pool (`+31` pages) so every CSV and slide remains reproducible.

## 3. Efficiency (310 Pages)

| Method | Index Artifact | Index Size | Mean Latency | Median Latency |
| :--- | :--- | :---: | :---: | :---: |
| **BM25** | `pages_text.csv` | **0.96 MB** | **0.41 ms/q** | **0.39 ms/q** |
| **Mean Pool** | `300_pages_Mean_Pool_index.faiss` | **0.15 MB** | 191.29 ms/q | 119.68 ms/q |
| **Multivector** | `300_pages_index` (233,354 patches) | 57.06 MB | 199.18 ms/q | 160.07 ms/q |

*Colab T4 indexing time for Multivector: ~24.7 min (~4.78 s/page); T4 query latency: ~161 ms/q (42 ms pure CPU MaxSim).*
