# Pair 28: ColPali (Faysse et al., ICLR 2025)

**Team:** Eman Sarfraz & Mouhamed Nourou Dine Cisse | **Model:** `vidore/colqwen2-v1.0` (Byaldi MaxSim) vs. `BM25Okapi` & `Mean Pool` (`vidore/colqwen2-v1.0` same-checkpoint + original `v0.1`-query FAISS run)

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

| Slice (N) | Multivector (`v1.0`) [95% CI] | BM25 [95% CI] | Mean Pool (`v0.1` q / `v1.0` doc) [95% CI] | Mean Pool (`v1.0` same-ckpt) [95% CI] | MV - BM25 (`p`) | MV - MP `v1.0` (`p`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Overall (50)** | **0.7526** [0.664, 0.833] | 0.5340 [0.428, 0.638] | 0.4096 [0.312, 0.510] | **0.4558** [0.359, 0.555] | **+0.2186** (`0.0006`*) | **+0.2968** (`<0.0001`*) |
| **Text (18)** | **0.8112** [0.712, 0.901] | 0.5896 [0.450, 0.717] | 0.4739 [0.294, 0.652] | **0.4914** [0.303, 0.674] | **+0.2216** (`0.0048`*) | **+0.3198** (`0.0029`*) |
| **Table (17)** | **0.6769** [0.492, 0.843] | 0.4622 [0.235, 0.685] | 0.3353 [0.195, 0.479] | **0.4455** [0.279, 0.612] | **+0.2147** (`0.0409`*) | **+0.2314** (`0.0123`*) |
| **Figure (15)** | **0.7681** [0.602, 0.917] | 0.5488 [0.377, 0.721] | 0.4166 [0.247, 0.595] | **0.4249** [0.277, 0.566] | +0.2193 (`0.1700`) | **+0.3432** (`0.0100`*) |

*\*Statistically significant at `alpha = 0.05` (`testbed.compare(a, b, seed=0)`). Single-gold overall `nDCG@5`: Multivector `v1.0` `0.6861` (Hit@1 `48% -> 62%`, Hit@5 `86% -> 92%`), BM25 `0.4649` (Hit@1 `26% -> 38%`, Hit@5 `64% -> 74%`), Mean Pool `v1.0` same-checkpoint `0.3677` (CI `[0.262, 0.476]`, Hit@1 `18% -> 38%`, Hit@5 `54% -> 70%`), Mean Pool `v0.1`-query `0.3656` (Hit@1 `14% -> 26%`, Hit@5 `56% -> 66%`). Initial `MV - Mean Pool (v0.1)` audited: `+0.3430` overall (`<0.0001`*), `+0.3373` text (`0.0014`*), `+0.3416` table (`0.0025`*), `+0.3515` figure (`0.0096`*); `BM25 - Mean Pool (v0.1)` overall: `+0.1244`, `p = 0.0767` (NS); `Pool v1.0 - Pool v0.1`: `+0.0462` audited (`p = 0.1729`, NS).*

**Post-Audit Clean-Baseline Verification (Discussant Follow-Up):**
Following our discussants' code review, we fixed three baseline issues in the codebase (`pdf_preprocessing.py` now exports Docling `TableItem` cells via `export_to_markdown`; `evaluate_testbed.ipynb` now uses regex `\w+` tokenization for BM25 and `vidore/colqwen2-v1.0` for Mean Pool queries; and 8 stale `mv_minus_bm25_audited` helper rows in `results/queries_evaluated.csv` were recomputed). Below are the exact **clean-baseline** numbers (`testbed.compare(a, b, seed=0)`):

| Slice (N) | MaxSim `v1.0` (Single / Audited) | Clean BM25 (`PyMuPDF` full text + `\w+`, Single / Audited) | Same-Ckpt Pool `v1.0` (Single / Audited) | MaxSim vs. Clean BM25 (Single / Audited) | MaxSim vs. Pool `v1.0` (Single / Audited) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Overall (50)** | **0.6861** / **0.7526** | 0.5833 / 0.6680 | 0.3677 / 0.4558 | +0.1028 (`p=0.068`) / +0.0846 (`p=0.084`) | **+0.3184 (`<0.0001`*)** / **+0.2968 (`<0.0001`*)** |
| **Text (18)** | **0.7310** / **0.8112** | 0.6685 / 0.7889 | 0.3634 / 0.4914 | +0.0625 (`p=0.406`) / +0.0223 (`p=0.702`) | **+0.3676 (`0.0008`*)** / **+0.3198 (`0.0029`*)** |
| **Table (17)** | **0.5815** / **0.6769** | 0.5502 / 0.5889 | 0.3686 / 0.4455 | +0.0313 (`p=0.728`) / +0.0880 (`p=0.314`) | +0.2129 (`p=0.061`) / **+0.2314 (`0.0123`*)** |
| **Figure (15)** | **0.7508** / **0.7681** | 0.5186 / 0.6128 | 0.3720 / 0.4249 | **+0.2322 (`p=0.086`)** / **+0.1553 (`p=0.180`)** | **+0.3788 (`0.0094`*)** / **+0.3432 (`0.0100`*)** |

*Notes: Adding full table cells via PyMuPDF (`lower().split()`) lifts audited BM25 from `0.5340` to `0.5762` (`+0.0422`, `MV - BM25 = +0.1765`, `p = 0.0006`); stripping punctuation (`\w+`) lifts it another `+0.0918` to `0.6680` (evaluated on the existing `+31` audited pool). Once BM25 is cleaned, the plain-text gap shrinks to `+0.022` while **Figures emerge as ColQwen2's largest win (`+0.232` single-gold / `+0.155` audited, 7x Text)**. Aligning Mean Pool queries to the same `vidore/colqwen2-v1.0` checkpoint against `embeddings_0.pt` only shifts single-gold from `0.3656` to `0.3677` and audited from `0.4096` to `0.4558` (`+0.0462`, `p = 0.173`, NS), confirming that MaxSim's `+0.2968` (`p < 0.0001`) gain over single-vector pooling comes from late interaction rather than checkpoint mismatch.*

## 3. Efficiency (310 Pages)

| Method | Index Artifact | Index Size | Mean Latency | Median Latency |
| :--- | :--- | :---: | :---: | :---: |
| **BM25** | `pages_text.csv` | **0.96 MB** | **0.41 ms/q** | **0.39 ms/q** |
| **Mean Pool** | `300_pages_Mean_Pool_index.faiss` | **0.15 MB** | 191.29 ms/q | 119.68 ms/q |
| **Multivector** | `300_pages_index` (233,354 patches) | 57.06 MB | 199.18 ms/q | 160.07 ms/q |

*Table above logs local evaluation latencies (`results/efficiency_summary.csv`). On Google Colab T4: Multivector indexing ~24.7 min (~4.78 s/page); T4 query latency ~1.34 ms/q (BM25), ~86.1 ms/q (Mean Pool), and ~161.2 ms/q (Multivector: 119 ms query encoding + 42 ms MaxSim scoring).*
