# Demo: ColPali vs. BM25 and Mean Pool (310-Page PDF Testbed)

Side-by-side web app running **BM25**, **Mean Pool (FAISS)**, and **Multivector ColQwen2 (Byaldi MaxSim)** on precomputed indexes over the 310 rendered PDF pages, with live custom-query search on a Colab T4 GPU and full-page visual inspection.

## 1. Hero: `q018` (`figure`, page 60 / `paper_05_page_008`)

*What does the scaling experiment show about model parameters versus training data?*

nDCG@5 (audited): **Multivector 1.00** (rank #1), **BM25 0.00**, **Mean Pool 0.00**. The query never names the paper; BM25 matches generic tokens (`model`, `training`, `data`) in other papers and Mean Pool blurs all ~753 visual patches into one vector, while MaxSim matches the scaling plot axes and curves directly.

## 2. Failure: `q036` (`figure`, page 164 / `paper_10_page_005`)

*How does the MTEB score change after adding MNTP and unsupervised contrastive learning?*

nDCG@5 (audited): **BM25 1.00** (rank #1), **Mean Pool 0.43** (rank #4), **Multivector 0.00**. Rare exact acronyms (`MNTP`, `MTEB`) give BM25 an immediate exact match, whereas Multivector retrieves five neighboring pages from the right paper (`[161, 168, 178, 177, 163]`) and misses page 164.

## 3. Wildcard

A live query proposed on the spot by the discussants or audience, typed directly into the search bar in Live GPU mode (~0.3 s across all 3 models). The room inspects the top retrieved PDF pages side by side, latency per model, and `2/3` / `3/3 agree` overlap badges.

## Fallback Recording

[2-minute fallback screen recording (Google Drive)](https://drive.google.com/file/d/1ZCmnvE_bHTVUdGgAZaDiH2_cM6AO1vtY/view?usp=drive_link) *(make sure Drive sharing is set to "Anyone with the link can view")*.
