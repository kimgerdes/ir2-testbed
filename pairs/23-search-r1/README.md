# Search-R1 (Jin et al., 2025) + BM25 on the IR2 testbed

Pair: Ran Lu, Hao Xiao. Method: official Search-R1 3B-Instruct PPO checkpoint emits `<search>` sub-queries fused with original BM25 via RRF (k=60).
```
pip install -r pairs/23-search-r1/requirements.txt && python -m nltk.downloader stopwords
python pairs/23-search-r1/method.py --datasets scifact nfcorpus arguana --device auto --resume
python testbed.py score pairs/23-search-r1/runs --method "Search-R1 (Qwen2.5-3B-Instruct PPO) + BM25" --pair 23-search-r1 --against bm25
python pairs/23-search-r1/demo.py serve --dataset scifact --port 8000   # or --fixture for offline rehearsal
```
Reproduction: `reproduce.ipynb` (HotpotQA 300q). Checkpoint `PeterJinGo/SearchR1-nq_hotpotqa_train-qwen2.5-3b-it-em-ppo` is pinned (not in git).
