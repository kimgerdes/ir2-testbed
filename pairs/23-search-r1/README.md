# Search-R1 (Jin et al., 2025) + BM25 on the IR2 testbed

Pair: Ran, Hao. Method: the official Search-R1 3B PPO checkpoint writes `<search>` sub-queries; BM25 results of the original query and every sub-query are fused with RRF (k = 60).
```
pip install -r pairs/23-search-r1/requirements.txt && python -m nltk.downloader stopwords
python pairs/23-search-r1/method.py --datasets scifact nfcorpus arguana --device auto --resume   # GPU recommended; checkpoints every query
python testbed.py score pairs/23-search-r1/runs --method "Search-R1 (Qwen2.5-3B PPO) + BM25" --pair 23-search-r1 --against bm25
python pairs/23-search-r1/analyze_runs.py   # error analysis / hero and failure candidates
python pairs/23-search-r1/demo.py serve --fixture --port 8000   # offline demo rehearsal
```
Colab: `colab_run.ipynb`. Checkpoint `PeterJinGo/SearchR1-nq_hotpotqa_train-qwen2.5-3b-em-ppo-v0.2` is pinned (not stored in git).
