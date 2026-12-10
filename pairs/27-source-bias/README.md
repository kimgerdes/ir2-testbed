# #27 Neural Retrievers Are Biased Towards LLM-Generated Content (Dai et al., KDD 2024)

Reproduction (`reproduce.ipynb`, `extra_checks.ipynb`): source bias on SciFact with the authors' Llama-2 rewrites, 7 retrievers, 300 and 1,109 queries, paired t-test + bootstrap CI (`reproduction/source_bias.py`, results in `reproduction/results_bias/`).
Method (`method.py`): BGE-small fine-tuned on SciFact train with the paper's debiasing penalty; alpha = 0.01 chosen on a dev split of train queries (`sweep_alpha.py`, `alpha_sweep.ipynb`, `results_alpha_sweep.json`). Reported row: `results.json`. Control alpha = 0, first run alpha = 0.5, ablation 0.05: `results_alpha*.json`.
```
python pairs/27-source-bias/method.py            # alpha = 0.01 -> runs/
python testbed.py score pairs/27-source-bias/runs --method "BGE-small + debias loss, alpha 0.01 (chosen on dev)" --pair 27-source-bias --against bge
```
Caveat: SciFact train and test share one corpus (196 of 300 test queries have a relevant paper seen in training), so SciFact gains are inflated; bias is measured on the 104 unseen test queries, quality on NFCorpus and ArguAna. Error analysis: `error_analysis_alpha0.01.txt`. Demo: `demo.md`. Slides: `slides.pdf`.
