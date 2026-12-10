# Demo queries

Mixed SciFact corpus: every abstract twice, the human original (green) and its Llama-2 rewrite (orange). Left: BGE-small. Right: BGE-small fine-tuned with the debias penalty, alpha = 0.01 (chosen on dev).

`python reproduction/demo_app.py --data reproduction/data/scifact --models BAAI/bge-small-en-v1.5,models/bge-small-debias_alpha0.01 --no-share`

- **Hero**: claim 982, “Proteins synthesized at the growth cone are ubiquitinated at a higher rate than proteins from the cell body.” In the top 10 of BGE-small, the LLM copy is above its human twin in 5 of 5 pairs; after fine-tuning with the penalty (α = 0.01), in 1 of 5.
- **Failure**: claim 48, “A total of 1,000 people in the UK are asymptomatic carriers of vCJD infection.” The fix does not work here: the LLM copy is above its human twin in 4 of 4 pairs, before and after fine-tuning.
- **Spiral of silence (René)**: tab 3 of the same app replays René's saved Qwen2.5 passages with BM25 (no LLM, no GPU): pick a claim, see the human share of its top 10 fall over 3 rounds.
- **Wildcard**: proposed on the spot by the discussants or the room. Backup query: “Vitamin D deficiency increases the risk of depression.”

Fallback recording: https://drive.google.com/file/d/1-XDqS2NqOfOdLuSKXn2GJuy8votG4Yhp/view?usp=sharing
