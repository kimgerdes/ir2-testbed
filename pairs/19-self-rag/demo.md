# Demo: Self-RAG as a reranker, side by side with the spring cross-encoder

Open `demo/demo.html` in any browser, offline. For your own questions, run `python pairs/19-self-rag/demo/live.py` from the testbed root and open http://localhost:8000. On a GPU it ranks the BM25 top 20, each document read as in the evaluation. On a CPU it ranks the top 10 in about 75 s.

Each query shows the top 10 of BM25, the cross-encoder and Self-RAG. Green documents are labelled relevant. Click a Self-RAG document to see the prompt it read and its P([Relevant]). The ? button explains the rest.

## 1. Hero: SciFact 768

*Mercaptopurine is anabolized into the inactive methylmercaptopurine by thiopurine methyltrasnferase (TPMT).*

nDCG@10: BM25 0.32, cross-encoder 0.00, Self-RAG 1.00. The one relevant abstract is about NT5C2 and shares few words with the claim. BM25 ranks it 8th, the cross-encoder 12th, Self-RAG 1st. Our reading: Self-RAG knows that NT5C2, like TPMT, acts on thiopurines. The margin is thin, 0.967 against 0.953 for the next abstract.

## 2. Failure: SciFact 294

*Crossover hot spots are not found within gene promoters in Saccharomyces cerevisiae.*

nDCG@10: BM25 0.63, cross-encoder 1.00, Self-RAG 0.00. The cross-encoder ranks the relevant abstract 1st. Self-RAG gives it 0.85, but ten abstracts, most about yeast, score 0.87 to 0.99, so it falls to 11th. IsREL asks whether a passage is on topic, not whether it holds the evidence. Over whole datasets it calls 92% of the SciFact top 20 relevant and 80% of the NFCorpus top 20.

## 3. Wildcard

The room proposes a query. If it is a test query, `/` finds it and its labels show who wins. Otherwise we type it, pick NFCorpus, SciFact or Wikipedia, and press Rank. A new query has no labels, so the room judges the three columns. Answer shows Self-RAG's own answer to the same query. Backup: NFCorpus *Is Milk Good for Our Bones?* (Self-RAG 0.70, cross-encoder 0.58, BM25 0.38).

## For the questions

The PopQA tab ranks Contriever's top 10 for 12 questions. Mean nDCG@10: Contriever 0.793, cross-encoder 0.826, Self-RAG 0.793.

The Generation tab compares Self-RAG with Llama2 7B on 42 items. Hero: *In what city was John Keating born?* Self-RAG keeps Hobart over Chicago by 0.01. Failure: *In what country is Oscar?* It skips retrieval (0.10) and answers wrong from memory.

The Experiment tab asks the same items as a question and as a statement. The retrieval decision never changes, but some answers do. *John Keating was born in* gets Chicago instead of Hobart.

## Fallback recording

[`demo/fallback.mp4`](demo/fallback.mp4), 1 min 42 s on the offline page: the three queries, then the Generation hero and failure, and the question against the statement.
