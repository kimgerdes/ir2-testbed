# Search-R1 classroom demo

Run these commands from the repository root with Python 3.10+ in the active environment. The server binds to loopback. Keep its terminal open and use a second terminal for browser and API commands.

## Offline rehearsal

```sh
python3 pairs/23-search-r1/demo.py serve --fixture --port 8000
```

Open the page from the second terminal. On macOS, Linux and Windows the Python browser module uses the system browser.

```sh
python3 -m webbrowser -t http://127.0.0.1:8000/
```

The amber **Fixture replay · Synthetic** banner identifies three scripted records. Start with Hero rehearsal to see the storage document move up the ranking. Switch to Failure rehearsal to show a repeated search drifting toward canopy light. For the backup wildcard, select **Backup wildcard** (`fixture-wildcard`) and run the comparison. The exact text is “Which walking route avoids the main traffic corridor?” In Free text mode the fixture accepts only the three recorded texts. Free text has no qrels, even when it matches a benchmark question. Metrics read N/A and documents are unjudged. The synthetic benchmark presets also lack judgments and timings.

## Prepare and warm the live server

Allow time before class for the dataset, baseline caches and models to download. A cold launch builds the in-memory BM25 index and dense embeddings and loads the cross-encoder and pinned Search-R1 checkpoint before the URL appears. Use a machine with sufficient memory for the checkpoint. Stop any previous server on port 8000 with Ctrl-C.

```sh
python3 -m pip install -r pairs/23-search-r1/requirements.txt
python3 -m nltk.downloader stopwords
python3 pairs/23-search-r1/demo.py prepare --datasets scifact --systems bm25 minilm bge rrf ce
python3 pairs/23-search-r1/demo.py serve --dataset scifact --device auto --port 8000
```

Open the same browser URL and check the **Live testbed** banner and any unavailable resources. Read the server's readiness report in the second terminal.

```sh
curl -fsS http://127.0.0.1:8000/api/status | python3 -m json.tool
```

Warm up once with a benchmark query. Wait for the baseline table and then the Search-R1 trace, and keep this process running through class. Benchmark baselines reuse prepared rankings. Free text runs query-time baselines. Search-R1 performs inference for either input mode. Each method reports its source and status. In a live run, inspect any timeout or incomplete trace before interpreting its ranking.

For a judged hero and failure, first finish the full evaluation using the pair README and freeze the runs, settings and scores. Compare Search-R1 and a named baseline on the same dataset and query using their per-query nDCG@10 values. Save the dataset, qid, comparator and delta for one positive case and one negative case, if both exist. Show their actual judged documents alongside the trace. Use the rehearsal records if full results are pending and keep the fixture banner visible.

## Network-off and terminal fallback

For a disconnected classroom, switch to the offline rehearsal command above. It uses Python's standard library and the committed records. If only the browser fails, keep the server running and inspect the JSON in the terminal. This example returns the backup wildcard's two rankings, Search-R1 events and provenance from the fixture server.

```sh
curl -fsS http://127.0.0.1:8000/api/search \
  -H 'Content-Type: application/json' \
  -d '{"dataset":"fixture","mode":"benchmark","qid":"fixture-wildcard","methods":["bm25","search-r1"],"top_k":3}' \
  | python3 -m json.tool
```

For a live terminal fallback, use the loaded dataset and a qid returned by its status endpoint in the same command.

## Two-minute recording checklist

- **0:00–0:15** Show the provenance banner, dataset and query mode. Identify synthetic rehearsal or live evaluation aloud.
- **0:15–0:50** Run the hero. Show the six-method summary, compare the first documents with BM25, then change the comparison baseline without rerunning.
- **0:50–1:20** Run the failure. Expand Search-R1 trace, read a search action and inspect its evidence. Connect the query drift to a document in the ranking.
- **1:20–1:50** Run a free-text question. In fixture mode use the exact backup wildcard text. Point to the N/A explanation and unjudged documents.
- **1:50–2:00** Keep the mode banner and summary on screen. Stop the recording, replay it locally and check that the query, rankings and trace are legible.
