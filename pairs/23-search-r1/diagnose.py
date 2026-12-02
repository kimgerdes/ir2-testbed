"""Protocol health check (no qrels, no scores): does the checkpoint emit well-formed <search>/<answer> actions
under each chat-template setting? Run on a few queries BEFORE the full run, then lock one configuration.

Usage: python pairs/23-search-r1/diagnose.py --device cuda [--n 10] [--model ID --revision SHA]"""
import argparse, sys
from pathlib import Path

PAIR = Path(__file__).resolve().parent
sys.path.insert(0, str(PAIR.parents[1])); sys.path.insert(0, str(PAIR))
import testbed
from search_r1 import (INSTRUCT_MODEL_ID, INSTRUCT_MODEL_REVISION, MODEL_ID, MODEL_REVISION, AgentConfig,
                       BM25Retriever, TransformersBackend, run_search_agent)

MULTIHOP = ["Who was the director of the film that starred the actor who played Forrest Gump?",
            "What is the capital of the country where the Eiffel Tower is located?",
            "Which university did the founder of Microsoft attend before dropping out?",
            "Who is the author of the novel on which the film Blade Runner is based?",
            "In which city was the lead singer of Queen born?"]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--n", type=int, default=10)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--model", default=MODEL_ID)
    ap.add_argument("--revision", default=MODEL_REVISION)
    ap.add_argument("--also-instruct", action="store_true", help="also test the official -it checkpoint")
    args = ap.parse_args()
    corpus, queries, _ = testbed.load("scifact")      # qrels discarded: this check never looks at relevance
    texts = list(queries.values())[:args.n] + MULTIHOP
    retriever = BM25Retriever(corpus)
    configs = [(args.model, args.revision, "off"), (args.model, args.revision, "on")]
    if args.also_instruct:
        configs += [(INSTRUCT_MODEL_ID, INSTRUCT_MODEL_REVISION, "on")]
    cfg = AgentConfig(max_new_tokens=256, temperature=0.0)
    for model, rev, ct in configs:
        backend = TransformersBackend(model, rev, args.device, chat_template=ct)
        backend.load()
        n_search = n_malformed = n_answer = 0
        print(f"\n===== {model.split('/')[-1]} chat_template={ct} device={backend.device} dtype={backend.dtype} =====")
        for t in texts:
            r = run_search_agent(t, retriever, backend, cfg)
            ok = sum(1 for e in r.events if e.action == "search" and e.status == "ok")
            bad = sum(1 for e in r.events if "<information>" in e.generation.text or e.status in {"invalid", "truncated"})
            n_search += ok > 0; n_malformed += bad > 0; n_answer += r.stop_reason == "answer"
            print(f"- {t[:70]!r}\n  searches={ok} malformed={bad > 0} stop={r.stop_reason} answer={r.answer!r}")
            for e in r.events[:2]:
                print("    ", e.action, e.status, repr(e.generation.text[:160]))
        k = len(texts)
        print(f"SUMMARY chat_template={ct}: with>=1 valid search {n_search}/{k}, malformed {n_malformed}/{k}, answered {n_answer}/{k}")
        del backend


if __name__ == "__main__":
    main()
