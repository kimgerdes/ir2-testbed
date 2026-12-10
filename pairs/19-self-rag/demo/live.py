"""The demo, from the testbed root: python pairs/19-self-rag/demo/live.py   (opens http://localhost:8000)
Serves demo.html with a question box. Answer: BM25 (or a Wikipedia search) finds the passages, the spring cross-encoder
scores them, and Self-RAG 7B answers step by step. Rank: the BM25 top 20 (10 on a CPU) reordered by the cross-encoder
and by Self-RAG's [Relevant], side by side. It runs on the CUDA GPU whenever there is one: the 4-bit model, 5 passages
per answer, the first 200 words of each document, and in Rank the evaluation's prompt. At start it prints one score next
to the evaluation's. An NVIDIA GPU that this PyTorch does not see stops it with a message, not a slow CPU run. Without a
GPU, or with --cpu, a 4-bit GGUF copy runs through llama.cpp on 3 passages of 80 words, about a minute per answer (pip
install -r demo/requirements-cpu.txt, 4 GB downloaded once). --llama2 adds the Llama2 7B baselines on a GPU with about
10 GB, and ChatGPT answers too when OPENAI_API_KEY is set. The question box completes what you type with Google's
autocomplete (the typed text goes to Google, as in a browser's address bar), or offline from the corpus queries and
titles (--no-google, or no internet)."""
import argparse, collections, importlib.util, json, math, os, re, shutil, subprocess, sys, threading, time, urllib.parse, urllib.request, webbrowser
from pathlib import Path

if os.name == "nt" and not sys.flags.utf8_mode:  # the testbed reads its files in the system encoding
    sys.exit(subprocess.call([sys.executable, "-X", "utf8", *sys.argv]))
from http.server import ThreadingHTTPServer, SimpleHTTPRequestHandler
import numpy as np
sys.path.insert(0, str(Path(__file__).absolute().parents[1]))
from method import HERE, DATASETS, load_model, testbed
from examples import CPU, DEMO, GPU, K, LOCAL, SelfRAG, answer, ask_chatgpt, base_prompt, baselines


def preprocessor():
    """testbed.bm25_search's tokenizer: stemmed words without stopwords."""
    import nltk
    from nltk.corpus import stopwords
    from nltk.stem import PorterStemmer
    from sklearn.feature_extraction.text import CountVectorizer
    nltk.download("stopwords", quiet=True)
    sw, porter, analyze = set(stopwords.words("english")), PorterStemmer(), CountVectorizer().build_analyzer()
    return lambda t: [porter.stem(x) for x in analyze(t) if x not in sw]


def wikipedia(q, cut, n=K):
    """The first n Wikipedia search results for q, introductions only, each shortened by cut."""
    params = urllib.parse.urlencode({"action": "query", "generator": "search", "gsrsearch": q, "gsrlimit": n, "prop": "extracts",
                                     "exintro": 1, "explaintext": 1, "exlimit": n, "format": "json"})
    req = urllib.request.Request("https://en.wikipedia.org/w/api.php?" + params, headers={"User-Agent": "ir2-selfrag-demo/1.0"})
    try:
        with urllib.request.urlopen(req, timeout=15) as r:
            pages = json.load(r).get("query", {}).get("pages", {}).values()
    except OSError as e:
        raise RuntimeError("Wikipedia did not answer: pick NFCorpus or SciFact") from e
    return [cut(p["title"], p.get("extract", "")) for p in sorted(pages, key=lambda p: p["index"])]


def google(q):
    """Google's autocomplete for q."""
    params = urllib.parse.urlencode({"client": "firefox", "hl": "en", "ie": "utf-8", "oe": "utf-8", "q": q})
    req = urllib.request.Request("https://suggestqueries.google.com/complete/search?" + params, headers={"User-Agent": "ir2-selfrag-demo/1.0"})
    with urllib.request.urlopen(req, timeout=1.5) as r:
        return json.loads(r.read().decode("utf-8"))[1]


def completer(texts):
    """Offline autocomplete: how the typed words go on in texts, the most frequent continuations first."""
    lines = "\n".join(dict.fromkeys(" ".join(t.lower().split()) for t in texts if t.strip()))

    def complete(q, n=8):
        words = q.lower().split()
        if not words:
            return []
        done, last = (words, "") if q[-1].isspace() else (words[:-1], words[-1])
        for k in range(min(3, len(done)), -1 if last else 0, -1):
            ctx = "".join(re.escape(w) + " " for w in done[len(done) - k:])
            hits = collections.Counter(m.group(1) for m in re.finditer(rf"(?:^| ){ctx}{re.escape(last)}(\S*(?: \S+){{0,5}})", lines, re.M))
            hits = sorted((h for h in hits if h), key=lambda h: (-hits[h], len(h)))[:n]
            if hits:
                return [" ".join(done + [last + h]) for h in hits]
        return []
    return complete


def main(args):
    import torch
    gpu = torch.cuda.is_available() and not args.cpu
    if not gpu and not args.cpu and shutil.which("nvidia-smi"):
        sys.exit(f"There is an NVIDIA GPU, but PyTorch {torch.__version__} of {sys.executable} does not see it. "
                 "Activate the GPU environment (conda activate selfrag), or pass --cpu to run without it.")
    from rank_bm25 import BM25Okapi
    from sentence_transformers import CrossEncoder

    def cut(title, text):
        """A document as Self-RAG reads it. On a GPU as in the evaluation: the first 200 words of title and abstract."""
        title = " ".join(title.split())
        return [title, " ".join(text.split()[:testbed.MAX_WORDS - len(title.split()) if gpu else 80])]

    preprocess = preprocessor()
    index, texts = {}, []
    for name in DATASETS:
        corpus, queries, _ = testbed.load(name)
        texts += list(queries.values()) + [c["title"] for c in corpus.values()]
        first = {}
        index[name] = {"ids": list(corpus), "docs": [cut(c["title"], c["text"]) for c in corpus.values()],
                       "copy": np.array([first.setdefault((c["title"], c["text"]), i) != i for i, c in enumerate(corpus.values())]),
                       "bm25": BM25Okapi([preprocess(t) for t in testbed.doc_texts(corpus)], k1=1.2, b=0.75)}
    ce = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2", device="cuda" if gpu else "cpu")
    sr, k, depth = SelfRAG(GPU(*load_model()) if gpu else CPU(path=args.gguf, threads=args.threads)), K if gpu else 3, 20 if gpu else 10
    max_new = 100 if gpu else 60
    if gpu:  # warms the GPU up, and shows it gives the evaluation's number for the hero's relevant abstract
        corpus, queries, _ = testbed.load("scifact")
        doc = cut(corpus["6421792"]["title"], corpus["6421792"]["text"])
        sr.relevance("warm up", doc)
        start = time.time()
        got = sr.relevance(queries["768"], doc)  # the path live Rank takes
        logit = json.load(open(HERE / "cache" / "scifact.json"))["768 6421792"][0]
        print(f"GPU check: P([Relevant]) {got:.3f} ({1 / (1 + math.exp(-logit)):.3f} in the evaluation), "
              f"one document in {time.time() - start:.1f} s", flush=True)
    llama = GPU(*load_model(LOCAL["llama2"])) if gpu and args.llama2 else None
    chat = None
    if os.environ.get("OPENAI_API_KEY") and importlib.util.find_spec("openai"):
        from openai import OpenAI
        chat = OpenAI()
    status = {"device": torch.cuda.get_device_name(0) if gpu else "CPU (llama.cpp)", "llama2": bool(llama),
              "chatgpt": args.openai_model if chat else None, "depth": depth}

    def timed(f):
        def run(**kw):
            t = time.time()
            return f(**kw) | {"time": time.time() - t}
        return run

    def bm25(q, corpus, n):
        """The BM25 top n, without the second copy of an abstract NFCorpus stores under two ids."""
        s = index[corpus]["bm25"].get_scores(preprocess(q))
        top = np.argsort(-s, kind="stable")
        return top[~index[corpus]["copy"][top]][:n], s

    @timed
    def ask(q, corpus):
        if corpus == "wikipedia":
            passages = wikipedia(q, cut)[:k]
        else:
            passages = [index[corpus]["docs"][j] for j in bm25(q, corpus, k)[0]]
        ce_scores = ce.predict([[q, t + " " + x] for t, x in passages], show_progress_bar=False).tolist() if passages else []
        return {"passages": passages, "ce": ce_scores, "first": sr.first(q)}

    @timed
    def off(q):
        return sr.off(q, max_new)

    written = {}

    @timed
    def cand(q, passage, sep="\n"):
        """Self-RAG's answer from one passage, kept. sep joins title and text: the paper's line break for Answer, the
        ranking's space for a document opened in Rank, so its answer continues the prompt Rank scored."""
        key = (q, sep, *passage)
        if key not in written:
            written[key] = sr.continuations(sr.head(q), [passage], 1, max_new, sep=sep)[0]
        return written[key]

    @timed
    def base(q, passages):
        out = {}
        if llama:
            out["llama2"] = dict(zip(("closed", "rag"), (answer({}, t) for t in baselines(llama, q, passages))))
        if chat:
            out["chatgpt"] = {k: answer({}, ask_chatgpt(chat, args.openai_model, p)) for k, p in (("closed", base_prompt(q)), ("rag", base_prompt(q, passages)))}
        return out

    @timed
    def rank(q, corpus, k=None):
        n = max(1, min(int(k or depth), 50))
        if corpus == "wikipedia":
            docs = {t: [t, x] for t, x in wikipedia(q, cut, min(n, 20))}  # its extracts API returns at most 20
            ids, bm = list(docs), [None] * len(docs)
        else:
            top, s = bm25(q, corpus, n)
            ids, bm = [index[corpus]["ids"][j] for j in top], s[top].tolist()
            docs = {index[corpus]["ids"][j]: index[corpus]["docs"][j] for j in top}
        c = ce.predict([[q, docs[d][0] + " " + docs[d][1]] for d in ids], show_progress_bar=False).tolist() if ids else []
        return {"ids": ids, "bm25": bm, "ce": c, "docs": docs}

    @timed
    def isrel(q, passages):
        return {"scores": [sr.relevance(q, p) for p in passages]}

    items = HERE / "cache" / "examples" / "items.json"
    local = completer(texts + ([it["q"] for it in json.load(open(items, encoding="utf-8"))] if items.exists() else []))
    skip_google = [float("inf") if args.no_google else 0.0]

    def suggest(q, corpus=None):
        if time.time() > skip_google[0]:
            try:
                return {"source": "google", "items": google(q)}
            except Exception:
                skip_google[0] = time.time() + 60
        return {"source": "local", "items": local(q)}

    routes = {"/api/ask": ask, "/api/off": off, "/api/cand": cand, "/api/base": base, "/api/rank": rank, "/api/isrel": isrel}
    lock = threading.Lock()

    class Handler(SimpleHTTPRequestHandler):
        def __init__(self, *a, **kw):
            super().__init__(*a, directory=str(DEMO), **kw)

        def log_message(self, *a):
            pass

        def reply(self, obj, code=200):
            data = json.dumps(obj).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            if self.path == "/api/status":
                return self.reply(status)
            if self.path == "/":
                self.path = "/demo.html"
            super().do_GET()

        def do_POST(self):
            if self.path != "/api/suggest" and self.path not in routes:
                return self.send_error(404)
            try:
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                if self.path == "/api/suggest":
                    return self.reply(suggest(**body))
                with lock:  # one model call at a time; suggestions do not wait
                    self.reply(routes[self.path](**body))
            except Exception as e:
                self.reply({"error": str(e) if isinstance(e, RuntimeError) else f"{type(e).__name__}: {e}"}, 500)

    for port in range(args.port, args.port + 10):
        try:
            server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
            break
        except OSError:
            print(f"port {port} is taken", flush=True)
    url = f"http://localhost:{port}"
    print(f"{url}   Self-RAG on {status['device']}   Llama2: {'on' if llama else 'off'}   ChatGPT: {status['chatgpt'] or 'off'}", flush=True)
    if not args.no_browser:
        threading.Timer(1, webbrowser.open, [url]).start()
    server.serve_forever()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--llama2", action="store_true", help="also load Llama2 7B for the baselines (GPU with about 10 GB)")
    p.add_argument("--openai-model", default="gpt-3.5-turbo")
    p.add_argument("--no-browser", action="store_true")
    p.add_argument("--no-google", action="store_true", help="complete the question box offline, without Google")
    p.add_argument("--cpu", action="store_true", help="run on the CPU, even with a GPU")
    p.add_argument("--gguf", help="CPU: a local GGUF file instead of the downloaded Q4_K_M")
    p.add_argument("--threads", type=int, help="CPU: llama.cpp threads (default: all logical cores)")
    main(p.parse_args())
