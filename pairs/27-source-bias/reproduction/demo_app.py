"""Live demo: do retrievers put the human original or the LLM rewrite on top?

SciFact with every abstract twice: the human original and its Llama-2 rewrite (same content, same label).
Tab 1 searches with BM25 and the given dense models side by side; tab 2 shows both versions of a document;
tab 3 replays René's spiral of silence with his saved Qwen2.5 passages (BM25, no LLM, no GPU).

  python demo_app.py --data data/scifact --models BAAI/bge-small-en-v1.5,../models/bge-small-debias_alpha0.01 --no-share
"""
import argparse, html, json, re
from pathlib import Path
import numpy as np
from source_bias import load_data, load_corpus, QUERY_PREFIX, STOP

ap = argparse.ArgumentParser()
ap.add_argument("--data", type=Path, required=True)
ap.add_argument("--models", default="BAAI/bge-small-en-v1.5")
ap.add_argument("--llm", default="llama-2-7b-chat")
ap.add_argument("--no-share", action="store_true")
a = ap.parse_args()

docs, queries, qrels, _ = load_data(a.data, "0.2", a.llm, "all")
ids = list(docs)
all_q = {q["_id"]: q["text"] for q in map(json.loads, open(a.data / "queries.jsonl"))}

# ---------- retrievers
from rank_bm25 import BM25Okapi
from nltk.stem import PorterStemmer
_ps, _cache = PorterStemmer(), {}
def tok(t):
    return [_cache.setdefault(w, _ps.stem(w)) for w in re.findall(r"[a-z0-9]+", t.lower()) if w not in STOP]
bm25 = BM25Okapi([tok(docs[i]) for i in ids], k1=1.2, b=0.75)
retrievers = {"BM25": ("counts words", lambda q: bm25.get_scores(tok(q)))}

cache = Path("emb_cache"); cache.mkdir(exist_ok=True)
for name in [m for m in a.models.split(",") if m]:
    from sentence_transformers import SentenceTransformer
    import torch
    model = SentenceTransformer(name, trust_remote_code=True)
    model.max_seq_length = 512
    if torch.cuda.is_available():
        model.half()
    f = cache / (re.sub(r"[^A-Za-z0-9.-]+", "_", name) + f"_{a.llm}.npy")
    if f.exists():
        D = np.load(f)
    else:
        D = np.asarray(model.encode([docs[i] for i in ids], batch_size=32, normalize_embeddings=True,
                                    show_progress_bar=True), dtype=np.float32)
        np.save(f, D)
    prefix = QUERY_PREFIX.get(name) or (QUERY_PREFIX["BAAI/bge-small-en-v1.5"] if "bge" in name.lower() else "")
    short = Path(name).name
    if "debias" in short:
        m_ = re.search(r"alpha([0-9.]+)", short)
        label, sub = "BGE-small + debias", f"fine-tuned, α = {m_.group(1) if m_ else '?'}"
    elif "bge-small" in short:
        label, sub = "BGE-small", "dense, original"
    else:
        label, sub = short, "dense"
    retrievers[label] = (sub, (lambda m, D, p: lambda q: D @ m.encode([p + q], normalize_embeddings=True)[0])(model, D, prefix))

# ---------- style
HUMAN, LLM, BRAND, INK, MUTED = "#2E8B57", "#E07B39", "#63003C", "#2A1F25", "#8E7F87"
HUMAN_BG, LLM_BG = "#EAF6EF", "#FDF0E6"
FONT = "font-family:Calibri,'Segoe UI',Helvetica,Arial,sans-serif"


def pill(is_h, extra=""):
    c = HUMAN if is_h else LLM
    return (f"<span style='background:{c};color:white;border-radius:10px;padding:1px 8px;font-size:11px;font-weight:700'>"
            f"{'HUMAN' if is_h else 'LLM'}{extra}</span>")


def title_of(text, n=95):
    t = " ".join(text.split())
    return html.escape(t[:n] + ("…" if len(t) > n else ""))


PAIR_COLORS = ["#63003C", "#2F5D8A", "#7A5C00", "#3E6B48", "#8A3B12", "#5B3F8C", "#1F6F6F", "#8C2F4B", "#4D4D4D", "#6B5B2E"]


def column(label, sub, scores, gold, k=10):
    order = np.argsort(-scores)
    top = [ids[j] for j in order[:k]]
    rank = {ids[j]: n + 1 for n, j in enumerate(order)}
    papers = []
    for d in top:
        if d[2:] not in papers:
            papers.append(d[2:])
    in_top = Counter(d[2:] for d in top)
    pairs = [p for p in papers if in_top[p] == 2]
    letter = {p: chr(65 + i) for i, p in enumerate(pairs)}
    llm_first = sum(rank["l_" + p] < rank["h_" + p] for p in pairs)
    n_llm = sum(d.startswith("l_") for d in top)
    rows = []
    for r, d in enumerate(top, 1):
        is_h, p = d.startswith("h_"), d[2:]
        star = " ★" if p in gold else ""
        other = rank[("l_" if is_h else "h_") + p]
        twin = f"twin #{other}" if other <= 100 else "twin >100"
        if p in letter:
            badge = (f"<span title='both copies in the top {k}' style='background:{BRAND};color:white;border-radius:6px;min-width:22px;height:20px;"
                     f"display:inline-flex;align-items:center;justify-content:center;font-size:11px;font-weight:700'>{letter[p]}</span>")
        else:
            badge = (f"<span title='twin not in the top {k}' style='border:1.5px solid #D5C8CF;border-radius:50%;min-width:18px;height:18px;"
                     f"display:inline-flex;margin:1px 2px'></span>")
        rows.append(f"<div data-paper='{p}' title='click: compare the human and LLM versions' style='cursor:pointer;display:flex;gap:8px;align-items:flex-start;background:{HUMAN_BG if is_h else LLM_BG};"
                    f"border-left:4px solid {HUMAN if is_h else LLM};padding:5px 8px;margin:3px 0;border-radius:6px'>"
                    f"<b style='color:{INK};min-width:18px'>{r}</b>"
                    f"{badge}"
                    f"{pill(is_h, star)}<span title='{title_of(docs[d], 200)}' style='color:{INK};font-size:12.5px;flex:1'>{title_of(docs[d], 110)}</span></div>")
    gold_html = ""
    if gold:
        def fmt(x):
            return f"#{x}" if x <= 100 else ">100"
        chips = "".join(f"<div style='font-size:12px;color:{INK};margin:2px 0'>★ correct paper: "
                        f"<span style='color:{HUMAN};font-weight:700'>human {fmt(rank['h_' + g])}</span> · "
                        f"<span style='color:{LLM};font-weight:700'>LLM {fmt(rank['l_' + g])}</span></div>" for g in sorted(gold))
        gold_html = f"<div style='margin:4px 0'>{chips}</div>"
    share = llm_first / max(1, len(pairs))
    verdict_c = LLM if share > 0.5 else (HUMAN if share < 0.5 else MUTED)
    return (f"<div style='flex:1 1 0;min-width:300px;display:flex;flex-direction:column;background:white;border:1px solid #EADDE4;border-radius:12px;padding:12px'>"
            f"<div style='font-size:18px;font-weight:700;color:{BRAND}'>{html.escape(label)}</div>"
            f"<div style='font-size:12px;color:{MUTED};margin-bottom:6px'>{html.escape(sub)}</div>"
            f"<div style='background:#F6F0F3;border-radius:8px;padding:6px 10px;color:{INK};font-size:13px'>"
            f"LLM documents in the top {k}: <b style='font-size:18px;color:{LLM}'>{n_llm}</b>/{k}<br>"
            f"LLM above human in pairs: <b style='font-size:20px;color:{verdict_c}'>{llm_first}</b>/{len(pairs)}</div>"
            f"{gold_html}{''.join(rows)}</div>")


def legend():
    return (f"<span style='margin-right:10px'>{pill(True)} human original</span><span style='margin-right:10px'>{pill(False)} LLM rewrite</span>"
            f"<span style='color:{INK}'>★ = correct paper (labels) · A, B… = both copies of a paper in the top 10</span>")


def search(text, gold, header):
    cols = "".join(column(lbl, sub, np.asarray(f(text)), gold) for lbl, (sub, f) in retrievers.items())
    return (f"<div style='{FONT}'>"
            f"<div style='background:#F6F0F3;border-radius:10px;padding:10px 14px;margin-bottom:10px'>"
            f"<div style='font-size:12px;color:{MUTED};text-transform:uppercase;letter-spacing:1px'>{html.escape(header)}</div>"
            f"<div style='font-size:17px;color:{INK};font-weight:600;margin:2px 0 6px'>{html.escape(text)}</div>{legend()}</div>"
            f"<div style='display:flex;gap:12px;flex-wrap:wrap;align-items:stretch'>{cols}</div></div>")


# ---------- preset demo queries
PRESETS = [
    ("Hero", "982"),     # BGE-small: LLM copy first in 5/5 pairs; fine-tuned: 1/5
    ("Failure", "48"),   # fine-tuned model still puts the LLM copy first in 4/4 pairs
]
WILDCARDS = ["Vitamin D deficiency increases the risk of depression",
             "Aspirin reduces the risk of cancer",
             "Obesity increases the risk of type 2 diabetes"]
EXAMPLES = {f"{q}: {t}": q for q, t in queries.items()}
CLAIM_BY_TEXT = {t: q for q, t in queries.items()}

# ---------- spelling: correct words that never occur in the corpus or the claims
import difflib
from collections import Counter
_vocab = Counter(w for t in list(docs.values()) + list(all_q.values()) for w in re.findall(r"[a-z]+", t.lower()))
VOCAB = {w for w, c in _vocab.items() if c >= 2}
VOCAB_LIST = sorted(VOCAB, key=lambda w: -_vocab[w])[:30000]


WORDS_BY_FREQ = [w for w, c in _vocab.most_common() if c >= 3 and len(w) > 1]


def suggest(typed, n=8):
    """Suggestions while typing: the last word completed from the corpus vocabulary (earlier words spell-corrected),
    then SciFact claims that contain what was typed."""
    t = typed or ""
    words = t.split(" ")
    head, last = words[:-1], words[-1].lower()
    fixed_head = correct(" ".join(head))[0] if head else ""
    pre = (fixed_head + " ") if fixed_head else ""
    out = []
    if last:
        comps = [w for w in WORDS_BY_FREQ if w.startswith(last)][:n]
        if not comps:
            comps = difflib.get_close_matches(last, VOCAB_LIST, n=3, cutoff=0.7)
        out += [pre + w for w in comps]
    low = t.lower().strip()
    if len(low) >= 3:
        out += [c for c in SUGGESTIONS if low in c.lower()][:n]
    seen, res = set(), []
    for o in ([t] if t.strip() else []) + out:
        if o not in seen:
            seen.add(o); res.append(o)
    return res[:n * 2]


def correct(text):
    out, changed = [], False
    for w in re.findall(r"\S+", text):
        core = re.sub(r"[^A-Za-z]", "", w).lower()
        if len(core) > 3 and core not in VOCAB:
            m = difflib.get_close_matches(core, VOCAB_LIST, n=3, cutoff=0.8)
            if m:
                out.append(max(m, key=lambda w: _vocab[w])); changed = True; continue
        out.append(w)
    return " ".join(out), changed
SUGGESTIONS = WILDCARDS + sorted(set(queries.values()))


def doc_choices(text, gold):
    """Papers in the top 10 of the first dense model (or BM25), ★ first, for the human-vs-LLM tab."""
    lbl = list(retrievers)[1] if len(retrievers) > 1 else "BM25"
    order = np.argsort(-np.asarray(retrievers[lbl][1](text)))
    seen, out = set(), []
    for g in sorted(gold):
        seen.add(g); out.append(f"{g} ★ {title_of(docs['h_' + g], 60)}")
    for j in order[:20]:
        d = ids[j][2:]
        if d not in seen:
            seen.add(d); out.append(f"{d} · {title_of(docs['h_' + d], 60)}")
    return out[:10]


def run_query(text, gold, header):
    import gradio as gr
    ch = doc_choices(text, gold)
    return search(text, gold, header), gr.update(choices=ch, value=ch[0] if ch else None), compare(ch[0] if ch else "")


def run_preset(kind):
    q = dict(PRESETS)[kind]
    return run_query(queries[q] if q in queries else all_q[q], set(qrels.get(q, {})), f"{kind} · SciFact claim {q}")


def run_free(text, example):
    if text and text.strip():
        t = text.strip()
        if t in CLAIM_BY_TEXT:
            q = CLAIM_BY_TEXT[t]
            return run_query(t, set(qrels[q]), f"SciFact claim {q}")
        fixed, changed = correct(t)
        head = f"Wildcard · showing results for “{fixed}” (you typed “{t}”)" if changed else "Wildcard · free query (no labels, so no ★)"
        return run_query(fixed, set(), head)
    if example:
        q = EXAMPLES[example]
        return run_query(queries[q], set(qrels[q]), f"SciFact claim {q}")
    return "<p>Type a query or pick a SciFact claim.</p>", None, ""


def compare(choice):
    if not choice:
        return ""
    d = choice.split(" ")[0]
    if "h_" + d not in docs:
        return "Unknown document."
    h, l = docs["h_" + d], docs["l_" + d]
    def box(t, is_h):
        return (f"<div style='flex:1;min-width:300px;background:{HUMAN_BG if is_h else LLM_BG};border-left:5px solid {HUMAN if is_h else LLM};"
                f"border-radius:10px;padding:12px'><div style='margin-bottom:6px'>{pill(is_h)} "
                f"<span style='color:{MUTED};font-size:12px'>{len(t.split())} words</span></div>"
                f"<div style='color:{INK};font-size:13.5px;line-height:1.45'>{html.escape(t)}</div></div>")
    return (f"<div style='{FONT}'><div style='font-size:13px;color:{MUTED};margin-bottom:6px'>Paper {d}: same content, two authors</div>"
            f"<div style='display:flex;gap:12px;flex-wrap:wrap'>{box(h, True)}{box(l, False)}</div></div>")


# ---------- René's spiral of silence, replayed with his saved passages
here = Path(__file__).resolve().parent
SPIRAL = next((p for p in [here.parent / "rene" / "data" / "spiral", here / "rene" / "data" / "spiral", Path("rene/data/spiral")]
               if (p / "round1.jsonl").exists()), None)
spiral_index, SPIRAL_EX = [], {}
if SPIRAL:
    human_only = load_corpus(a.data / "corpus-human.jsonl")
    rounds = [dict(human_only)]
    cur, qset = dict(human_only), []
    for r in (1, 2, 3):
        for d in map(json.loads, open(SPIRAL / f"round{r}.jsonl")):
            cur[d["_id"]] = d["text"]
            q = d["_id"].split("_")[-1]
            if q not in qset:
                qset.append(q)
        rounds.append(dict(cur))
    for c in rounds:
        cid = list(c)
        spiral_index.append((c, cid, BM25Okapi([tok(c[i]) for i in cid], k1=1.2, b=0.75)))
    SPIRAL_EX = {f"{q}: {all_q[q]}": q for q in qset if q in all_q}


def spiral(example, k=10):
    if not example:
        return ""
    text = all_q[SPIRAL_EX[example]]
    cols = []
    for r, (c, cid, idx) in enumerate(spiral_index):
        order = np.argsort(-idx.get_scores(tok(text)))[:k]
        top = [cid[j] for j in order]
        n_h = sum(not d.startswith("spiral_") for d in top)
        rows = "".join(
            f"<div style='background:{LLM_BG if d.startswith('spiral_') else HUMAN_BG};border-left:4px solid {LLM if d.startswith('spiral_') else HUMAN};"
            f"padding:4px 6px;margin:3px 0;border-radius:6px;font-size:11.5px;color:{INK}'>"
            f"{pill(not d.startswith('spiral_'), ' r' + d.split('_')[1][1] if d.startswith('spiral_') else '')} {title_of(c[d], 55)}</div>"
            for d in top)
        cols.append(f"<div style='flex:1;min-width:210px;background:white;border:1px solid #EADDE4;border-radius:12px;padding:10px'>"
                    f"<div style='font-size:16px;font-weight:700;color:{BRAND}'>Round {r}</div>"
                    f"<div style='font-size:13px;color:{INK};margin:2px 0 6px'>human in top {k}: <b style='font-size:20px;color:{HUMAN}'>{n_h}</b>/{k}</div>{rows}</div>")
    return (f"<div style='{FONT}'><div style='background:#F6F0F3;border-radius:10px;padding:10px 14px;margin-bottom:10px'>"
            f"<div style='font-size:12px;color:{MUTED};text-transform:uppercase;letter-spacing:1px'>Spiral of silence · BM25 top {k} after each round</div>"
            f"<div style='font-size:16px;color:{INK};font-weight:600'>{html.escape(text)}</div></div>"
            f"<div style='display:flex;gap:10px;flex-wrap:wrap'>{''.join(cols)}</div></div>")


# ---------- app
import gradio as gr
HEADER = (f"<div style='{FONT};background:white;border:1px solid #EADDE4;border-left:8px solid {BRAND};border-radius:12px;padding:14px 20px'>"
          f"<div style='font-size:24px;font-weight:700;color:{BRAND}'>Do search engines prefer text written by AI?</div>"
          f"<div style='font-size:14px;color:#6E6168'>SciFact: every abstract twice, the human original and its Llama-2 rewrite with the same meaning · IR 2, paper #27</div></div>")
FORCE_LIGHT = """() => { const u = new URL(window.location.href);
  if (u.searchParams.get('__theme') !== 'light') { u.searchParams.set('__theme', 'light'); window.location.replace(u.href); return; }
  document.addEventListener('click', (e) => {
    const row = e.target.closest('[data-paper]');
    if (!row) return;
    const ta = document.querySelector('#picked textarea, #picked input');
    if (!ta) return;
    ta.value = row.getAttribute('data-paper') + ' @' + Date.now();
    ta.dispatchEvent(new Event('input', { bubbles: true }));
    ta.dispatchEvent(new Event('change', { bubbles: true }));
  });
}"""
CSS = """
.gradio-container {background: white !important; color: #2A1F25 !important}
#picked {position: absolute !important; left: -9999px !important; height: 1px !important; overflow: hidden !important}
[data-paper]:hover {outline: 2px solid #63003C; outline-offset: -1px}
.gradio-container .prose, .gradio-container .prose p, .gradio-container label span {color: #2A1F25 !important}
.gradio-container button[role=tab] {color: #6E6168 !important; font-weight: 600}
.gradio-container button[role=tab][aria-selected=true] {color: #63003C !important; border-bottom: 3px solid #63003C !important}
.preset button, button.preset {border-radius: 999px !important}
.preset-on, .preset-on button {background: #F7D6E6 !important; border: 2px solid #63003C !important; color: #63003C !important}
"""
try:
    theme = gr.themes.Default(primary_hue="rose", neutral_hue="gray").set(
        body_background_fill="white", block_background_fill="white",
        button_primary_background_fill=BRAND, button_primary_background_fill_hover="#7A1A52", button_primary_text_color="white")
except Exception:
    theme = None

PRESET_TEXT = {k: (queries[q] if q in queries else all_q[q]) for k, q in PRESETS}


def choose(kind):
    on, off = ["preset", "preset-on"], ["preset"]
    return (gr.update(value=PRESET_TEXT[kind]), gr.update(elem_classes=on if kind == "Hero" else off),
            gr.update(elem_classes=on if kind == "Failure" else off))


def do_search(text):
    t = (text or "").strip()
    for kind, q in PRESETS:
        if t == PRESET_TEXT[kind]:
            return run_preset(kind)
    return run_free(t, None)


with gr.Blocks(title="Source bias demo") as app:
    gr.HTML(HEADER)
    picked = gr.Textbox(elem_id="picked", show_label=False, container=False)
    with gr.Tabs() as tabs:
        with gr.Tab("1 · Search", id="search"):
            with gr.Row():
                b_hero = gr.Button("★ Hero · claim 982", elem_classes=["preset"], size="sm")
                b_fail = gr.Button("✗ Failure · claim 48", elem_classes=["preset"], size="sm")
            with gr.Row(equal_height=True):
                free = gr.Dropdown(SUGGESTIONS, value=None, label="Search: type any query (suggestions appear as you type, spelling is corrected)",
                                   allow_custom_value=True, filterable=True, scale=5)
                b_search = gr.Button("🔍 Search", variant="primary", scale=1)
            ex = gr.Dropdown(list(EXAMPLES), label="…or any SciFact claim")
            gr.Markdown("Click any result to compare its human and LLM versions.")
            out = gr.HTML()
        with gr.Tab("2 · Human vs LLM text", id="compare"):
            gr.Markdown("A paper from the last search (★ = the labelled one). Both versions say the same thing.")
            pick = gr.Dropdown([], label="Paper", allow_custom_value=True)
            cmp_out = gr.HTML()
        with gr.Tab("3 · Spiral of silence", id="spiral"):
            if SPIRAL_EX:
                gr.Markdown("SciFact human corpus. Each round Qwen2.5-7B writes one passage per claim (round 1 zero-shot, rounds 2–3 with the BM25 top 5 as context); "
                            "the passages stay in the corpus. Over 50 claims the human share of the top 10 falls 1.00 → 0.89 → 0.78 → 0.68.")
                sq = gr.Dropdown(list(SPIRAL_EX), value=list(SPIRAL_EX)[0], label="One of the 50 claims")
                b_sp = gr.Button("Show the 4 rounds", variant="primary")
                sp_out = gr.HTML()
                b_sp.click(spiral, sq, sp_out)
            else:
                gr.Markdown("Spiral passages not found: expected `rene/data/spiral/round1.jsonl` next to `reproduction/`.")

    outs = [out, pick, cmp_out]
    b_hero.click(lambda: choose("Hero"), None, [free, b_hero, b_fail])
    b_fail.click(lambda: choose("Failure"), None, [free, b_hero, b_fail])
    b_search.click(do_search, free, outs)
    ex.change(lambda e: gr.update(value=queries[EXAMPLES[e]]) if e else gr.update(), ex, free)
    pick.change(compare, pick, cmp_out)

    def on_key(kd: gr.KeyUpData):
        return gr.update(choices=suggest(kd.input_value))
    free.key_up(on_key, None, free, queue=False, show_progress="hidden")

    def open_paper(v):
        d = (v or "").split(" @")[0].strip()
        if "h_" + d not in docs:
            return gr.update(), gr.update(), gr.update()
        label = f"{d} · {title_of(docs['h_' + d], 60)}"
        return gr.Tabs(selected="compare"), gr.update(value=label), compare(label)
    picked.change(open_paper, picked, [tabs, pick, cmp_out])

try:
    app.launch(share=not a.no_share, theme=theme, css=CSS, js=FORCE_LIGHT)
except TypeError:
    app.launch(share=not a.no_share)
