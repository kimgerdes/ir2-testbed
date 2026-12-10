"""95% bootstrap confidence intervals and paired tests from the saved per-question results, as testbed.compare
(10,000 resamples of the questions, paired t-test). CPU, a few seconds: python pairs/19-self-rag/ci.py"""
import json, re, string
from pathlib import Path
import numpy as np
from scipy import stats

HERE = Path(__file__).parent


def ci(x):
    return np.percentile(np.random.default_rng(0).choice(x, size=(10000, len(x))).mean(axis=1), [2.5, 97.5])


def show(label, x, f=".3f"):
    lo, hi = ci(x)
    print(f"  {label:24} {x.mean():{f}}  [{lo:{f}}, {hi:{f}}]")


def diff(label, a, b, f=".3f"):
    lo, hi = ci(a - b)
    print(f"  {label:24} {(a - b).mean():+{f}}  [{lo:+{f}}, {hi:+{f}}]  p = {stats.ttest_rel(a, b).pvalue:.2g}")


def load(name):
    path = HERE / "outputs" / name
    return [json.loads(line) for line in open(path, encoding="utf-8")] if path.exists() else []


rows = load("popqa_results.jsonl")
if rows:
    ok = {k: np.array([r[k + "_ok"] for r in rows], float) for k in ("off", "top1", "on")}
    ok["adaptive"] = np.array([r["on_ok"] if r["p_ret"] > 0.2 else r["off_ok"] for r in rows], float)
    print(f"PopQA, {len(rows)} questions: accuracy [95% CI]")
    for k, x in ok.items():
        show(k, x)
    diff("on - off", ok["on"], ok["off"])
    diff("on - top1 (the critique)", ok["on"], ok["top1"])


def norm(s):
    s = "".join(ch for ch in s.lower() if ch not in string.punctuation)
    return " ".join(re.sub(r"\b(a|an|the)\b", " ", s).split())


def str_em(r):
    out = r["output"].strip().split("\n")[0]
    out = norm(re.sub(r"\[\d+", "", re.sub(r" \[\d+", "", out)).replace(" |", "").replace("]", ""))
    return 100 * np.mean([any(norm(a) in out for a in qa["short_answers"]) for qa in r["qa_pairs"]])


off, on = load("asqa_off.jsonl"), load("asqa_on.jsonl")
n = min(len(off), len(on))
if n:
    em = {mode: np.array([str_em(r) for r in rows[:n]]) for mode, rows in (("off", off), ("on", on))}
    print(f"ASQA, {n} questions: str-em [95% CI]")
    for k, x in em.items():
        show(k, x, ".1f")
    diff("on - off", em["on"], em["off"], ".1f")

cit = HERE / "outputs" / "asqa_citations.json"
if cit.exists():
    c = json.loads(cit.read_text())
    if "rec" in c:
        print(f"ASQA, {len(c['rec'])} answers with retrieval: citations [95% CI]")
        show("precision", np.array(c["prec"]), ".1f")
        show("recall", np.array(c["rec"]), ".1f")
