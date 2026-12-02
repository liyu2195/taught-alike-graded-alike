"""(2026-11-23) Platinum benchmarks (Vendrow et al., 2025): per-model, per-item correctness against the ORIGINAL
targets and against the cleaned (PLATINUM) targets, for the 15 benchmarks and every model in the public response cache.
Cache pickles are read with a restricted unpickler (plat_safe.py). Parsing follows the benchmark's stated strategies: the text after
the last "Answer:"; numbers compared as numbers (math), letters as letters (multiple choice), text after SQuAD-style normalization.
Check: on 'consensus' items (the benchmark kept them because every model agreed with the label) error should be near zero.
Writes plat_matrix.json. usage: python3 -I plat_build.py"""
import os as _os
_R = _os.path.dirname(_os.path.abspath(__file__))
while not _os.path.exists(_os.path.join(_R, ".repo_root")) and _os.path.dirname(_R) != _R: _R = _os.path.dirname(_R)
import sys, re, json, string, collections, numpy as np, pandas as pd
sys.path.insert(0, (_R + "/work/fix")); import plat_safe
from huggingface_hub import hf_hub_download
B = ["singleop", "singleq", "multiarith", "svamp", "gsm8k", "mmlu_math", "bbh_logical_deduction_three_objects", "bbh_object_counting", "bbh_navigate", "tab_fact", "hotpotqa", "squad", "drop", "winograd_wsc", "vqa"]
def last_answer(t):
    t = t or ""; i = t.rfind("Answer:")
    s = t[i + 7:] if i >= 0 else t.strip().splitlines()[-1] if t.strip() else ""
    return s.strip().splitlines()[0].strip() if s.strip() else ""
def num(s):
    s = s.replace(",", "").replace("$", "").replace("%", "").strip().rstrip(".")
    m = re.findall(r"-?\d+(?:\.\d+)?(?:/\d+)?", s)
    if not m: return None
    x = m[0]
    try: return float(x.split("/")[0]) / float(x.split("/")[1]) if "/" in x else float(x)
    except Exception: return None
def norm(s):
    s = str(s).lower(); s = "".join(ch for ch in s if ch not in set(string.punctuation)); s = re.sub(r"\b(a|an|the)\b", " ", s); return " ".join(s.split())
def letter(s):
    m = re.search(r"\(?\b([A-Ha-h])\b\)?", s.strip().replace("*", "")); return m.group(1).upper() if m else None
YN = {"yes", "no", "true", "false"}
def correct(resp, targets, strat):
    a = last_answer(resp); ts = [str(t) for t in targets]
    if strat == "math":
        x = num(a); return x is not None and any((y := num(t)) is not None and abs(x - y) < 1e-6 for t in ts)
    if strat in ("multiple_choice", "bbh_multiple_choice"):
        x = letter(a); return x is not None and any(letter(t) == x for t in ts)
    na = norm(a); nt = [norm(t) for t in ts]
    if nt and all(t in YN for t in nt): return bool(na.split()) and na.split()[0] in nt
    if nt and all(num(t) is not None and re.fullmatch(r"[-\d.,/ ]+", t.strip()) for t in ts): x = num(a); return x is not None and any(abs(x - num(t)) < 1e-6 for t in ts)
    return na in nt
OUT = {}
for b in B:
    T = pd.read_parquet(hf_hub_download("madrylab/platinum-bench", f"{b}/test-00000-of-00001.parquet", repo_type="dataset", local_dir=(_R + "/work/fix/plat")))
    sc = "platinum_parsing_stratagy" if "platinum_parsing_stratagy" in T else "platinum_parsing_strategy"
    try: C = plat_safe.load(hf_hub_download("madrylab/platinum-bench-paper-cache", f"reliability_benchmark_cache_{b}.pkl", repo_type="dataset", local_dir=(_R + "/work/fix/plat_dl")))
    except Exception as e: print(b, "cache not readable:", type(e).__name__, str(e)[:80]); continue
    by = collections.defaultdict(dict)
    for k, v in C.items():
        if isinstance(k, tuple) and len(k) == 4 and isinstance(v, str): by[k[3]].setdefault(k[0], v)
    prompts = list(T.platinum_prompt); models = sorted(m for m, d in by.items() if sum(p in d for p in prompts) >= 0.98 * len(prompts))
    st = list(T.cleaning_status); res = {}
    for m in models:
        co, cp = [], []
        for r in T.itertuples():
            resp = by[m].get(r.platinum_prompt); strat = getattr(r, sc)
            ot = list(r.original_target) if r.original_target is not None else []; pt = list(r.platinum_target) if r.platinum_target is not None else []
            co.append(None if resp is None else bool(correct(resp, ot, strat))); cp.append(None if resp is None or r.cleaning_status == "rejected" else bool(correct(resp, pt, strat)))
        res[m] = dict(orig=co, plat=cp)
    OUT[b] = dict(status=st, models=res)
    cons = [i for i, s in enumerate(st) if s == "consensus"]; errc = np.mean([[res[m]["plat"][i] is False for i in cons] for m in models]) if models and cons else float("nan")
    acc_o = {m: np.mean([x is True for x in res[m]["orig"]]) for m in models}
    print(f"{b:36s} items {len(st):4d} models {len(models):2d} | error on consensus items {errc:.4f} | accuracy vs original labels: best {max(acc_o.values()) if models else 0:.3f}, median {np.median(list(acc_o.values())) if models else 0:.3f}", flush=True)
json.dump(OUT, open((_R + "/work/fix/plat_matrix.json"), "w"))
ms = collections.Counter(m for b in OUT for m in OUT[b]["models"]); print(len(ms), "models:", sorted(ms.items(), key=lambda x: -x[1]))
