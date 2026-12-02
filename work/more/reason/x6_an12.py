"""(2026-11-24) X6: are the frontier's joint misses more often the key's fault when the models reason?
Low = the lowest reasoning setting (story/frontier/*.jsonl); high = reasoning on (more/reason/<name>.jsonl, on the 1,629 questions of qset.json;
elsewhere the low answer, which is right by the original key). Models: the eleven with complete reasoning-on answers (Gemini 4 Carbon left out:
a fifth of its answers ran out of the 6,000-token room and re-asking them was not affordable). For each pair of models, the questions both miss by
the original key; the share of those whose key MMLU-Redux corrected ('key wrong, Redux'), and with the keys overturned by sources (S1, 29).
Intervals: 1,000 resamples of questions. usage: python3 -I x6_an.py"""
import os as _os
_R = _os.path.dirname(_os.path.abspath(__file__))
while not _os.path.exists(_os.path.join(_R, ".repo_root")) and _os.path.dirname(_R) != _R: _R = _os.path.dirname(_R)
import json, re, numpy as np
S = (_R + "/work/story"); R = (_R + "/work/more/reason")
ROWS = [json.loads(l) for l in open(f"{S}/mmlu_items_S.jsonl")]; pos = {f"m{r['n']}": k for k, r in enumerate(ROWS)}; N = len(ROWS)
key = np.array([r["key"] for r in ROWS]); cor = np.array([r["corrected"] for r in ROWS]); rekeyed = key != cor
def letter(t):
    t = (t or "").strip()
    if len(t) == 1 and t in "ABCD": return t
    m = re.findall(r"\b([ABCD])\b", t); return m[-1] if m else None
def read(files):
    c = np.full(N, -1); seen = {}
    for f in files:
        try:
            for o in map(json.loads, open(f)):
                L = letter(o.get("text")); cid = o["custom_id"]
                if L is not None or cid not in seen: seen[cid] = L
        except FileNotFoundError: pass
    for cid, L in seen.items(): c[pos[cid]] = -1 if L is None else "ABCD".index(L)
    return c, set(seen)
MOD = ["haiku", "sonnet", "opus", "fable", "g_carbon", "g_argon", "g_hydrogen", "g_flash38", "o_astra", "o_sol", "o_terra", "o_luna"]
q = json.load(open(f"{R}/qset.json")); inq = np.zeros(N, bool)
for n in q["missed"] + q["sample"]: inq[[k for k, r in enumerate(ROWS) if r["n"] == n][0]] = True
LO, HI = [], []
for m in MOD:
    lo, _ = read([f"{S}/frontier/{m}.jsonl", f"{S}/frontier/{m}_r.jsonl"]); hi, got = read([f"{R}/{m}.jsonl"])
    h = lo.copy(); h[inq] = hi[inq]; LO.append(lo); HI.append(h)
LO, HI = np.array(LO), np.array(HI)
s1 = json.load(open((_R + "/work/more/s1/s1_verdicts.json"))); byn = {r["n"]: k for k, r in enumerate(ROWS)}
srcwrong = np.zeros(N, bool)
for r in s1["rows"]:
    if r["verdict"] in ("models", "flawed"): srcwrong[byn[r["n"]]] = True
ia, ib = np.triu_indices(len(MOD), 1)
def stat(CH, w):
    o = {}; wf = w.astype(float); Mo = ((CH != key[None]) & (CH >= -1)).astype(float)       # unparsed answers (-1) count as misses, as in the low-reasoning analysis
    both = Mo[ia] * Mo[ib]; nb = both @ wf
    o["acc"] = float(((1 - Mo) * wf).sum(1).mean() / wf.sum()); o["joint"] = float(nb.mean() * N / wf.sum())
    o["keywrong_redux"] = float(((both * rekeyed) @ wf / nb).mean()); o["keywrong_sources"] = float(((both * (rekeyed | srcwrong)) @ wf / nb).mean())
    cons = np.array([np.bincount(CH[:, i][CH[:, i] >= 0], minlength=4).argmax() if (CH[:, i] >= 0).any() else -1 for i in range(N)])
    unan = np.array([(CH[:, i] == cons[i]).all() and cons[i] != key[i] for i in range(N)]); o["unanimous"] = float((unan * wf).sum() * N / wf.sum())
    o["unanimous_keywrong"] = float(((unan & (rekeyed | srcwrong)) * wf).sum() / max((unan * wf).sum(), 1e-9))
    return o
rng = np.random.default_rng(20261124); one = np.ones(N, int); out = {}
for nm, CH in (("low", LO), ("high", HI)):
    est = stat(CH, one); bs = [stat(CH, np.bincount(rng.integers(0, N, N), minlength=N)) for _ in range(1000)]
    out[nm] = {k: [est[k], float(np.quantile([b[k] for b in bs], 0.025)), float(np.quantile([b[k] for b in bs], 0.975))] for k in est}
d = []
rng = np.random.default_rng(7)
for _ in range(1000):
    w = np.bincount(rng.integers(0, N, N), minlength=N); d.append(stat(HI, w)["keywrong_redux"] - stat(LO, w)["keywrong_redux"])
out["diff_keywrong_redux"] = [out["high"]["keywrong_redux"][0] - out["low"]["keywrong_redux"][0], float(np.quantile(d, 0.025)), float(np.quantile(d, 0.975))]
out["per_model_acc"] = {m: [float((LO[k] == key).mean()), float((HI[k] == key).mean())] for k, m in enumerate(MOD)}
out["sample_new_errors"] = {m: int(((HI[k] != key) & (LO[k] == key) & inq).sum()) for k, m in enumerate(MOD)}
json.dump(out, open(f"{R}/x6_an12_low.json", "w"), indent=1)
for nm in ("low", "high"): print(nm, {k: [round(x, 3) for x in v] for k, v in out[nm].items()})
print("difference in key-wrong share (Redux):", [round(x, 3) for x in out["diff_keywrong_redux"]]); print("accuracy low -> high:", {m: [round(a, 3), round(b, 3)] for m, (a, b) in out["per_model_acc"].items()})
