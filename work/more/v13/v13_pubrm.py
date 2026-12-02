"""(2026-11-25) Recusal on public reward models (forecast: records/2026-11-25/forecast_public_rm.md, filed before the run).
19 public reward models scored both responses of the 3,000 Chatbot Arena test pairs (icml_a3_rm_arA/arB; outputs synced to
v13/pubrm/labels/<model>.arena.jsonl). A model prefers the response with the higher reward. On the 2,993 test pairs that carry all twelve
judges' labels, judge g grades model k by agreement with its labels; the truth is agreement with the human vote.
Methods as v13_adaptive.py (one judge, best judge, all judges, recusal found from agreement, adaptive mix w = (1 - rho)/2), scored by
Spearman with the human order over the models; 1,000 pair resamples (seed 43), every step redone.
Kin (pre-registered): the Qwen judges' favour for the four Qwen3-based models against their favour for the other models (favour = grade
minus the other judges' mean, less the judge's mean of that difference); also reported for Gemini judges and Gemma-based models, and GPT
judges and the two models trained on GPT-4o-judged preferences (Tulu-3, OLMo-2).
usage: python3 -I v13_pubrm.py [NB]   (writes v13/v13_pubrm.json)"""
import os as _os
_R = _os.path.dirname(_os.path.abspath(__file__))
while not _os.path.exists(_os.path.join(_R, ".repo_root")) and _os.path.dirname(_R) != _R: _R = _os.path.dirname(_R)
import json, sys, glob, os, numpy as np
from scipy.stats import spearmanr
NB = int(sys.argv[1]) if len(sys.argv) > 1 else 1000
sys.argv = ["x"]; src = open((_R + "/work/more/v12/v12_recuse.py")).read(); g = {}
g.setdefault("_R", _R); exec(src[src.index('import json, glob'):src.index('rng = np.random.default_rng(20261125)')], g)
J, API, LAB, tid, cols = g["J"], g["API"], g["LAB"], g["tid"], g["cols"]
ids = [t for t, c in zip(tid, cols) if c]; N = len(ids)
V = (_R + "/work/more/v13"); sys.path.insert(0, V)
src2 = open(f"{V}/v13_adaptive.py").read(); h = {}
h.setdefault("_R", _R); exec(src2[src2.index("import json, sys, glob, os, collections"):src2.index("KEYS = (")], h)
methods = h["methods"]
P = {}
for f in sorted(glob.glob(f"{V}/pubrm/labels/*.arena.jsonl")):
    lab = os.path.basename(f).split(".")[0]; r = {}
    for l in open(f):
        x = json.loads(l); r[x["id"]] = x["r"]
    a = np.array([r.get(f"{i}|A", np.nan) for i in ids]); b = np.array([r.get(f"{i}|B", np.nan) for i in ids])
    if np.isnan(a).mean() > 0.01 or np.isnan(b).mean() > 0.01: print("skip (incomplete)", lab, np.isnan(a).mean(), np.isnan(b).mean()); continue
    P[lab] = np.where(np.isnan(a) | np.isnan(b), 0.5, np.where(a > b, 1.0, np.where(a < b, 0.0, 0.5)))
MODELS = sorted(P); K = len(MODELS); print(K, "models:", MODELS)
QWEN = [m for m in MODELS if m.startswith("skyq")]; GEMMA = [m for m in MODELS if m in ("rmg7", "rmg2", "grmg2", "g2base")]; GPT4O = [m for m in MODELS if m in ("tulu8", "olmo7")]
def grades(wt):
    G = np.array([[np.sum(wt * (P[m] == LAB[j])) / wt.sum() for m in MODELS] for j in J])
    hv = np.array([np.sum(wt * (P[m] == LAB["H"])) / wt.sum() for m in MODELS])
    agr = [[np.sum(wt * (LAB[x] == LAB[y])) / wt.sum() for y in J] for x in J]
    return G, hv, agr
def favour(G):
    cred = np.array([[G[a, k] - np.mean(np.delete(G[:, k], a)) for k in range(K)] for a in range(len(J))])
    return cred - cred.mean(1, keepdims=True)
def kin_gap(fav, judges, rel):
    if not rel or len(rel) == K: return np.nan
    a = [J.index(x) for x in judges]; ri = [MODELS.index(m) for m in rel]; oi = [k for k in range(K) if MODELS[k] not in rel]
    return float(100 * (fav[np.ix_(a, ri)].mean() - fav[np.ix_(a, oi)].mean()))
def run(wt):
    G, hv, agr = grades(wt); o = methods(G, hv, agr); fav = favour(G)
    o["kin_qwen"] = kin_gap(fav, ["Q7", "Q3"], QWEN); o["kin_gemini"] = kin_gap(fav, ["MF", "ML"], GEMMA); o["kin_gpt"] = kin_gap(fav, ["OM", "ON"], GPT4O)
    return o, G, hv
pt, G0, hv0 = run(np.ones(N))
rng = np.random.default_rng(43); dr = []
for _ in range(NB): dr.append(run(np.bincount(rng.integers(0, N, N), minlength=N).astype(float))[0])
q = lambda v: [float(np.nanquantile(v, 0.025)), float(np.nanquantile(v, 0.975))]
keys = list(pt)
OUT = dict(models=MODELS, pairs=N, point=pt, ci={k: q([d[k] for d in dr]) for k in keys})
for a_, b_ in (("adaptive", "all"), ("adaptive", "one"), ("recuse", "all"), ("adaptive", "best")):
    d = np.array([x[a_] - x[b_] for x in dr]); OUT[f"{a_}-{b_}"] = dict(point=pt[a_] - pt[b_], ci=q(d), share_pos=float(np.mean(d > 0)))
for k in ("kin_qwen", "kin_gemini", "kin_gpt"): OUT[f"{k}_share_pos"] = float(np.nanmean([d[k] > 0 for d in dr]))
OUT["human_agreement"] = dict(zip(MODELS, hv0.tolist())); OUT["grades"] = {j: dict(zip(MODELS, G0[a].tolist())) for a, j in enumerate(J)}
# which cluster each judge falls in, and each model's kin cluster (full data)
from scipy.cluster.hierarchy import linkage, fcluster
_, _, agr0 = grades(np.ones(N)); cl = fcluster(linkage((1 - np.asarray(agr0))[np.triu_indices(len(J), 1)], "average"), 2, "maxclust")
OUT["clusters"] = dict(zip(J, cl.tolist()))
json.dump(OUT, open(f"{V}/v13_pubrm.json", "w"), indent=1)
print("point", {k: round(v, 3) for k, v in pt.items()})
print("ci", {k: [round(x, 3) for x in v] for k, v in OUT["ci"].items()})
for k in OUT:
    if "-" in k: print(k, {a: (round(b, 3) if isinstance(b, float) else [round(x, 3) for x in b]) for a, b in OUT[k].items()})
print("clusters", OUT["clusters"]); print("kin shares", {k: OUT[f"{k}_share_pos"] for k in ("kin_qwen", "kin_gemini", "kin_gpt")})
print("human agreement", {m: round(v, 3) for m, v in OUT["human_agreement"].items()})
