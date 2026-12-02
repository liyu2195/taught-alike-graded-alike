"""(2026-11-25) The rank flip for v13.2's Section 5: how each grader ranks the thirteen groups of swap students, against the mean of all
judges and the blind procedure (steps 1-3: recusal found from agreement; steps 1-4: mixed with the mean by w = (1 - rho)/2).
Same data and grades as v13_adaptive.py (a group's grade by a grader = mean over its students' seeds of the share of test pairs on which the
student prefers the grader's response). The procedure is re-implemented here to return the grades; its rank correlations are asserted equal to
v13_adaptive.methods(). Writes v13/v13_flip.json and the table body tab_flip132.tex (SmolLM2-1.7B).
usage: python3 -I v13_flip.py"""
import os as _os
_R = _os.path.dirname(_os.path.abspath(__file__))
while not _os.path.exists(_os.path.join(_R, ".repo_root")) and _os.path.dirname(_R) != _R: _R = _os.path.dirname(_R)
import json, sys, numpy as np
from scipy.stats import spearmanr, rankdata
from scipy.cluster.hierarchy import linkage, fcluster
V = (_R + "/work/more/v13")
sys.argv = ["x"]; src = open((_R + "/work/more/v12/v12_recuse.py")).read(); g = {}
g.setdefault("_R", _R); exec(src[src.index('import json, glob'):src.index('rng = np.random.default_rng(20261125)')], g)
src2 = open(f"{V}/v13_adaptive.py").read(); h = {}
h.setdefault("_R", _R); exec(src2[src2.index("import json, sys, glob, os, collections"):src2.index("KEYS = (")], h)
J, ST, LAB = g["J"], g["ST"], g["LAB"]
NAME = {"C": "Claude Haiku 5.5", "CS": "Claude Sonnet 5.5", "MF": "Gemini 3.6 Flash", "ML": "Gemini 3.5 Flash-Lite", "OM": "GPT-5.4 mini",
        "ON": "GPT-5.4 nano", "Q7": "Qwen2.5-7B", "Q3": "Qwen2.5-3B", "P5": "Phi-3.5-mini", "P3": "Phi-3-mini", "G8": "Granite-3.1-8B",
        "G2": "Granite-3.1-2B", "H": "people"}
def blind(G, agr):
    G = np.asarray(G, float); n, K = G.shape
    cl = fcluster(linkage((1 - np.asarray(agr))[np.triu_indices(n, 1)], "average"), 2, "maxclust")
    allg = G.mean(0)
    cred = np.array([[G[a, k] - np.mean(np.delete(G[:, k], a)) for k in range(K)] for a in range(n)])
    fav = cred - cred.mean(1, keepdims=True)
    kin = np.array([1 if fav[cl == 1, k].mean() >= fav[cl == 2, k].mean() else 2 for k in range(K)])
    rec = np.array([G[cl != kin[k], k].mean() for k in range(K)])
    pol = float(spearmanr(G[cl == 1].mean(0), G[cl == 2].mean(0))[0]); w = (1 - pol) / 2
    return dict(all=allg, recuse=rec, adaptive=w * rec + (1 - w) * allg, w=w, polar=pol, clusters=cl.tolist(), kin=kin.tolist())
def rank(v): return rankdata(-np.asarray(v), method="min").astype(int)  # 1 = highest grade
OUT = {}
for b in ("T", "O", "L8"):
    gr = [x for x in J if x in ST[b]]; groups = gr + ["H"]
    G = [[np.mean([np.mean(p == LAB[x]) for p in ST[b][s]]) for s in groups] for x in gr]
    hv = np.array([np.mean([np.mean(p == LAB["H"]) for p in ST[b][s]]) for s in groups])
    agr = [[np.mean(LAB[x] == LAB[y]) for y in gr] for x in gr]
    bl = blind(G, agr); ref = h["methods"](G, hv, agr)
    for k in ("all", "recuse", "adaptive"):
        assert abs(spearmanr(bl[k], hv)[0] - ref[k]) < 1e-12, (b, k)
    rows = {x: np.asarray(G[i]) for i, x in enumerate(gr)}; rows.update({"people": hv, "all": bl["all"], "recuse": bl["recuse"], "adaptive": bl["adaptive"]})
    o = {}
    for nm, v in rows.items():
        r = rank(v); champ = groups[int(np.argmax(v))]
        o[nm] = dict(rank={s: int(r[i]) for i, s in enumerate(groups)}, champion=champ, rho=float(spearmanr(v, hv)[0]))
    last = groups[int(np.argmin(hv))]
    OUT[b] = dict(groups=groups, graders=o, w=bl["w"], polar=bl["polar"], humans_last=last,
                  H_rank_judges=[o[x]["rank"]["H"] for x in gr], own_first=sum(o[x]["champion"] == x for x in gr), n_judges=len(gr))
    print(b, "humans' last:", last, "| H rank by judges", OUT[b]["H_rank_judges"], "| all-mean: H", o["all"]["rank"]["H"], "champ", o["all"]["champion"],
          "rho %.2f" % o["all"]["rho"], "| recuse: H", o["recuse"]["rank"]["H"], "champ", o["recuse"]["champion"], "rho %.2f" % o["recuse"]["rho"],
          "| adaptive: H", o["adaptive"]["rank"]["H"], "champ", o["adaptive"]["champion"], "rho %.2f w %.2f" % (o["adaptive"]["rho"], bl["w"]),
          "| last's rank: all", o["all"]["rank"][last], "adaptive", o["adaptive"]["rank"][last])
json.dump(OUT, open(f"{V}/v13_flip.json", "w"), indent=1)
