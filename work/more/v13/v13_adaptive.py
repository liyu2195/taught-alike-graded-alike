"""(2026-11-25) Adaptive recusal, label-free and provenance-free, in three settings, with intervals that redo every step.
Procedure: (1) two clusters of judges by their own agreement (average linkage); (2) a model's kin cluster is the one whose judges favour it
most (a judge's grade minus the other judges' mean for the model, less that judge's mean of this difference); (3) r = mean grade from the
judges outside the kin cluster, a = mean grade from all judges; (4) w = (1 - rho)/2, rho the Spearman correlation of the two clusters' mean
grades over the models (the share of the judges' variation on which the clusters disagree); grade = w r + (1 - w) a.
Scored by Spearman with the human order, next to one judge (mean over judges), the best judge, all judges and plain recusal.
Settings and resampling:
  swap    the swap students on SmolLM2-1.7B, OLMo-2-1B and Llama-3.1-8B (13 groups each); test pairs resampled, shared by the bases
          (1,000; seed 7, as v12_recuse_pool.py)
  wild    47 Chatbot Arena chatbots (>= 200 battles) graded by our twelve judges, human win rates; battles resampled (1,000; seed 29)
  ah      Arena-Hard-Auto v0.1 public verdicts, core (4 judges, 19 models) and full (5 judges, 21 models), human Bradley-Terry strengths
          from the public Arena battles (v13_ah.json); the 500 prompts resampled (1,000; seed 31)
usage: python3 -I v13_adaptive.py [NB]   (writes v13/v13_adaptive.json)"""
import os as _os
_R = _os.path.dirname(_os.path.abspath(__file__))
while not _os.path.exists(_os.path.join(_R, ".repo_root")) and _os.path.dirname(_R) != _R: _R = _os.path.dirname(_R)
import json, sys, glob, os, collections, numpy as np
from scipy.stats import spearmanr
from scipy.cluster.hierarchy import linkage, fcluster
NB = int(sys.argv[1]) if len(sys.argv) > 1 else 1000
def methods(G, hv, agr):
    G = np.asarray(G, float); n, K = G.shape; has = ~np.isnan(G)
    iu = np.triu_indices(n, 1); cl = fcluster(linkage((1 - np.asarray(agr))[iu], "average"), 2, "maxclust")
    allg = np.nanmean(G, 0)
    cred = np.full(G.shape, np.nan)
    for a in range(n):
        oth = np.delete(G, a, 0); cnt = (~np.isnan(oth)).sum(0)
        m_o = np.where(cnt > 0, np.nansum(oth, 0) / np.maximum(cnt, 1), np.nan)
        cred[a] = np.where(has[a] & (cnt > 0), G[a] - m_o, np.nan)
    fav = cred - np.nanmean(cred, 1, keepdims=True)
    rec = np.empty(K)
    for k in range(K):
        f1 = fav[(cl == 1) & has[:, k], k]; f2 = fav[(cl == 2) & has[:, k], k]
        f1 = np.nanmean(f1) if f1.size and not np.all(np.isnan(f1)) else -np.inf; f2 = np.nanmean(f2) if f2.size and not np.all(np.isnan(f2)) else -np.inf
        kc = 1 if f1 >= f2 else 2; out = G[(cl != kc) & has[:, k], k]; rec[k] = out.mean() if out.size else allg[k]
    m1 = np.array([np.nanmean(G[(cl == 1) & has[:, k], k]) if ((cl == 1) & has[:, k]).any() else np.nan for k in range(K)])
    m2 = np.array([np.nanmean(G[(cl == 2) & has[:, k], k]) if ((cl == 2) & has[:, k]).any() else np.nan for k in range(K)])
    ok = ~np.isnan(m1) & ~np.isnan(m2); pol = float(spearmanr(m1[ok], m2[ok])[0]); w = (1 - pol) / 2
    rho = lambda v: float(spearmanr(v, hv, nan_policy="omit")[0])
    one = [rho(G[a]) for a in range(n)]
    return dict(one=float(np.mean(one)), best=float(np.max(one)), all=rho(allg), recuse=rho(rec), adaptive=rho(w * rec + (1 - w) * allg), polar=pol, w=w)
KEYS = ("one", "best", "all", "recuse", "adaptive", "polar", "w")
q = lambda v: [float(np.quantile(v, 0.025)), float(np.quantile(v, 0.975))]
def summarise(pt, draws):
    d = {k: [x[k] for x in draws] for k in KEYS}
    o = dict(point=pt, ci={k: q(v) for k, v in d.items()})
    for a, b in (("adaptive", "one"), ("adaptive", "all"), ("adaptive", "recuse"), ("adaptive", "best"), ("recuse", "all")):
        diff = np.array(d[a]) - np.array(d[b]); o[f"{a}-{b}"] = dict(point=pt[a] - pt[b], ci=q(diff), share_pos=float(np.mean(diff > 0)))
    return o
OUT = {}
# ---------------- swap
sys.argv = ["x"]; src = open((_R + "/work/more/v12/v12_recuse.py")).read(); g = {}
g.setdefault("_R", _R); exec(src[src.index('import json, glob'):src.index('rng = np.random.default_rng(20261125)')], g)
BASES = ("T", "O", "L8")
def swap_one(b, ix):
    gr = [x for x in g["J"] if x in g["ST"][b]]; groups = gr + ["H"]
    G = [[np.mean([np.mean(p[ix] == g["LAB"][x][ix]) for p in g["ST"][b][s]]) for s in groups] for x in gr]
    hv = np.array([np.mean([np.mean(p[ix] == g["LAB"]["H"][ix]) for p in g["ST"][b][s]]) for s in groups])
    agr = [[np.mean(g["LAB"][x][ix] == g["LAB"][y][ix]) for y in gr] for x in gr]
    return methods(G, hv, agr)
def swap_all(ix):
    r = {b: swap_one(b, ix) for b in BASES}; return {k: float(np.mean([r[b][k] for b in BASES])) for k in KEYS}, r
N = g["N"]; pt, per = swap_all(np.arange(N)); rng = np.random.default_rng(7); dr = []
for _ in range(NB): dr.append(swap_all(rng.integers(0, N, N))[0])
OUT["swap"] = summarise(pt, dr); OUT["swap"]["per_base"] = per
print("swap", {k: round(v, 3) for k, v in pt.items()}, {k: [round(x, 3) for x in v] for k, v in OUT["swap"]["ci"].items()}, flush=True)
# ---------------- wild
rows = [json.loads(l) for l in open((_R + "/work/mark/data/pairs.jsonl"))]
JW = ["C", "CS", "MF", "ML", "OM", "ON", "Q7", "Q3", "P5", "P3", "G8", "G2"]; lab = {}
for t in JW:
    lab[t] = {}
    for l in open((_R + f"/work/mark2/labels2/{t}_0of1.jsonl")):
        x = json.loads(l); lab[t][x["id"]] = x["label"]
keep = [r for r in rows if all(lab[t].get(r["id"]) in ("A", "B") for t in JW) and r["human"] in ("A", "B")]
cnt = collections.Counter([r["model_a"] for r in keep] + [r["model_b"] for r in keep]); MODELS = sorted([m for m, c in cnt.items() if c >= 200], key=lambda m: -cnt[m])
mi = {m: i for i, m in enumerate(MODELS)}; ia = np.array([mi.get(r["model_a"], -1) for r in keep]); ib = np.array([mi.get(r["model_b"], -1) for r in keep])
LW = {t: np.array([lab[t][r["id"]] == "A" for r in keep], float) for t in JW}; LW["H"] = np.array([r["human"] == "A" for r in keep], float)
nb = len(keep)
def wild(wts):
    va, vb = ia >= 0, ib >= 0
    tot = np.bincount(ia[va], wts[va], len(MODELS)) + np.bincount(ib[vb], wts[vb], len(MODELS))
    def wr(L): return (np.bincount(ia[va], (wts * L)[va], len(MODELS)) + np.bincount(ib[vb], (wts * (1 - L))[vb], len(MODELS))) / tot
    G = [wr(LW[t]) for t in JW]; hv = wr(LW["H"])
    agr = [[np.sum(wts * (LW[x] == LW[y])) / wts.sum() for y in JW] for x in JW]
    return methods(G, hv, agr)
pt = wild(np.ones(nb)); rng = np.random.default_rng(29); dr = [wild(np.bincount(rng.integers(0, nb, nb), minlength=nb).astype(float)) for _ in range(NB)]
OUT["wild"] = summarise(pt, dr); OUT["wild"]["models"] = len(MODELS); OUT["wild"]["battles"] = nb
print("wild", {k: round(v, 3) for k, v in pt.items()}, {k: [round(x, 3) for x in v] for k, v in OUT["wild"]["ci"].items()}, flush=True)
# ---------------- Arena-Hard
AH = json.load(open((_R + "/work/more/v13/v13_ah.json"))); P = (_R + "/work/more/v13/pub/ah_compact")
SC1 = {"B>>A": 1, "B>A": 1, "A=B": 0.5, "B=A": 0.5, "A>B": 0, "A>>B": 0}; SC2 = {"A>>B": 1, "A>B": 1, "A=B": 0.5, "B=A": 0.5, "B>A": 0, "B>>A": 0}
V = collections.defaultdict(dict)
for f in glob.glob(f"{P}/*.json"):
    j, m = os.path.basename(f)[:-5].split("__"); V[j][m] = {qq: (SC1.get(s1), SC2.get(s2)) for qq, s1, s2 in json.load(open(f)) if qq is not None}
QS = sorted({qq for j in V for m in V[j] for qq in V[j][m]}); qi = {qq: i for i, qq in enumerate(QS)}
for nm, J, M in (("ah_core", AH["core_judges"], AH["core_models"]), ("ah_full", sorted(V), sorted(AH["human"]))):
    S = np.full((len(J), len(M), len(QS), 2), np.nan)
    for a, j in enumerate(J):
        for k, m in enumerate(M):
            for qq, (x, y) in V[j].get(m, {}).items():
                S[a, k, qi[qq], 0] = np.nan if x is None else x; S[a, k, qi[qq], 1] = np.nan if y is None else y
    hv = np.array([AH["human"][m] for m in M]); present = ~np.isnan(S)
    def ah(wq):
        wt = wq[None, None, :, None] * present; G = np.where(wt.sum((2, 3)) > 0, np.nansum(np.nan_to_num(S) * wt, (2, 3)) / np.maximum(wt.sum((2, 3)), 1e-12), np.nan)
        G = np.where((~np.isnan(S)).any((2, 3)), G, np.nan)
        agr = np.ones((len(J), len(J)))
        for a in range(len(J)):
            for b in range(a + 1, len(J)):
                both = present[a] & present[b]; ww = (wq[None, :, None] * both)
                agr[a, b] = agr[b, a] = np.sum(ww * (np.nan_to_num(S[a]) == np.nan_to_num(S[b]))) / ww.sum()
        return methods(G, hv, agr)
    pt = ah(np.ones(len(QS))); rng = np.random.default_rng(31)
    dr = [ah(np.bincount(rng.integers(0, len(QS), len(QS)), minlength=len(QS)).astype(float)) for _ in range(NB)]
    OUT[nm] = summarise(pt, dr); OUT[nm]["judges"] = J; OUT[nm]["models"] = len(M)
    print(nm, {k: round(v, 3) for k, v in pt.items()}, {k: [round(x, 3) for x in v] for k, v in OUT[nm]["ci"].items()}, flush=True)
for s in ("swap", "wild", "ah_core", "ah_full"):
    print(s, {k: (round(OUT[s][k]["point"], 3), [round(x, 3) for x in OUT[s][k]["ci"]], round(OUT[s][k]["share_pos"], 2)) for k in OUT[s] if "-" in k})
json.dump(OUT, open((_R + "/work/more/v13/v13_adaptive.json"), "w"), indent=1)
print("done")
