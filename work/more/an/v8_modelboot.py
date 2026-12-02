"""(2026-11-24) Version 8.1: MMLU tier comparisons with intervals that resample models as well as questions.
Groups as in v6_mmlu.py (pairs of HELM models both below 70%, both 70-80%, both above 80% accuracy by MMLU-Redux's key; pairs of frontier models).
Per group: mean over pairs of the share of jointly missed questions whose key MMLU-Redux corrected (keyR), corrected-key joint misses per pair
(countR) and other joint misses per pair (countO), error correlation by the original key (phiO) and by MMLU-Redux's key (phiR); differences
frontier minus HELM above 80%. Three resampling schemes, NB resamples each: questions only; models only (multinomial weights within each group's
model set, a pair weighted by the product of its two models' weights); models and questions together.
usage: python3 -I v8_modelboot.py [NB]   (writes an/v8_modelboot.json)"""
import os as _os
_R = _os.path.dirname(_os.path.abspath(__file__))
while not _os.path.exists(_os.path.join(_R, ".repo_root")) and _os.path.dirname(_R) != _R: _R = _os.path.dirname(_R)
import json, re, sys, numpy as np
NBX = int(sys.argv[1]) if len(sys.argv) > 1 else 500
src = open((_R + "/work/more/an/v6_mmlu.py")).read(); pre = src[src.index("NB = int("):src.index("def covm(")]
sys.argv = [sys.argv[0]]; exec(pre, globals())
Mo32 = Mo.astype(np.float32); Ec32 = Ec.astype(np.float32); rk = rekeyed.astype(np.float32)
sets = {"frontier": isF, "helm80": (~isF) & (acc0 >= .8), "helm7080": (~isF) & (acc0 >= .7) & (acc0 < .8), "helm70": (~isF) & (acc0 < .7)}
def pairstats(wq):
    W = wq.sum(); out = {}
    def cor(E):
        mu = (E * wq).sum(1) / W; X = E - mu[:, None]; C = (X * wq) @ X.T / W; s = np.sqrt(np.clip(np.diag(C), 1e-12, None)); return C / np.outer(s, s)
    out["phiO"] = cor(Mo32); out["phiR"] = cor(Ec32)
    both = (Mo32 * wq) @ Mo32.T; bothR = (Mo32 * (wq * rk)) @ Mo32.T
    out["keyR"] = bothR / np.clip(both, 1e-9, None); out["countR"] = bothR * N / W; out["countO"] = (both - bothR) * N / W
    return out
def groupmeans(P, wm):
    o = {}
    for g, msk in sets.items():
        idx = np.flatnonzero(msk); w = wm[idx]; WW = np.outer(w, w); np.fill_diagonal(WW, 0); tot = WW.sum() / 2
        for k in ("phiO", "phiR", "keyR", "countR", "countO"):
            V = P[k][np.ix_(idx, idx)]; o[f"{k}|{g}"] = float((V * WW).sum() / 2 / tot)
    for k in ("phiO", "phiR", "keyR"): o[f"{k}|F-H80"] = o[f"{k}|frontier"] - o[f"{k}|helm80"]
    o["countR|F-H70"] = o["countR|frontier"] - o["countR|helm70"]
    return o
ones_q = np.ones(N, np.float32); ones_m = np.ones(M); P0 = pairstats(ones_q); E0 = groupmeans(P0, ones_m)
for k in ("phiO|frontier", "phiR|frontier", "phiO|helm80", "phiR|helm80", "keyR|frontier", "keyR|helm70"): print(k, round(E0[k], 4))
rng = np.random.default_rng(20261126)
def mw():
    w = np.zeros(M)
    for g, msk in sets.items():
        idx = np.flatnonzero(msk); w[idx] = np.bincount(rng.integers(0, len(idx), len(idx)), minlength=len(idx))
    return w
res = {"questions": [], "models": [], "both": []}
for b in range(NBX):
    wq = np.bincount(rng.integers(0, N, N), minlength=N).astype(np.float32); Pq = pairstats(wq)
    res["questions"].append(groupmeans(Pq, ones_m)); res["models"].append(groupmeans(P0, mw())); res["both"].append(groupmeans(Pq, mw()))
CI = {s: {k: [float(np.quantile([r[k] for r in res[s]], 0.025)), float(np.quantile([r[k] for r in res[s]], 0.975))] for k in E0} for s in res}
json.dump(dict(est=E0, ci=CI, NB=NBX, models={g: int(m.sum()) for g, m in sets.items()}), open((_R + "/work/more/an/v8_modelboot.json"), "w"), indent=1)
for k in ("phiR|F-H80", "phiO|F-H80", "keyR|frontier", "keyR|helm70", "countR|frontier", "countR|helm70", "countR|F-H70"):
    print(k, round(E0[k], 4), {s: [round(x, 4) for x in CI[s][k]] for s in CI})
