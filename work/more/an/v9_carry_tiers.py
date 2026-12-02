"""(2026-11-24) Version 9: share of the error covariance (original key) of pairs of models carried by the 85 questions whose key MMLU-Redux's
experts corrected, by group of models (as in v8_modelboot.py), with intervals that resample models and questions together.
Share = sum over the group's pairs of the centred cross-products on those questions, over the same sum on all questions.
usage: python3 -I v9_carry_tiers.py [NB]   (writes an/v9_carry_tiers.json)"""
import os as _os
_R = _os.path.dirname(_os.path.abspath(__file__))
while not _os.path.exists(_os.path.join(_R, ".repo_root")) and _os.path.dirname(_R) != _R: _R = _os.path.dirname(_R)
import json, re, sys, numpy as np
NBX = int(sys.argv[1]) if len(sys.argv) > 1 else 1000
src = open((_R + "/work/more/an/v6_mmlu.py")).read(); pre = src[src.index("NB = int("):src.index("def covm(")]
sys.argv = [sys.argv[0]]; exec(pre, globals())
Mo32 = Mo.astype(np.float64); rk = rekeyed.astype(np.float64)
sets = {"frontier": isF, "helm80": (~isF) & (acc0 >= .8), "helm7080": (~isF) & (acc0 >= .7) & (acc0 < .8), "helm70": (~isF) & (acc0 < .7)}
def share(wq, wm):
    o = {}
    for g, msk in sets.items():
        idx = np.flatnonzero(msk); E = Mo32[idx]; W = wq.sum(); mu = (E * wq).sum(1) / W; X = E - mu[:, None]
        C = (X * wq) @ X.T; CS = (X * (wq * rk)) @ X.T; w = wm[idx]; WW = np.outer(w, w); np.fill_diagonal(WW, 0)
        o[f"carryR|{g}"] = float((WW * CS).sum() / (WW * C).sum())
    o["carryR|F-H80"] = o["carryR|frontier"] - o["carryR|helm80"]
    return o
E0 = share(np.ones(N), np.ones(M)); print({k: round(v, 4) for k, v in E0.items()})
rng = np.random.default_rng(20261131)
def mw():
    w = np.zeros(M)
    for g, msk in sets.items():
        idx = np.flatnonzero(msk); w[idx] = np.bincount(rng.integers(0, len(idx), len(idx)), minlength=len(idx))
    return w
R = []
for b in range(NBX):
    wq = np.bincount(rng.integers(0, N, N), minlength=N).astype(np.float64); R.append(share(wq, mw()))
CI = {k: [float(np.quantile([r[k] for r in R], 0.025)), float(np.quantile([r[k] for r in R], 0.975))] for k in E0}
json.dump(dict(est=E0, ci=CI, NB=NBX, models={g: int(m.sum()) for g, m in sets.items()}), open((_R + "/work/more/an/v9_carry_tiers.json"), "w"), indent=1)
for k in E0: print(k, round(100 * E0[k], 1), [round(100 * x, 1) for x in CI[k]])
