"""(2026-11-24) Version 10 candidates. (1) Kim et al.'s measure of correlated errors: among the questions two models both miss, the share on which
they give the same wrong answer, by the original key, by MMLU-Redux's key and by the fully corrected key (MMLU-Redux and the source verdicts; the
question with no right option is left out under the corrected key). (2) The share of a group's error covariance (original key) that disappears
when the experts' 85 keys are corrected: 1 - sum over pairs of the covariance under the corrected key / the same under the original key.
Groups as in v8_modelboot.py. Intervals: models and questions resampled together (NB draws).   usage: python3 -I v10_kim_removal.py [NB] [seed]   (writes an/v10_kim_removal_draws_<seed>.json; v10_merge.py merges the draws)"""
import os as _os
_R = _os.path.dirname(_os.path.abspath(__file__))
while not _os.path.exists(_os.path.join(_R, ".repo_root")) and _os.path.dirname(_R) != _R: _R = _os.path.dirname(_R)
import json, re, sys, numpy as np
NBX = int(sys.argv[1]) if len(sys.argv) > 1 else 500; SEED = int(sys.argv[2]) if len(sys.argv) > 2 else 20261201
src = open((_R + "/work/more/an/v6_mmlu.py")).read(); pre = src[src.index("NB = int("):src.index("def covm(")]
sys.argv = [sys.argv[0]]; exec(pre, globals())
sets = {"frontier": isF, "helm80": (~isF) & (acc0 >= .8), "helm7080": (~isF) & (acc0 >= .7) & (acc0 < .8), "helm70": (~isF) & (acc0 < .7)}
KEYS = {"orig": key, "redux": cor, "full": cor3}
live = {"orig": np.ones(N, bool), "redux": np.ones(N, bool), "full": live3}
def stats(wq, wm):
    o = {}
    for g, msk in sets.items():
        idx = np.flatnonzero(msk); A_ = ALL[idx]; w = wm[idx]; WW = np.outer(w, w); np.fill_diagonal(WW, 0)
        for kn, kk in KEYS.items():
            lv = live[kn].astype(float) * wq; wrong = (A_ != kk[None]).astype(float)
            both = (wrong * lv) @ wrong.T                                   # joint misses (weighted)
            same = np.zeros_like(both)
            for opt in range(-1, 4):
                s_ = ((A_ == opt) & (A_ != kk[None])).astype(float); same += (s_ * lv) @ s_.T   # both miss with the same answer (unparsed counts as one answer)
            o[f"same|{kn}|{g}"] = float((WW * same).sum() / max((WW * both).sum(), 1e-9))
        # covariance removed by correcting the experts' keys
        Wq = wq.sum(); Eo = (A_ != key[None]).astype(float); Er = (A_ != cor[None]).astype(float)
        def C(E):
            mu = (E * wq).sum(1) / Wq; X = E - mu[:, None]; return (X * wq) @ X.T
        o[f"removed|{g}"] = float(1 - (WW * C(Er)).sum() / (WW * C(Eo)).sum())
    o["removed|F-H80"] = o["removed|frontier"] - o["removed|helm80"]
    for kn in KEYS: o[f"same|{kn}|F-H80"] = o[f"same|{kn}|frontier"] - o[f"same|{kn}|helm80"]
    o["same|drop|frontier"] = o["same|orig|frontier"] - o["same|full|frontier"]
    return o
E0 = stats(np.ones(N), np.ones(M)); rng = np.random.default_rng(SEED)
def mw():
    w = np.zeros(M)
    for g, msk in sets.items():
        idx = np.flatnonzero(msk); w[idx] = np.bincount(rng.integers(0, len(idx), len(idx)), minlength=len(idx))
    return w
R = [stats(np.bincount(rng.integers(0, N, N), minlength=N).astype(float), mw()) for _ in range(NBX)]
json.dump(dict(est=E0, draws=R, NB=NBX, seed=SEED), open((_R + f"/work/more/an/v10_kim_removal_draws_{SEED}.json"), "w"))
CI = {k: [float(np.quantile([r[k] for r in R], 0.025)), float(np.quantile([r[k] for r in R], 0.975))] for k in E0}
for k in E0: print(k, round(100 * E0[k], 1), [round(100 * x, 1) for x in CI[k]])
