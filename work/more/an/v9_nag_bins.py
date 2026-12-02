"""(2026-11-24) Version 9, Figure 1a: the frontier models' MMLU error covariance (original key) by the number k of the twelve frontier models
that give one and the same answer other than the key (k = 0 when none misses; questions whose misses spread over several options count by
their largest group), split by what is known of the key: corrected by MMLU-Redux's experts; shown wrong by a published source (checked only
for the 35 questions with k = 12 that the experts left unchanged); other. Share = sum over the 66 frontier pairs of the centred cross-products
on those questions, over the total. Intervals for the cumulative shares: 1,000 resamples of the questions.
usage: python3 -I v9_nag_bins.py   (writes an/v9_nag_bins.json)"""
import os as _os
_R = _os.path.dirname(_os.path.abspath(__file__))
while not _os.path.exists(_os.path.join(_R, ".repo_root")) and _os.path.dirname(_R) != _R: _R = _os.path.dirname(_R)
import json, re, sys, numpy as np
src = open((_R + "/work/more/an/v6_mmlu.py")).read(); pre = src[src.index("NB = int("):src.index("def covm(")]
sys.argv = [sys.argv[0]]; exec(pre, globals())
EF = Mo[isF]; i2, j2 = np.triu_indices(EF.shape[0], 1); cls = np.where(rekeyed, 0, np.where(srcwrong, 1, 2)); k_ = np.asarray(nag).astype(int)
assert ((k_ == 12) == u12).all()
def stats(w):
    W = w.sum(); mu = (EF * w).sum(1) / W; Z = EF - mu[:, None]; tot = ((Z * w) @ Z.T)[i2, j2].sum(); o = {}
    for k in range(13):
        for c in range(3):
            sel = ((k_ == k) & (cls == c)).astype(float); o[f"n|{k}|{c}"] = float((sel * w).sum() * N / W); o[f"s|{k}|{c}"] = float(((Z * (w * sel)) @ Z.T)[i2, j2].sum() / tot)
    return o
E = stats(np.ones(N))
json.dump(dict(est=E, N=int(N)), open((_R + "/work/more/an/v9_nag_bins.json"), "w"), indent=1)
for k in range(13): print(k, [round(E[f"n|{k}|{c}"]) for c in range(3)], [round(100 * E[f"s|{k}|{c}"], 1) for c in range(3)], round(100 * sum(E[f"s|{k}|{c}"] for c in range(3)), 1))
