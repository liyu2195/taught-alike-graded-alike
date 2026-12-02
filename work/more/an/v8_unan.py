"""(2026-11-24) Version 8: the more frontier models agree against the key, the likelier experts corrected it.
For k = 2, 4, ..., 12: among the MMLU questions on which at least k of the twelve frontier models give one answer that is not the key,
the share whose key MMLU-Redux corrected (an audit of every question, not selected by how models answer). Data loading as in v6_mmlu.py.
Intervals: 1,000 resamples of the questions.   usage: python3 -I v8_unan.py   (writes an/v8_unan.json)"""
import os as _os
_R = _os.path.dirname(_os.path.abspath(__file__))
while not _os.path.exists(_os.path.join(_R, ".repo_root")) and _os.path.dirname(_R) != _R: _R = _os.path.dirname(_R)
import json, re, sys, numpy as np
src = open((_R + "/work/more/an/v6_mmlu.py")).read(); pre = src[src.index("NB = int("):src.index("def covm(")]
sys.argv = [sys.argv[0]]; exec(pre, globals())
assert len(nag) == N
def shares(w):
    o = {}
    for k in (2, 4, 6, 8, 10, 12):
        mk = (nag >= k) * w; o[f"n{k}"] = float(mk.sum()); o[f"redux{k}"] = float((rekeyed * mk).sum() / max(mk.sum(), 1e-9))
    return o
E = shares(np.ones(N)); rng2 = np.random.default_rng(20261125); BS = [shares(np.bincount(rng2.integers(0, N, N), minlength=N).astype(float)) for _ in range(1000)]
CI = {k: [float(np.quantile([b[k] for b in BS], 0.025)), float(np.quantile([b[k] for b in BS], 0.975))] for k in E}
json.dump(dict(est=E, ci=CI), open((_R + "/work/more/an/v8_unan.json"), "w"), indent=1)
for k in (2, 4, 6, 8, 10, 12): print(k, int(E[f"n{k}"]), round(100 * E[f"redux{k}"], 1), [round(100 * c, 1) for c in CI[f"redux{k}"]])
