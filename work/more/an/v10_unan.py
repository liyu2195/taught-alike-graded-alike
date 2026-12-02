"""(2026-11-24) Version 10: the table of agreement against the key, in the convention of the main text's figure 2a.
For k = 2, 4, ..., 12: among the MMLU questions on which at least k of the twelve frontier models give one answer that is not the key
(all of them, the six open questions included), the share whose key MMLU-Redux corrected (an audit of every question, not selected by how
models answer) and the share whose key is known wrong (corrected by the experts or shown wrong by a source; open questions count as not known wrong).
Also: of the experts' 85 corrections, how many unanimity of the twelve flags. Data loading as in v6_mmlu.py.
Intervals: 1,000 resamples of the questions (seed of v8_unan.py).   usage: python3 -I v10_unan.py   (writes an/v10_unan.json)"""
import os as _os
_R = _os.path.dirname(_os.path.abspath(__file__))
while not _os.path.exists(_os.path.join(_R, ".repo_root")) and _os.path.dirname(_R) != _R: _R = _os.path.dirname(_R)
import json, re, sys, numpy as np
src = open((_R + "/work/more/an/v6_mmlu.py")).read(); pre = src[src.index("NB = int("):src.index("def covm(")]
sys.argv = [sys.argv[0]]; exec(pre, globals())
assert len(nag) == N and int(srcopen.sum()) == 6 and int(rekeyed.sum()) == 85 and int(wrongS.sum()) == 114
def shares(w):
    o = {}
    for k in (2, 4, 6, 8, 10, 12):
        mk = (nag >= k) * w; s = max(mk.sum(), 1e-9); o[f"n{k}"] = float(mk.sum())
        o[f"redux{k}"] = float((rekeyed * mk).sum() / s); o[f"known{k}"] = float((wrongS * mk).sum() / s)
    return o
E = shares(np.ones(N)); rng2 = np.random.default_rng(20261125); BS = [shares(np.bincount(rng2.integers(0, N, N), minlength=N).astype(float)) for _ in range(1000)]
CI = {k: [float(np.quantile([b[k] for b in BS], 0.025)), float(np.quantile([b[k] for b in BS], 0.975))] for k in E}
old = json.load(open((_R + "/work/more/an/v8_unan.json")))["est"]
for k in (2, 4, 6, 8, 10, 12): assert abs(old[f"redux{k}"] - E[f"redux{k}"]) < 1e-12 and old[f"n{k}"] == E[f"n{k}"]
C = dict(unanimous=int(u12.sum()), unanimous_open=int((u12 & srcopen).sum()), redux=int(rekeyed.sum()), redux_flagged_by_unanimity=int((u12 & rekeyed).sum()),
         known_wrong=int(wrongS.sum()), unanimous_known_wrong=int((u12 & wrongS).sum()), open_all_unanimous=bool((srcopen <= u12).all()))
json.dump(dict(est=E, ci=CI, counts=C), open((_R + "/work/more/an/v10_unan.json"), "w"), indent=1)
print(C)
for k in (2, 4, 6, 8, 10, 12): print(k, int(E[f"n{k}"]), round(100 * E[f"redux{k}"], 1), [round(100 * c, 1) for c in CI[f"redux{k}"]], round(100 * E[f"known{k}"], 1), [round(100 * c, 1) for c in CI[f"known{k}"]])
