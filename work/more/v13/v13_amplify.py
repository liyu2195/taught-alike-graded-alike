"""(2026-11-25) Do students agree more than their teachers only because they share a base? For each pair of judges, the share of test
pairs on which the two judges prefer the same response, against the same share for their students on one base (SmolLM2-1.7B, OLMo-2-1B)
and for students on different bases (one judge's student on SmolLM2-1.7B with the other's on OLMo-2-1B, both ways), and on SmolLM2-1.7B
with Llama-3.1-8B for the six judges with 8B students. Intervals: test pairs resampled (1,000; seed 47).
usage: python3 -I v13_amplify.py   (writes v13/v13_amplify.json)"""
import os as _os
_R = _os.path.dirname(_os.path.abspath(__file__))
while not _os.path.exists(_os.path.join(_R, ".repo_root")) and _os.path.dirname(_R) != _R: _R = _os.path.dirname(_R)
import json, sys, itertools, numpy as np
sys.argv = ["x"]; src = open((_R + "/work/more/v12/v12_recuse.py")).read(); g = {}
g.setdefault("_R", _R); exec(src[src.index('import json, glob'):src.index('rng = np.random.default_rng(20261125)')], g)
J, ST, LAB, N = g["J"], g["ST"], g["LAB"], g["N"]
def pred(b, j): return np.mean(ST[b][j], 0) if len(ST[b][j]) > 1 else ST[b][j][0].astype(float)   # seed-averaged vote (ties count half)
def agree(x, y, w): return float(np.sum(w * (1 - np.abs(x.astype(float) - y.astype(float)))) / w.sum())
def stats(w, pairs, b1, b2):
    jd, ss, cr = [], [], []
    for a, c in pairs:
        jd.append(agree(LAB[a], LAB[c], w))
        ss.append(np.mean([agree(pred(b1, a), pred(b1, c), w)] + ([agree(pred(b2, a), pred(b2, c), w)] if b2 else [])))
        cr.append(np.mean([agree(pred(b1, a), pred(b2, c), w), agree(pred(b2, a), pred(b1, c), w)]) if b2 else np.nan)
    jd, ss, cr = map(np.array, (jd, ss, cr))
    return dict(judges=100 * jd.mean(), same_base=100 * ss.mean(), cross_base=100 * np.nanmean(cr), gain_same=100 * (ss - jd).mean(),
                gain_cross=100 * np.nanmean(cr - jd), n_cross_above=int(np.nansum(cr > jd)), n=len(pairs))
OUT = {}
for nm, b1, b2 in (("T_O", "T", "O"), ("T_L8", "T", "L8")):
    js = [j for j in J if j in ST[b1] and j in ST[b2]]; pairs = list(itertools.combinations(js, 2))
    pt = stats(np.ones(N), pairs, b1, b2); rng = np.random.default_rng(47); bs = [stats(np.bincount(rng.integers(0, N, N), minlength=N).astype(float), pairs, b1, b2) for _ in range(1000)]
    pt["ci"] = {k: [float(np.quantile([x[k] for x in bs], 0.025)), float(np.quantile([x[k] for x in bs], 0.975))] for k in ("gain_same", "gain_cross")}
    OUT[nm] = pt; print(nm, {k: (round(v, 2) if isinstance(v, float) else v) for k, v in pt.items()})
json.dump(OUT, open((_R + "/work/more/v13/v13_amplify.json"), "w"), indent=1, default=float)
