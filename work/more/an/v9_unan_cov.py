"""(2026-11-24) Version 9: the questions on which at least k of the twelve frontier models give one answer that is not the key (k = 2..12):
how many, their share of the frontier pairs' error covariance (original key; sum over the 66 pairs of the centred cross-products on those
questions, over the total), the share whose key MMLU-Redux corrected, and for k = 12 the share wrong by MMLU-Redux or a published source.
Also the 69 unanimous questions split by what is known of the key. Intervals: 1,000 resamples of the questions.
usage: python3 -I v9_unan_cov.py   (writes an/v9_unan_cov.json)"""
import os as _os
_R = _os.path.dirname(_os.path.abspath(__file__))
while not _os.path.exists(_os.path.join(_R, ".repo_root")) and _os.path.dirname(_R) != _R: _R = _os.path.dirname(_R)
import json, re, sys, numpy as np
src = open((_R + "/work/more/an/v6_mmlu.py")).read(); pre = src[src.index("NB = int("):src.index("def covm(")]
sys.argv = [sys.argv[0]]; exec(pre, globals())
EF = Mo[isF]; i2, j2 = np.triu_indices(EF.shape[0], 1); assert EF.shape[0] == 12 and len(nag) == N
wrongK = rekeyed | srcwrong
def stats(w):
    W = w.sum(); mu = (EF * w).sum(1) / W; Z = EF - mu[:, None]; tot = ((Z * w) @ Z.T)[i2, j2].sum(); o = {}
    def part(sel): return float(((Z * (w * sel)) @ Z.T)[i2, j2].sum() / tot)
    for k in range(2, 13):
        sel = (nag >= k).astype(float); o[f"n{k}"] = float((sel * w).sum() * N / W); o[f"cov{k}"] = part(sel)
        o[f"redux{k}"] = float((sel * w * rekeyed).sum() / max((sel * w).sum(), 1e-9)); o[f"nredux{k}"] = float((sel * w * rekeyed).sum() * N / W)
    u = u12.astype(float); o["cov_u12"] = part(u); o["cov_u12_wrong"] = part(u * wrongK); o["cov_u12_redux"] = part(u * rekeyed); o["cov_u12_src"] = part(u * (srcwrong & ~rekeyed)); o["cov_u12_open"] = part(u * ~wrongK)
    o["cov_wrong_all"] = part(wrongK.astype(float)); o["cov_redux_all"] = part(rekeyed.astype(float))
    return o
E = stats(np.ones(N)); rng2 = np.random.default_rng(20261130); BS = [stats(np.bincount(rng2.integers(0, N, N), minlength=N).astype(float)) for _ in range(1000)]
CI = {k: [float(np.quantile([b[k] for b in BS], 0.025)), float(np.quantile([b[k] for b in BS], 0.975))] for k in E}
json.dump(dict(est=E, ci=CI, N=int(N), n_u12=int(u12.sum()), n_u12_wrong=int((u12 & wrongK).sum()), n_redux=int(rekeyed.sum()), n_wrong=int(wrongK.sum())), open((_R + "/work/more/an/v9_unan_cov.json"), "w"), indent=1)
for k in range(2, 13): print(k, round(E[f"n{k}"]), "cov", round(100 * E[f"cov{k}"], 1), [round(100 * x, 1) for x in CI[f"cov{k}"]], "redux", round(100 * E[f"redux{k}"], 1), "n redux", round(E[f"nredux{k}"]))
for k in ("cov_u12", "cov_u12_wrong", "cov_u12_redux", "cov_u12_src", "cov_u12_open", "cov_wrong_all", "cov_redux_all"): print(k, round(100 * E[k], 1), [round(100 * x, 1) for x in CI[k]])
print("u12", int(u12.sum()), "wrong", int((u12 & wrongK).sum()), "all wrong keys", int(wrongK.sum()))
