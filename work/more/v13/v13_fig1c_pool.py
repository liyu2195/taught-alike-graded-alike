"""(2026-11-25) Version 13, Figure 1(c): the rank correlation with the human vote's order, mean over the three bases with human-vote students,
for one judge (mean over judges), all judges averaged, the best single judge (chosen with the human labels) and judges recused by group, with
95% intervals from the same 1,000 shared pair resamples as v12_recuse_pool.py (seed 7), so that the gain matches its interval.
usage: python3 -I v13_fig1c_pool.py   (writes v13/v13_fig1c_pool.json)"""
import os as _os
_R = _os.path.dirname(_os.path.abspath(__file__))
while not _os.path.exists(_os.path.join(_R, ".repo_root")) and _os.path.dirname(_R) != _R: _R = _os.path.dirname(_R)
import json, numpy as np, sys
sys.argv = ["x"]; src = open((_R + "/work/more/v12/v12_recuse.py")).read()
exec(src[src.index('import json, glob'):src.index('rng = np.random.default_rng(20261125)')])
BS = ("T", "O", "L8"); M = {"one": ("M0_mean",), "all": ("M1",), "rec": ("M2",), "best": ("M0_max",)}
def vals(r): return {k: float(np.mean([r[b][M[k][0]]["rho_all"] for b in BS])) for k in M}
rng = np.random.default_rng(7); full = np.arange(N)
pt = {b: run(b, full) for b in BS}; P = vals(pt); P["gain"] = P["rec"] - P["one"]; P["rec_minus_best"] = P["rec"] - P["best"]
draws = {k: [] for k in list(M) + ["gain", "rec_minus_best"]}
for _ in range(1000):
    ix = rng.integers(0, N, N); r = {b: run(b, ix) for b in BS}; v = vals(r)
    for k in M: draws[k].append(v[k])
    draws["gain"].append(float(np.mean([r[b]["M2"]["rho_all"] - r[b]["M0_mean"]["rho_all"] for b in BS]))); draws["rec_minus_best"].append(v["rec"] - v["best"])
q = lambda x: [float(np.quantile(x, 0.025)), float(np.quantile(x, 0.975))]
OUT = dict(point=P, ci={k: q(v) for k, v in draws.items()}, share_rec_above_best=float(np.mean(np.array(draws["rec_minus_best"]) > 0)),
           per_base={b: {k: pt[b][M[k][0]]["rho_all"] for k in M} for b in BS})
ref = json.load(open((_R + "/work/more/v12/v12_recuse_pool.json")))["pooled_gain"]
OUT["check_gain_vs_v12"] = dict(v12=ref[1:], v13=OUT["ci"]["gain"]); assert max(abs(a - b) for a, b in zip(ref[1:], OUT["ci"]["gain"])) < 1e-9, OUT["check_gain_vs_v12"]
json.dump(OUT, open((_R + "/work/more/v13/v13_fig1c_pool.json"), "w"), indent=1)
print(json.dumps(OUT, indent=1))
