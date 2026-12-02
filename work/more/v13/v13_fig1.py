"""(2026-11-25) Version 13, intervals for Figure 1 (b) and (c), CPU only, from the stored swap students.
(b) the student of the judge most like each judge (the learnable control of v11_dig.py): mean error correlation with the judge, and the own
    student's, with test pairs resampled (as v11_dig.py; seed 20261127).
(c) rank correlation of the groups' order with the human vote's order (as v12_recuse.py): one judge (mean over judges), the best single
    judge (max over judges, chosen with the human labels), all judges averaged, judges recused by group; test pairs resampled (seed
    20261127); also the share of resamples in which recusal beats the best single judge, and the per-base differences.
usage: python3 -I v13_fig1.py [NB]   (writes v13/v13_fig1.json)"""
import os as _os
_R = _os.path.dirname(_os.path.abspath(__file__))
while not _os.path.exists(_os.path.join(_R, ".repo_root")) and _os.path.dirname(_R) != _R: _R = _os.path.dirname(_R)
import sys, json, numpy as np
NB = int(sys.argv[1]) if len(sys.argv) > 1 else 1000
g1 = {}; src = open((_R + "/work/more/an/v11_dig.py")).read(); sys.argv = [sys.argv[0], "1"]
g1.setdefault("_R", _R); exec(src[src.index("import sys, json, itertools"):src.index("full = np.arange(len(cols))")], g1)
g2 = {}; src2 = open((_R + "/work/more/v12/v12_recuse.py")).read()
g2.setdefault("_R", _R); exec(src2[src2.index("import json, glob, os"):src2.index("rng = np.random.default_rng(20261125)")], g2)
BS = ("T", "O", "L8"); OUT = {"NB": NB}
# (b)
full = np.arange(len(g1["cols"])); pt = {b: g1["summ"](g1["matched"](b, full)) for b in BS}
rng = np.random.default_rng(20261127); bb = {b: {"own": [], "matched": []} for b in BS}
for _ in range(NB):
    ix = rng.integers(0, len(g1["cols"]), len(g1["cols"]))
    for b in BS:
        s = g1["summ"](g1["matched"](b, ix)); bb[b]["own"].append(s["own"]); bb[b]["matched"].append(s["matched"])
q = lambda v: [float(np.quantile(v, 0.025)), float(np.quantile(v, 0.975))]
OUT["b"] = {b: dict(own=pt[b]["own"], matched=pt[b]["matched"], own_ci=q(bb[b]["own"]), matched_ci=q(bb[b]["matched"])) for b in BS}
# (c)
N = g2["N"]; pc = {b: g2["run"](b, np.arange(N)) for b in BS}
rng = np.random.default_rng(20261127); bc = {b: {k: [] for k in ("one", "best", "all", "rec", "rec_minus_best")} for b in BS}; pooled = []
for _ in range(NB):
    ix = rng.integers(0, N, N); d = []
    for b in BS:
        r = g2["run"](b, ix)
        v = dict(one=r["M0_mean"]["rho_all"], best=r["M0_max"]["rho_all"], all=r["M1"]["rho_all"], rec=r["M2"]["rho_all"])
        v["rec_minus_best"] = v["rec"] - v["best"]
        for k in v: bc[b][k].append(v[k])
        d.append(v["rec_minus_best"])
    pooled.append(float(np.mean(d)))
OUT["c"] = {}
for b in BS:
    r = pc[b]; p = dict(one=r["M0_mean"]["rho_all"], best=r["M0_max"]["rho_all"], all=r["M1"]["rho_all"], rec=r["M2"]["rho_all"])
    p["rec_minus_best"] = p["rec"] - p["best"]
    OUT["c"][b] = dict(point=p, ci={k: q(v) for k, v in bc[b].items()}, share_rec_above_best=float(np.mean(np.array(bc[b]["rec_minus_best"]) > 0)))
pp = float(np.mean([OUT["c"][b]["point"]["rec_minus_best"] for b in BS]))
OUT["c"]["pooled_rec_minus_best"] = dict(point=pp, ci=q(pooled), share_above=float(np.mean(np.array(pooled) > 0)))
json.dump(OUT, open((_R + "/work/more/v13/v13_fig1.json"), "w"), indent=1)
for b in BS: print(b, "b:", {k: (round(v, 3) if isinstance(v, float) else [round(x, 3) for x in v]) for k, v in OUT["b"][b].items()})
for b in BS: print(b, "c:", {k: round(v, 3) for k, v in OUT["c"][b]["point"].items()}, {k: [round(x, 3) for x in v] for k, v in OUT["c"][b]["ci"].items()}, "P(rec>best)", OUT["c"][b]["share_rec_above_best"])
print("pooled rec-best", OUT["c"]["pooled_rec_minus_best"])
