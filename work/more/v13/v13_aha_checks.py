"""(2026-11-25) Two candidate 'aha' results checked on the stored swap data (CPU only), after Liang asked whether the paper lacks an aha.
(a) Do students agree more than their teachers because each keeps its teacher's tilt and drops its noise (Lemma 2), or because they share a base?
    For every pair of judges: the judges' agreement, their students' agreement on one base (SmolLM2-1.7B, seed by seed, as in the paper),
    and across bases (the SmolLM2 student of one judge against the OLMo-2-1B / Llama-3.1-8B student of the other, both ways). Also the slope
    and r of students' agreement on judges' agreement, and the agreement of two students of the same judge on different bases.
    Intervals: v13_amplify.py (1,000 pair resamples, seed 47).
(b) Do more accurate judges pass on more of their errors? Per judge: accuracy against the human vote, and the margin of its own student over the
    student of human votes in error correlation with the judge (phi / phi_max) and in the share of the student's errors the judge also makes.
    Spearman across judges, per base.
usage: python3 -I v13_aha_checks.py   (writes v13/v13_aha_checks.json)"""
import os as _os
_R = _os.path.dirname(_os.path.abspath(__file__))
while not _os.path.exists(_os.path.join(_R, ".repo_root")) and _os.path.dirname(_R) != _R: _R = _os.path.dirname(_R)
import json, sys, itertools, numpy as np
from scipy.stats import spearmanr
sys.argv = ["x"]; src = open((_R + "/work/more/v12/v12_recuse.py")).read(); g = {}
g.setdefault("_R", _R); exec(src[src.index('import json, glob'):src.index('rng = np.random.default_rng(20261125)')], g)
J, ST, LAB = g["J"], g["ST"], g["LAB"]; H = LAB["H"]
def agree(A, B):  # expected agreement over the students' seeds; A, B lists of 0/1 arrays
    return float(np.mean([np.mean(a == b) for a in A for b in B]))
OUT = {"a": {}, "b": {}}
for b2 in ("O", "L8"):
    js = [j for j in J if j in ST["T"] and j in ST[b2]]; P = list(itertools.combinations(js, 2))
    jd = np.array([np.mean(LAB[a] == LAB[c]) for a, c in P])
    same = np.array([agree(ST["T"][a], ST["T"][c]) for a, c in P])
    cross = np.array([(agree(ST["T"][a], ST[b2][c]) + agree(ST[b2][a], ST["T"][c])) / 2 for a, c in P])
    o = dict(pairs=len(P), judges=100 * jd.mean(), same_base=100 * same.mean(), cross_base=100 * cross.mean(),
             gain_same=100 * (same - jd).mean(), gain_cross=100 * (cross - jd).mean(), n_cross_above=int(np.sum(cross > jd)),
             same_teacher_cross_base=100 * np.mean([agree(ST["T"][j], ST[b2][j]) for j in js]))
    for nm, y in (("same", same), ("cross", cross)):
        s, i = np.polyfit(jd, y, 1); o[f"slope_{nm}"] = float(s); o[f"r_{nm}"] = float(np.corrcoef(jd, y)[0, 1])
    OUT["a"][f"T_{b2}"] = o
def phi(a, b): return float(np.corrcoef(a.astype(float), b.astype(float))[0, 1])
def phimax(a, b):
    p, q = a.mean(), b.mean(); lo, hi = min(p, q), max(p, q); return float(np.sqrt(lo * (1 - hi) / (hi * (1 - lo))))
for b in ("T", "O", "L8"):
    js = [j for j in J if j in ST[b]]; hs = [s != H for s in ST[b]["H"]]; rows = {}
    for j in js:
        e = LAB[j] != H; ss = [s != H for s in ST[b][j]]
        m1 = np.mean([phi(e, s) / phimax(e, s) for s in ss]) - np.mean([phi(e, s) / phimax(e, s) for s in hs])
        m2 = np.mean([np.mean(e[s]) for s in ss]) - np.mean([np.mean(e[s]) for s in hs])
        rows[j] = dict(acc=float(100 * (1 - e.mean())), margin_phi_norm=float(m1), margin_shared=float(100 * m2))
    acc = [rows[j]["acc"] for j in js]
    OUT["b"][b] = dict(judges=rows, rho_acc_margin_phi_norm=float(spearmanr(acc, [rows[j]["margin_phi_norm"] for j in js])[0]),
                       rho_acc_margin_shared=float(spearmanr(acc, [rows[j]["margin_shared"] for j in js])[0]))
json.dump(OUT, open((_R + "/work/more/v13/v13_aha_checks.json"), "w"), indent=1)
for k, o in OUT["a"].items(): print(k, {a: (round(v, 2) if isinstance(v, float) else v) for a, v in o.items()})
for b, o in OUT["b"].items(): print(b, "rho(acc, margin phi/phimax) %.2f, rho(acc, margin shared) %.2f" % (o["rho_acc_margin_phi_norm"], o["rho_acc_margin_shared"]))
