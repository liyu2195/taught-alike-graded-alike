"""(2026-11-24) Version 10: "Unanimity across labs" (Appendix F) recomputed with the keys now known. Same rule as fix/mmlu_audit.py: a panel of k
of the twelve frontier models flags a question when all k choose one option that differs from the ORIGINAL key. Positives: the 114 known wrong keys
(MMLU-Redux's 85 re-keyed questions and the 29 that published sources show wrong, more/s1/s1_verdicts.json); the 6 questions the sources leave open
are left out of both the flagged and the positive counts. The crowd check is not used (both keys it upheld are wrong by the sources).
With --experts: positives are MMLU-Redux's 85 corrections alone (an audit of every question that did not depend on the models), the experts'
key is the truth for errors and correlations, and no question is left out; this is the comparison of panels (writes an/v10_audit_experts.json).
Intervals: questions resampled.   usage: python3 -I v10_audit.py [resamples] [--experts]   (writes an/v10_audit.json)"""
import os as _os
_R = _os.path.dirname(_os.path.abspath(__file__))
while not _os.path.exists(_os.path.join(_R, ".repo_root")) and _os.path.dirname(_R) != _R: _R = _os.path.dirname(_R)
import json, re, sys, itertools, numpy as np
EXP = "--experts" in sys.argv; sys.argv = [a for a in sys.argv if a != "--experts"]
NB = int(sys.argv[1]) if len(sys.argv) > 1 else 200; F = (_R + "/work/fix")
src = open(f"{F}/mmlu_consensus.py").read(); exec(src[src.index("D = (_R + \"/work/story\")"):src.index("def stats(cols):")])     # ROWS, key, cor, CH, lab, N, nF, rekeyed
cons = np.array([np.bincount(CH[:, i][CH[:, i] >= 0], minlength=4).argmax() for i in range(N)]); ncons = np.array([np.sum(CH[:, i] == cons[i]) for i in range(N)])
disp = (ncons == 12) & (cons != cor) & ~rekeyed; byn = {r["n"]: k for k, r in enumerate(ROWS)}
pos = rekeyed.copy(); truth = cor.copy(); settled = np.ones(N, bool)
s1 = json.load(open((_R + "/work/more/s1/s1_verdicts.json")))
for r in s1["rows"]:
    k = byn[r["n"]]; assert disp[k]
    if r["verdict"] == "models": pos[k] = True; truth[k] = cons[k]
    elif r["verdict"] == "flawed": pos[k] = True; truth[k] = -9          # wrong key, no fully right option
    elif r["verdict"] == "open": settled[k] = False
assert pos.sum() == 114 and (~settled).sum() == 6
if EXP: pos = rekeyed.copy(); truth = cor.copy(); settled = np.ones(N, bool); assert pos.sum() == 85
acc = (CH == truth)[:, settled].mean(1); labs = sorted(set(lab))
def panel_stats(S, cols):
    c = CH[list(S)][:, cols]; same = np.all(c == c[0], 0) & (c[0] >= 0); fl = same & (c[0] != key[cols]) & settled[cols]; p = pos[cols]; nf = fl.sum()
    return nf, (fl & p).sum(), (p & settled[cols]).sum(), (fl & p & (c[0] == truth[cols])).sum()
def table(cols):
    o = {}; rows = []; Em = (CH != truth[None, :])[:, cols][:, settled[cols]].astype(float); PHI = np.corrcoef(Em)
    for S in itertools.combinations(range(nF), 4):
        nl = len({lab[i] for i in S}); nf, tp, npos, hit = panel_stats(S, cols)
        rows.append((nl, nf, tp, npos, hit, acc[list(S)].mean(), np.mean([PHI[a_, b_] for a_ in S for b_ in S if a_ < b_])))
    R = np.array(rows, float); m4 = R[:, 1] > 0
    for nl in (1, 2, 3):
        m = m4 & (R[:, 0] == nl)
        o[f"precision|{nl} labs"] = float(np.mean(R[m, 2] / R[m, 1])); o[f"recall|{nl} labs"] = float(np.mean(R[m, 2] / R[m, 3])); o[f"panels|{nl} labs"] = float(m.sum())
    o["precision 3 labs - 1 lab"] = o["precision|3 labs"] - o["precision|1 labs"]
    X = np.c_[np.ones(m4.sum()), R[m4, 5], R[m4, 6]]; b = np.linalg.lstsq(X, R[m4, 2] / R[m4, 1], rcond=None)[0]; o["coef corr"] = float(b[2])
    o["r precision, corr"] = float(np.corrcoef(R[m4, 6], R[m4, 2] / R[m4, 1])[0, 1])
    for L in labs:
        S = [i for i in range(nF) if lab[i] == L]; nf, tp, npos, hit = panel_stats(S, cols); o[f"lab {L}|precision"] = float(tp / nf) if nf else np.nan
    nf, tp, npos, hit = panel_stats(range(nF), cols); o["all twelve|flagged"] = float(nf); o["all twelve|precision"] = float(tp / nf); o["all twelve|recall"] = float(tp / npos)
    return o
pt = table(np.arange(N)); rng = np.random.default_rng(2026112410); B = [table(rng.choice(N, N)) for _ in range(NB)]
OUT = {"positives": int((pos & settled).sum()), "left_out": int((~settled).sum()), "NB": NB,
       "stats": {k: [float(v), float(np.nanquantile([b[k] for b in B], 0.025)), float(np.nanquantile([b[k] for b in B], 0.975))] for k, v in pt.items()}}
OUT["experts_only"] = EXP; json.dump(OUT, open((_R + "/work/more/an/v10_audit") + ("_experts" if EXP else "") + ".json", "w"), indent=1)
for k, v in OUT["stats"].items(): print(k, [round(x, 3) for x in v])
