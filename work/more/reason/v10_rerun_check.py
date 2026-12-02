"""(2026-11-24) Version 10: does keeping the lowest-setting answers on the 3,777 questions not asked again bias the reasoning-on comparison?
On the 400 questions drawn at random from those that all twelve answered by the key at the lowest setting (qset.json 'sample'), count the new misses
with reasoning on, per model, and the new joint misses (both miss with reasoning on, not both at the lowest setting), per pair of the eleven models;
scale by 3,777 / 400 and set against the pairs' joint misses over all 5,406 questions. Data loading as in x6_an.py.   usage: python3 -I v10_rerun_check.py"""
import os as _os
_R = _os.path.dirname(_os.path.abspath(__file__))
while not _os.path.exists(_os.path.join(_R, ".repo_root")) and _os.path.dirname(_R) != _R: _R = _os.path.dirname(_R)
import json, re, sys, numpy as np
src = open((_R + "/work/more/reason/x6_an.py")).read(); exec(src[src.index("S = (_R + \"/work/story\")"):src.index("s1 = json.load(")], globals())
smp = np.zeros(N, bool)
for n in q["sample"]: smp[[k for k, r in enumerate(ROWS) if r["n"] == n][0]] = True
rest = ~inq; assert smp.sum() == 400 and rest.sum() == N - len(q["missed"]) - 400
MLo = ((LO != key[None]) & (LO >= -1)); MHi = ((HI != key[None]) & (HI >= -1)); assert not MLo[:, smp].any()
new_m = (MHi & ~MLo)[:, smp].sum(1); ia, ib = np.triu_indices(len(MOD), 1)
new_j = ((MHi[ia] & MHi[ib]) & ~(MLo[ia] & MLo[ib]))[:, smp].sum(1); joint_hi = (MHi[ia] & MHi[ib]).sum(1)
sc = rest.sum() / smp.sum()
out = dict(sample=int(smp.sum()), kept=int(rest.sum()), new_misses_per_model=float(new_m.mean()), new_joint_per_pair=float(new_j.mean()),
           new_joint_per_pair_scaled=float(new_j.mean() * sc), joint_per_pair_all=float(joint_hi.mean()))
json.dump(out, open((_R + "/work/more/reason/v10_rerun_check.json"), "w"), indent=1); print(out)
