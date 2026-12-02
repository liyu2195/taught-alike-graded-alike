"""(2026-11-24) Merges the bootstrap draws of v10_kim_removal.py (seeds 101-105, 200 draws each) into an/v10_kim_removal.json (estimate and
95% intervals over 1,000 draws that resample models and questions together).   usage: python3 -I v10_merge.py"""
import os as _os
_R = _os.path.dirname(_os.path.abspath(__file__))
while not _os.path.exists(_os.path.join(_R, ".repo_root")) and _os.path.dirname(_R) != _R: _R = _os.path.dirname(_R)
import json, glob, numpy as np
F = sorted(glob.glob((_R + "/work/more/an/v10_kim_removal_draws_1*.json"))); D = [json.load(open(f)) for f in F]
E0 = D[0]["est"]; assert all(d["est"] == E0 for d in D); R = [r for d in D for r in d["draws"]]
CI = {k: [float(np.quantile([r[k] for r in R], 0.025)), float(np.quantile([r[k] for r in R], 0.975))] for k in E0}
json.dump(dict(est=E0, ci=CI, NB=len(R), seeds=[d["seed"] for d in D]), open((_R + "/work/more/an/v10_kim_removal.json"), "w"), indent=1)
for k in E0: print(k, round(100 * E0[k], 1), [round(100 * x, 1) for x in CI[k]])
