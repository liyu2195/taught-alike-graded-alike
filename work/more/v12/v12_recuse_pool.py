"""(2026-11-25) Pooled interval for recusal (v12_recuse.py): the gain in Spearman over a single judge averaged over the three bases with
human-vote students (SmolLM2-1.7B, OLMo-2-1B, Llama-3.1-8B), one pair resample shared by the three bases (1,000 resamples); and the paired
comparison behind the human-vote students' rank: each family of judges grades the human-vote students against the students of the other
family (same graders on both sides).
usage: python3 -I v12_recuse_pool.py   (writes v12/v12_recuse_pool.json)"""
import os as _os
_R = _os.path.dirname(_os.path.abspath(__file__))
while not _os.path.exists(_os.path.join(_R, ".repo_root")) and _os.path.dirname(_R) != _R: _R = _os.path.dirname(_R)
import json, numpy as np, runpy, sys
sys.argv = ["x"]; src = open((_R + "/work/more/v12/v12_recuse.py")).read()
exec(src[src.index('import json, glob'):src.index('rng = np.random.default_rng(20261125)')])
def fam_gap(b, ix):
    """per family F of judges: grade of the human-vote students minus mean grade of the other family's students, graded by F's judges"""
    graders = [g for g in J if g in ST[b]]; out = {}
    for F, nm in ((True, "API judges"), (False, "open-weight judges")):
        gF = [g for g in graders if (g in API) == F]; other = [s for s in graders if (s in API) != F]
        gh = np.mean([np.mean([np.mean(p[ix] == LAB[g][ix]) for p in ST[b]["H"]]) for g in gF])
        go = np.mean([np.mean([np.mean([np.mean(p[ix] == LAB[g][ix]) for p in ST[b][s]]) for s in other]) for g in gF])
        out[nm] = 100 * (gh - go)
    return out
rng = np.random.default_rng(7); full = np.arange(N); OUT = {}
pt = {b: run(b, full) for b in ("T", "O", "L8")}
OUT["point"] = {"M2_mean_rho_all": float(np.mean([pt[b]["M2"]["rho_all"] for b in pt])), "M0_mean_rho_all": float(np.mean([pt[b]["M0_mean"]["rho_all"] for b in pt])),
                "M0_max_rho_all": {b: pt[b]["M0_max"]["rho_all"] for b in pt}, "M2_rho_all": {b: pt[b]["M2"]["rho_all"] for b in pt}}
OUT["fam_gap"] = {b: fam_gap(b, full) for b in ("T", "O", "L8")}
d, gaps = [], []
for _ in range(1000):
    ix = rng.integers(0, N, N); r = {b: run(b, ix) for b in ("T", "O", "L8")}
    d.append(np.mean([r[b]["M2"]["rho_all"] - r[b]["M0_mean"]["rho_all"] for b in r]))
    gaps.append([v for b in ("T", "O", "L8") for v in fam_gap(b, ix).values()])
gaps = np.array(gaps)
OUT["pooled_gain"] = [float(np.mean(d)), float(np.quantile(d, 0.025)), float(np.quantile(d, 0.975))]
OUT["fam_gap_ci"] = {f"{b}|{nm}": [float(np.quantile(gaps[:, k], 0.025)), float(np.quantile(gaps[:, k], 0.975))] for k, (b, nm) in enumerate([(b, nm) for b in ("T", "O", "L8") for nm in ("API judges", "open-weight judges")])}
print(json.dumps(OUT, indent=1))
json.dump(OUT, open((_R + "/work/more/v12/v12_recuse_pool.json"), "w"), indent=1)
