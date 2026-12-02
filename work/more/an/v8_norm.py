"""(2026-11-24) Version 8.1: the teacher's mark across student bases, with each error correlation divided by its largest possible value given
the two error rates (phi / phi_max), since raw correlations are capped by the error rates and these change with the student.
For the six judges with students on all four bases and the bases with controls (T SmolLM2-1.7B, O OLMo-2-1B, L8 Llama-3.1-8B):
  own_n   phi/phi_max of the judge's own student with the judge (mean over seeds)
  hum_n   the same for the students trained on human votes;   plac_n  for the students of the judge's placebo
  mh_n = own_n - hum_n,  mz_n = own_n - plac_n; means over the six judges; differences between bases with counts of judges.
Errors are against the human vote on the 2,993 test pairs. Intervals: 1,000 resamples of the test pairs.
usage: python3 -I v8_norm.py [NB]   (writes an/v8_norm.json)"""
import os as _os
_R = _os.path.dirname(_os.path.abspath(__file__))
while not _os.path.exists(_os.path.join(_R, ".repo_root")) and _os.path.dirname(_R) != _R: _R = _os.path.dirname(_R)
import sys, json, glob, os, numpy as np
NB = int(sys.argv[1]) if len(sys.argv) > 1 else 1000
D2 = (_R + "/work/mark2"); D1 = (_R + "/work/mark")
rows = [json.loads(l) for l in open(f"{D1}/data/pairs.jsonl")]; test = [r for r in rows if r["split"] == "test"]; tid = [r["id"] for r in test]
hum_all = np.array([r["human"] == "A" for r in test])
J = ["C", "CS", "MF", "ML", "OM", "ON", "Q7", "Q3", "P5", "P3", "G8", "G2"]
def rdl(f):
    o = {}
    for l in open(f): x = json.loads(l); o[x["id"]] = x["label"] == "A"
    return np.array([o.get(i, np.nan) for i in tid], float)
LABF = {t: rdl(f"{D2}/labels2/{t}_0of1.jsonl") for t in J}
cols = np.flatnonzero(np.all([np.isfinite(LABF[t]) for t in J], 0)); n = len(cols); hum = hum_all[cols]; LAB = {t: LABF[t][cols] == 1 for t in J}
ST = {}
for f in sorted(glob.glob(f"{D2}/out2/*.json")):
    nm = os.path.basename(f)[:-5]
    if nm.startswith("timing"): continue
    b, l, s = nm.rsplit("_", 2); x = json.load(open(f)); sc = np.array([x["test"][i] for i in tid]); ST.setdefault((b, l), []).append((sc[:, 0] > sc[:, 1])[cols])
B = ["T", "O", "L8"]; J6 = [x for x in J if all((b, x) in ST for b in ["S", "T", "O", "L8"])]; assert len(J6) == 6
def zs(b, x): return [p for l in ("z" + x, "z2" + x, "z3" + x) for p in ST.get((b, l), [])]
def nphi(a, c):
    a = a.astype(float); c = c.astype(float); pa, pc = a.mean(), c.mean()
    va, vc = pa * (1 - pa), pc * (1 - pc)
    if va <= 0 or vc <= 0: return np.nan, np.nan
    r = ((a - pa) * (c - pc)).mean() / np.sqrt(va * vc); lo, hi = min(pa, pc), max(pa, pc); rmax = np.sqrt(lo * (1 - hi) / (hi * (1 - lo)))
    return r, r / rmax
def stats(ix):
    o = {}; h = hum[ix]
    for b in B:
        HH = [p[ix] for p in ST[(b, "H")]]
        for x in J6:
            et = LAB[x][ix] != h; P = [p[ix] for p in ST[(b, x)]]; Z = [p[ix] for p in zs(b, x)]
            o[f"own_n|{b}|{x}"] = float(np.mean([nphi(p != h, et)[1] for p in P])); o[f"hum_n|{b}|{x}"] = float(np.mean([nphi(p != h, et)[1] for p in HH]))
            o[f"plac_n|{b}|{x}"] = float(np.mean([nphi(p != h, et)[1] for p in Z]))
            o[f"mh_n|{b}|{x}"] = o[f"own_n|{b}|{x}"] - o[f"hum_n|{b}|{x}"]; o[f"mz_n|{b}|{x}"] = o[f"own_n|{b}|{x}"] - o[f"plac_n|{b}|{x}"]
        for k in ("own_n", "hum_n", "plac_n", "mh_n", "mz_n"): o[f"{k}|{b}|six"] = float(np.mean([o[f"{k}|{b}|{x}"] for x in J6]))
    for a, c in (("T", "L8"), ("O", "L8"), ("T", "O")):
        for k in ("own_n", "hum_n", "plac_n", "mh_n", "mz_n"):
            o[f"d_{k}|{a}>{c}"] = o[f"{k}|{c}|six"] - o[f"{k}|{a}|six"]; o[f"n_{k}|{a}>{c}"] = float(sum(o[f"{k}|{c}|{x}"] > o[f"{k}|{a}|{x}"] for x in J6))
    return o
O = stats(np.arange(n)); rng = np.random.default_rng(20261127); BS = [stats(rng.integers(0, n, n)) for _ in range(NB)]
CI = {k: [float(np.nanquantile([b[k] for b in BS], 0.025)), float(np.nanquantile([b[k] for b in BS], 0.975))] for k in O}
json.dump(dict(est=O, ci=CI, judges6=J6, n_pairs=int(n), NB=NB), open((_R + "/work/more/an/v8_norm.json"), "w"), indent=1)
for k in O:
    if k.endswith("|six") or k.startswith("d_") or k.startswith("n_"): print(f"  {k:20s} {O[k]:.3f} [{CI[k][0]:.3f}, {CI[k][1]:.3f}]")
