"""(2026-11-24) Version 7 of the paper: the student side by base. For the four bases (S SmolLM2-360M, T SmolLM2-1.7B, O OLMo-2-1B,
L8 Llama-3.1-8B) and the six judges that have students on all four (one of each series), per base and per judge:
  acc       accuracy of the judge's students by the human vote (zacc: of its placebo's students; hacc: of the human-trained students)
  hshare    of the pairs a human-trained student gets wrong, the share the judge gets wrong too (hown: their error correlation)
  own       error correlation of the student with its teacher; plac: of the placebo's student with the teacher (bases with placebos)
  share     of the test pairs a student gets wrong, the share its teacher gets wrong too; the same for the placebo's student
  agree     share of test pairs on which the student prefers what its teacher prefers
  gain      the teacher's grade of its own students minus their accuracy by the human vote (points)
and the same means over all twelve judges where a base has them. Counts of judges for which a quantity is larger on one base than on another.
Intervals: 1,000 resamples of the test pairs.   usage: python3 -I v7_trend.py [NB]   (writes an/v7_trend.json)"""
import os as _os
_R = _os.path.dirname(_os.path.abspath(__file__))
while not _os.path.exists(_os.path.join(_R, ".repo_root")) and _os.path.dirname(_R) != _R: _R = _os.path.dirname(_R)
import sys, json, glob, os, numpy as np
NB = int(sys.argv[1]) if len(sys.argv) > 1 else 1000
D2 = (_R + "/work/mark2"); D1 = (_R + "/work/mark"); OUTD = (_R + "/work/more/an")
rows = [json.loads(l) for l in open(f"{D1}/data/pairs.jsonl")]; test = [r for r in rows if r["split"] == "test"]; tid = [r["id"] for r in test]; hum_all = np.array([r["human"] == "A" for r in test])
J = ["C", "CS", "MF", "ML", "OM", "ON", "Q7", "Q3", "P5", "P3", "G8", "G2"]; API = ["C", "CS", "MF", "ML", "OM", "ON"]
def rdl(f):
    o = {}
    if os.path.exists(f):
        for l in open(f): x = json.loads(l); o[x["id"]] = x["label"] == "A"
    return np.array([o.get(i, np.nan) for i in tid], float)
LABF = {t: rdl(f"{D2}/labels2/{t}_0of1.jsonl") for t in J + ["L"] + [t + "b" for t in API]}
cols = np.flatnonzero(np.all([np.isfinite(LABF[t]) for t in LABF], 0)); n = len(cols); hum = hum_all[cols]; LAB = {t: LABF[t][cols] == 1 for t in J}
ST = {}
for f in sorted(glob.glob(f"{D2}/out2/*.json")):
    nm_ = os.path.basename(f)[:-5]
    if nm_.startswith("timing"): continue
    b, l, s = nm_.rsplit("_", 2); x = json.load(open(f)); sc = np.array([x["test"][i] for i in tid]); ST.setdefault((b, l), []).append((sc[:, 0] > sc[:, 1])[cols])
B = ["S", "T", "O", "L8"]; J6 = [x for x in J if all((b, x) in ST for b in B)]; assert len(J6) == 6
def zs(b, x): return [p for l in ("z" + x, "z2" + x, "z3" + x) for p in ST.get((b, l), [])]
def phi(a, c):
    a = a.astype(float) - a.mean(); c = c.astype(float) - c.mean(); d = np.sqrt((a * a).sum() * (c * c).sum()); return float((a * c).sum() / d) if d > 0 else np.nan
def stats(ix):
    o = {}; h = hum[ix]
    for b in B:
        for x in J:
            if (b, x) not in ST: continue
            lx = LAB[x][ix]; et = lx != h; P = [p[ix] for p in ST[(b, x)]]; Z = [p[ix] for p in zs(b, x)]
            o[f"acc|{b}|{x}"] = 100 * float(np.mean([(p == h).mean() for p in P])); o[f"own|{b}|{x}"] = float(np.mean([phi(p != h, et) for p in P]))
            o[f"share|{b}|{x}"] = 100 * float(np.mean([et[p != h].mean() for p in P])); o[f"agree|{b}|{x}"] = 100 * float(np.mean([(p == lx).mean() for p in P])); o[f"gain|{b}|{x}"] = 100 * float(np.mean([(p == lx).mean() - (p == h).mean() for p in P]))
            if Z: o[f"zacc|{b}|{x}"] = 100 * float(np.mean([(p == h).mean() for p in Z]))
            if (b, "H") in ST: HH = [p[ix] for p in ST[(b, "H")]]; o[f"hshare|{b}|{x}"] = 100 * float(np.mean([et[p != h].mean() for p in HH])); o[f"hown|{b}|{x}"] = float(np.mean([phi(p != h, et) for p in HH])); o[f"hacc|{b}|{x}"] = 100 * float(np.mean([(p == h).mean() for p in HH]))
            if Z: o[f"plac|{b}|{x}"] = float(np.mean([phi(p != h, et) for p in Z])); o[f"zshare|{b}|{x}"] = 100 * float(np.mean([et[p != h].mean() for p in Z])); o[f"gap|{b}|{x}"] = o[f"own|{b}|{x}"] - o[f"plac|{b}|{x}"]
            o[f"terr|{x}"] = 100 * float(et.mean())
        for grp, JJ in (("six", J6), ("all", [x for x in J if (b, x) in ST])):
            for k in ("acc", "own", "share", "agree", "gain", "plac", "zshare", "gap", "zacc", "hshare", "hown", "hacc"):
                v = [o[f"{k}|{b}|{x}"] for x in JJ if f"{k}|{b}|{x}" in o]
                if len(v) == len(JJ): o[f"{k}|{b}|{grp}"] = float(np.mean(v))
            for nm_, k1, k2 in (("mz", "share", "zshare"), ("mh", "share", "hshare"), ("ch", "own", "hown")):                # margins of the teacher's own student over the two controls
                if grp == "six" and f"{k1}|{b}|six" in o and f"{k2}|{b}|six" in o:
                    o[f"{nm_}|{b}|six"] = o[f"{k1}|{b}|six"] - o[f"{k2}|{b}|six"]
                    for x in JJ: o[f"{nm_}|{b}|{x}"] = o[f"{k1}|{b}|{x}"] - o[f"{k2}|{b}|{x}"]
            o[f"n|{b}|{grp}"] = float(len(JJ))
    o["terr|six"] = float(np.mean([o[f"terr|{x}"] for x in J6]))
    for a, c in (("S", "T"), ("T", "L8"), ("O", "L8"), ("S", "L8"), ("T", "O")):
        for k in ("own", "share", "agree", "gain", "acc", "gap", "mz", "mh", "ch", "hshare", "hown"):
            if f"{k}|{a}|six" in o and f"{k}|{c}|six" in o:
                o[f"d_{k}|{a}>{c}"] = o[f"{k}|{c}|six"] - o[f"{k}|{a}|six"]; o[f"n_{k}|{a}>{c}"] = float(sum(o[f"{k}|{c}|{x}"] > o[f"{k}|{a}|{x}"] for x in J6))
    return o
O = stats(np.arange(n)); rng = np.random.default_rng(20261124); BS = [stats(rng.integers(0, n, n)) for _ in range(NB)]
CI = {k: [float(np.nanquantile([b[k] for b in BS], 0.025)), float(np.nanquantile([b[k] for b in BS], 0.975))] for k in O}
json.dump(dict(est=O, ci=CI, judges6=J6, n_pairs=int(n), NB=NB), open(f"{OUTD}/v7_trend.json", "w"), indent=1)
for k in O:
    if k.endswith("|six") or k.endswith("|all") or k.startswith("d_") or k.startswith("n_"): print(f"  {k:22s} {O[k]:.3f} [{CI[k][0]:.3f}, {CI[k][1]:.3f}]")
