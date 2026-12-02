"""(2026-11-24) Version 6.1 of the paper: numbers for the Llama-3.1-8B students (base L8; six judges, one of each series, their placebos, the
human vote) that w3_an.json does not hold, on the test pairs of w3_an.py.
  grader   the seven groups of 8B students (six judges, human vote) ranked under each of the seven labellings; a judge's grade of its own
           students minus their accuracy by the human vote
  agree    share of test pairs on which a student prefers the response its teacher prefers / a judge of another series / the placebo's student
  size     the same six judges on every base: error correlation of a student with its teacher (from the stored test scores)
  noise    API judges: agreement with the teacher's label where its two presentation orders agree and where they do not
Intervals: 1,000 resamples of the test pairs.   usage: python3 -I v61_l8.py [NB]   (writes an/v61_l8.json)"""
import os as _os
_R = _os.path.dirname(_os.path.abspath(__file__))
while not _os.path.exists(_os.path.join(_R, ".repo_root")) and _os.path.dirname(_R) != _R: _R = _os.path.dirname(_R)
import sys, json, glob, os, numpy as np
NB = int(sys.argv[1]) if len(sys.argv) > 1 else 1000
D2 = (_R + "/work/mark2"); D1 = (_R + "/work/mark"); OUTD = (_R + "/work/more/an")
rows = [json.loads(l) for l in open(f"{D1}/data/pairs.jsonl")]; test = [r for r in rows if r["split"] == "test"]; tid = [r["id"] for r in test]; hum_all = np.array([r["human"] == "A" for r in test])
J = ["C", "CS", "MF", "ML", "OM", "ON", "Q7", "Q3", "P5", "P3", "G8", "G2"]; API = ["C", "CS", "MF", "ML", "OM", "ON"]
SER = {"C": "Cl", "CS": "Cl", "MF": "Ge", "ML": "Ge", "OM": "GP", "ON": "GP", "Q7": "Qw", "Q3": "Qw", "P5": "Ph", "P3": "Ph", "G8": "Gr", "G2": "Gr"}
def rdl(f):
    o = {}
    if os.path.exists(f):
        for l in open(f): x = json.loads(l); o[x["id"]] = x["label"] == "A"
    return np.array([o.get(i, np.nan) for i in tid], float)
LABF = {t: rdl(f"{D2}/labels2/{t}_0of1.jsonl") for t in J + ["L"] + [t + "b" for t in API]}
cols = np.flatnonzero(np.all([np.isfinite(LABF[t]) for t in LABF], 0)); n = len(cols); hum = hum_all[cols]; LAB = {t: LABF[t][cols] == 1 for t in J}
WL = {x: rdl(f"{D2}/labels2/{x}w_test.jsonl")[cols] for x in API}; CONS = {x: np.isfinite(WL[x]) & ((WL[x] == 1) == LAB[x]) for x in API}; HASW = {x: np.isfinite(WL[x]) for x in API}
ST = {}; RB = {}; MIN = 0.0
for f in sorted(glob.glob(f"{D2}/out2/*.json")):
    nm_ = os.path.basename(f)[:-5]
    if nm_.startswith("timing"): continue
    b, l, s = nm_.rsplit("_", 2); x = json.load(open(f)); sc = np.array([x["test"][i] for i in tid]); ST.setdefault((b, l), []).append((sc[:, 0] > sc[:, 1])[cols])
    if b == "L8": RB[l] = 100 * x["rb2_acc"]; MIN += x.get("minutes") or 0
J8 = [x for x in J if ("L8", x) in ST]; assert len(J8) == 6 and len({SER[x] for x in J8}) == 6 and ("L8", "H") in ST; print("8B students:", sorted(l for (b, l) in ST if b == "L8"))
def phi(a, c):
    a = a.astype(float) - a.mean(); c = c.astype(float) - c.mean(); d = np.sqrt((a * a).sum() * (c * c).sum()); return float((a * c).sum() / d) if d > 0 else np.nan
def stats(ix):
    o = {}; h = hum[ix]; L = {t: LAB[t][ix] for t in J}; REF = dict({x: L[x] for x in J8}, H=h); G = J8 + ["H"]; P = {g: [p[ix] for p in ST[("L8", g)]] for g in G}
    acc = {r: {g: float(np.mean([(p == REF[r]).mean() for p in P[g]])) for g in G} for r in G}; rk = lambda r, g: 1 + sorted(G, key=lambda q: -acc[r][q]).index(g); gain = {x: 100 * (acc[x][x] - acc["H"][x]) for x in J8}
    o["first_own"] = float(sum(rk(x, x) == 1 for x in J8)); o["second_own"] = float(sum(rk(x, x) == 2 for x in J8)); o["rank_own_by_own"] = float(np.mean([rk(x, x) for x in J8])); o["rank_own_by_human"] = float(np.mean([rk("H", x) for x in J8]))
    o["rank_H_by_judge"] = float(np.mean([rk(x, "H") for x in J8])); o["rank_H_by_judge_min"] = float(min(rk(x, "H") for x in J8)); o["rank_H_by_judge_max"] = float(max(rk(x, "H") for x in J8)); o["rank_H_by_human"] = float(rk("H", "H"))
    o["gain"] = float(np.mean(list(gain.values()))); o["gain_min"] = float(min(gain.values())); o["gain_max"] = float(max(gain.values())); o["gain|API"] = float(np.mean([gain[x] for x in J8 if x in API])); o["gain|open"] = float(np.mean([gain[x] for x in J8 if x not in API]))
    o["acc_H"] = 100 * acc["H"]["H"]; o["acc_min"] = 100 * min(acc["H"][x] for x in J8); o["acc_max"] = 100 * max(acc["H"][x] for x in J8)
    for x in J8: o[f"gain|{x}"] = gain[x]; o[f"rank_by_human|{x}"] = float(rk("H", x)); o[f"rank_by_own|{x}"] = float(rk(x, x)); o[f"acc|{x}"] = 100 * acc["H"][x]
    ao = {x: float(np.mean([(p == L[x]).mean() for p in P[x]])) for x in J8}; at = {x: float(np.mean([(p == L[y]).mean() for p in P[x] for y in J if SER[y] != SER[x]])) for x in J8}
    ap = {x: float(np.mean([(p[ix] == L[x]).mean() for p in ST[("L8", "z" + x)]])) for x in J8}
    o["agree_own"] = 100 * float(np.mean(list(ao.values()))); o["agree_other"] = 100 * float(np.mean(list(at.values()))); o["agree_placebo"] = 100 * float(np.mean(list(ap.values()))); o["agree_own_gt_placebo"] = float(sum(ao[x] > ap[x] for x in J8)); o["agree_own_gt_other"] = float(sum(ao[x] > at[x] for x in J8))
    fc, fi = [], []
    for x in [y for y in J8 if y in API]:
        c = CONS[x][ix]; inc = HASW[x][ix] & ~c; fc.append(np.mean([(p[c] == L[x][c]).mean() for p in P[x]])); fi.append(np.mean([(p[inc] == L[x][inc]).mean() for p in P[x]]))
    o["follow_cons"] = 100 * float(np.mean(fc)); o["follow_inc"] = 100 * float(np.mean(fi))
    # the same six judges on every base: a student's error correlation with its teacher
    for b in ("S", "T", "O", "L8"):
        v = {x: float(np.mean([phi(p[ix] != h, L[x] != h) for p in ST[(b, x)]])) for x in J8}; o[f"own6|{b}"] = float(np.mean(list(v.values())))
        for x in J8: o[f"own6|{b}|{x}"] = v[x]
    o["n_8b_above_1p7b"] = float(sum(o[f"own6|L8|{x}"] > o[f"own6|T|{x}"] for x in J8)); o["n_8b_above_olmo"] = float(sum(o[f"own6|L8|{x}"] > o[f"own6|O|{x}"] for x in J8)); o["n_1p7b_above_360m"] = float(sum(o[f"own6|T|{x}"] > o[f"own6|S|{x}"] for x in J8))
    o["own6_8b_minus_1p7b"] = o["own6|L8"] - o["own6|T"]
    return o
O = stats(np.arange(n)); rng = np.random.default_rng(20261124); BS = [stats(rng.integers(0, n, n)) for _ in range(NB)]
CI = {k: [float(np.nanquantile([b[k] for b in BS], 0.025)), float(np.nanquantile([b[k] for b in BS], 0.975))] for k in O}
json.dump(dict(est=O, ci=CI, judges=J8, n_students=sum(len(v) for (b, l), v in ST.items() if b == "L8"), n_pairs=int(n), NB=NB, rb2={k: v for k, v in RB.items()}, train_hours=MIN / 60), open(f"{OUTD}/v61_l8.json", "w"), indent=1)
for k in O:
    if k.count("|") < 2: print(f"  {k:26s} {O[k]:.3f} [{CI[k][0]:.3f}, {CI[k][1]:.3f}]")
