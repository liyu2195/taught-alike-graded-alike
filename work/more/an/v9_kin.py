"""(2026-11-24) Version 9: what a student shares with each judge, by the tie of its teacher to that judge. On the test pairs of w3_an.py
(all students, all seeds, the three placebo draws), the error correlation (against the human vote) of a student of judge x with judge y,
averaged over students of x, by class of (x, y): y = x (own teacher), y = x's series partner, y of x's kind (API or open weights) but another
series, y of the other kind. The same for the students of x's placebo (classes taken relative to x). Bases T (SmolLM2-1.7B), O (OLMo-2-1B),
L8 (Llama-3.1-8B; one judge of each series has students, the classes still use all twelve judges).
Differences: mean over judges x; t-interval across the judges x.   usage: python3 -I v9_kin.py   (writes an/v9_kin.json)"""
import os as _os
_R = _os.path.dirname(_os.path.abspath(__file__))
while not _os.path.exists(_os.path.join(_R, ".repo_root")) and _os.path.dirname(_R) != _R: _R = _os.path.dirname(_R)
import sys, json, glob, os, numpy as np
from scipy import stats as sps
D2 = (_R + "/work/mark2"); D1 = (_R + "/work/mark")
rows = [json.loads(l) for l in open(f"{D1}/data/pairs.jsonl")]; test = [r for r in rows if r["split"] == "test"]; tid = [r["id"] for r in test]
hum_all = np.array([r["human"] == "A" for r in test])
J = ["C", "CS", "MF", "ML", "OM", "ON", "Q7", "Q3", "P5", "P3", "G8", "G2"]; API = ["C", "CS", "MF", "ML", "OM", "ON"]
SER = {"C": "Cl", "CS": "Cl", "MF": "Ge", "ML": "Ge", "OM": "GP", "ON": "GP", "Q7": "Qw", "Q3": "Qw", "P5": "Ph", "P3": "Ph", "G8": "Gr", "G2": "Gr"}
KIND = {x: ("API" if x in API else "open") for x in J}; PART = {x: [y for y in J if y != x and SER[y] == SER[x]][0] for x in J}
def rdl(f):
    o = {}
    if os.path.exists(f):
        for l in open(f): x = json.loads(l); o[x["id"]] = x["label"] == "A"
    return np.array([o.get(i, np.nan) for i in tid], float)
LABF = {t: rdl(f"{D2}/labels2/{t}_0of1.jsonl") for t in J + ["L"] + [t + "b" for t in API]}
V = np.all([np.isfinite(LABF[t]) for t in J + ["L"] + [t + "b" for t in API]], 0); cols = np.flatnonzero(V); n = len(cols)
hum = hum_all[cols]; LAB = {t: LABF[t][cols] == 1 for t in J}; EJ = {y: (LAB[y] != hum).astype(float) for y in J}
ST = []
for f in sorted(glob.glob(f"{D2}/out2/*.json")):
    nm_ = os.path.basename(f)[:-5]
    if nm_.startswith("timing"): continue
    b, l, s = nm_.rsplit("_", 2); x = json.load(open(f)); sc = np.array([x["test"][i] for i in tid]); ST.append(dict(base=b, lab=l, pref=(sc[:, 0] > sc[:, 1])[cols]))
def phi(a, c):
    a = a - a.mean(); c = c - c.mean(); return float((a * c).sum() / np.sqrt((a * a).sum() * (c * c).sum()))
def cls(x, y):
    if y == x: return "own"
    if y == PART[x]: return "partner"
    return "kind" if KIND[y] == KIND[x] else "otherkind"
C = ("own", "partner", "kind", "otherkind"); out = {"est": {}, "ci": {}, "n_students": {}}
for b in ("T", "O", "L8"):
    for who in ("judge", "placebo"):
        per = {c: {} for c in C}
        for x in J:
            labs = [x] if who == "judge" else ["z" + x, "z2" + x, "z3" + x]
            S_ = [s for s in ST if s["base"] == b and s["lab"] in labs]
            if not S_: continue
            out["n_students"][f"{b}|{who}|{x}"] = len(S_)
            for c in C:
                v = [phi((s["pref"] != hum).astype(float), EJ[y]) for s in S_ for y in J if cls(x, y) == c]; per[c][x] = float(np.mean(v))
        for c in C:
            if per[c]:
                v_ = np.array(list(per[c].values())); out["est"][f"{b}|{who}|{c}"] = float(v_.mean()); out["est"][f"{b}|{who}|{c}|n"] = len(per[c])
                h_ = float(sps.t.ppf(0.975, len(v_) - 1) * v_.std(ddof=1) / np.sqrt(len(v_))); out["ci"][f"{b}|{who}|{c}"] = [float(v_.mean()) - h_, float(v_.mean()) + h_]
                out.setdefault("per_judge", {})[f"{b}|{who}|{c}"] = per[c]
        if who == "judge":
            jud = per
    # differences across judges x
    for a_, b_ in (("own", "partner"), ("partner", "kind"), ("kind", "otherkind"), ("own", "otherkind")):
        xs = [x for x in J if x in jud[a_] and x in jud[b_]]; d = np.array([jud[a_][x] - jud[b_][x] for x in xs])
        m = float(d.mean()); h = float(sps.t.ppf(0.975, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d)))
        out["est"][f"{b}|d|{a_}-{b_}"] = m; out["ci"][f"{b}|d|{a_}-{b_}"] = [m - h, m + h]; out["est"][f"{b}|d|{a_}-{b_}|npos"] = int((d > 0).sum()); out["est"][f"{b}|d|{a_}-{b_}|n"] = len(d)
json.dump(out, open((_R + "/work/more/an/v9_kin.json"), "w"), indent=1)
for k, v in out["est"].items(): print(k, round(v, 3) if isinstance(v, float) else v, [round(z, 3) for z in out["ci"].get(k, [])])
