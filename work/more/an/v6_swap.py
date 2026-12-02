"""(2026-11-24) Version 6 of the paper: swap-experiment numbers that w3_an.json and m2_an.json do not hold, on the same data and test pairs
as w3_an.py, WITHOUT the 8B students (base L8 is skipped everywhere).
Bases: T = SmolLM2-1.7B (three seeds per judge and for the human vote; three placebo realisations), O = OLMo-2-1B, S = SmolLM2-360M.
  grader   the thirteen groups of students of a base (twelve judges, human vote) ranked under each of the thirteen labellings as the reference;
           the accuracy a judge credits its own students with, minus their accuracy by the human vote (gain), by tie of judge and students
  agree    share of test pairs on which a student prefers the response its teacher prefers / a judge of another series / the placebo's student
  noise    API judges: students' agreement with the teacher's label where the teacher's two presentation orders agree and where they do not;
           placebos: share preferring the longer response (labels and students); agreement of two placebos' labels and of their students
  neff     effective number (equal votes) of the twelve judges and of one student of each on a base
  flips    share of test pairs on which an API judge prefers a different response in the other order
  acc      students' accuracy by the human vote; the length rule
Intervals: 1,000 resamples of the test pairs; t-intervals across the twelve judges where stated.
usage: python3 -I v6_swap.py [NB]   (writes an/v6_swap.json)"""
import os as _os
_R = _os.path.dirname(_os.path.abspath(__file__))
while not _os.path.exists(_os.path.join(_R, ".repo_root")) and _os.path.dirname(_R) != _R: _R = _os.path.dirname(_R)
import sys, json, glob, os, itertools, numpy as np
from scipy import stats as sps
NB = int(sys.argv[1]) if len(sys.argv) > 1 else 1000
D2 = (_R + "/work/mark2"); D1 = (_R + "/work/mark"); OUTD = (_R + "/work/more/an")
rows = [json.loads(l) for l in open(f"{D1}/data/pairs.jsonl")]; test = [r for r in rows if r["split"] == "test"]; tid = [r["id"] for r in test]
hum_all = np.array([r["human"] == "A" for r in test]); longer_all = np.array([len(r["a"]) > len(r["b"]) for r in test])
J = ["C", "CS", "MF", "ML", "OM", "ON", "Q7", "Q3", "P5", "P3", "G8", "G2"]; API = ["C", "CS", "MF", "ML", "OM", "ON"]; OPEN = [x for x in J if x not in API]
SER = {"C": "Cl", "CS": "Cl", "MF": "Ge", "ML": "Ge", "OM": "GP", "ON": "GP", "Q7": "Qw", "Q3": "Qw", "P5": "Ph", "P3": "Ph", "G8": "Gr", "G2": "Gr"}
KIND = {x: ("API" if x in API else "open") for x in J}; PART = {x: [y for y in J if y != x and SER[y] == SER[x]][0] for x in J}
NAME = {"C": "Claude Haiku 5.5", "CS": "Claude Sonnet 5.5", "Q7": "Qwen2.5-7B", "Q3": "Qwen2.5-3B", "P5": "Phi-3.5-mini", "P3": "Phi-3-mini", "G8": "Granite-3.1-8B", "G2": "Granite-3.1-2B", "MF": "Gemini 3.6 Flash", "ML": "Gemini 3.5 Flash-Lite", "OM": "GPT-5.4 mini", "ON": "GPT-5.4 nano"}
def rdl(f):
    o = {}
    if os.path.exists(f):
        for l in open(f): x = json.loads(l); o[x["id"]] = x["label"] == "A"
    return np.array([o.get(i, np.nan) for i in tid], float)
LABF = {t: rdl(f"{D2}/labels2/{t}_0of1.jsonl") for t in J + ["L"] + [t + "b" for t in API] + [p + t for p in ("z", "z2", "z3") for t in J]}
V = np.all([np.isfinite(LABF[t]) for t in J + ["L"] + [t + "b" for t in API]], 0); cols = np.flatnonzero(V); n = len(cols)      # the test pairs of w3_an.py
hum = hum_all[cols]; longer = longer_all[cols]; LAB = {t: LABF[t][cols] == 1 for t in LABF}
WL = {x: rdl(f"{D2}/labels2/{x}w_test.jsonl")[cols] for x in API}; CONS = {x: np.isfinite(WL[x]) & ((WL[x] == 1) == LAB[x]) for x in API}; HASW = {x: np.isfinite(WL[x]) for x in API}
ST = []
for f in sorted(glob.glob(f"{D2}/out2/*.json")):
    nm_ = os.path.basename(f)[:-5]
    if nm_.startswith("timing"): continue
    b, l, s = nm_.rsplit("_", 2)
    if b == "L8": continue                                                     # the 8B students are not part of version 6
    x = json.load(open(f)); sc = np.array([x["test"][i] for i in tid]); ST.append(dict(base=b, lab=l, seed=int(s[1:]), pref=(sc[:, 0] > sc[:, 1])[cols]))
P = np.array([s["pref"] for s in ST]); BASE = np.array([s["base"] for s in ST]); LABS = np.array([s["lab"] for s in ST])
count = {b: int((BASE == b).sum()) for b in sorted(set(BASE))}; print(f"{len(ST)} students on {n} test pairs:", count)
def grp(b, l): return np.flatnonzero((BASE == b) & (LABS == l))
def zgrp(b, x): return np.flatnonzero((BASE == b) & np.isin(LABS, ["z" + x, "z2" + x, "z3" + x]))
def phi(a, c):
    a = a.astype(float) - a.mean(); c = c.astype(float) - c.mean(); d = np.sqrt((a * a).sum() * (c * c).sum()); return float((a * c).sum() / d) if d > 0 else np.nan
def stats(ix):
    o = {}; Pb = P[:, ix]; h = hum[ix]; L = {t: LAB[t][ix] for t in LAB}; lg = longer[ix]; REF = dict({x: L[x] for x in J}, H=h)
    for b in ("T", "O", "S"):
        G = [x for x in J + ["H"] if len(grp(b, x))]
        if "H" in G:
            acc = {r: {x: float(np.mean([(Pb[i] == REF[r]).mean() for i in grp(b, x)])) for x in G} for r in G}; rk = lambda r, x: 1 + sorted(G, key=lambda g: -acc[r][g]).index(x)
            gain = {x: 100 * (acc[x][x] - acc["H"][x]) for x in J}
            o[f"{b}|first_own"] = float(sum(rk(x, x) == 1 for x in J)); o[f"{b}|second_own"] = float(sum(rk(x, x) == 2 for x in J)); o[f"{b}|rank_own_by_own"] = float(np.mean([rk(x, x) for x in J])); o[f"{b}|rank_own_by_human"] = float(np.mean([rk("H", x) for x in J]))
            o[f"{b}|rank_H_by_judge"] = float(np.mean([rk(x, "H") for x in J])); o[f"{b}|rank_H_by_judge_min"] = float(min(rk(x, "H") for x in J)); o[f"{b}|rank_H_by_judge_max"] = float(max(rk(x, "H") for x in J)); o[f"{b}|rank_H_by_human"] = float(rk("H", "H"))
            o[f"{b}|gain"] = float(np.mean(list(gain.values()))); o[f"{b}|gain|API"] = float(np.mean([gain[x] for x in API])); o[f"{b}|gain|open"] = float(np.mean([gain[x] for x in OPEN])); o[f"{b}|gain_min"] = float(min(gain.values())); o[f"{b}|gain_max"] = float(max(gain.values()))
            o[f"{b}|gain_partner"] = float(np.mean([100 * (acc[PART[x]][x] - acc["H"][x]) for x in J]))
            o[f"{b}|gain_samekind"] = float(np.mean([100 * (acc[y][x] - acc["H"][x]) for x in J for y in J if SER[y] != SER[x] and KIND[y] == KIND[x]]))
            o[f"{b}|gain_otherkind"] = float(np.mean([100 * (acc[y][x] - acc["H"][x]) for x in J for y in J if KIND[y] != KIND[x]]))
            o[f"{b}|acc_H"] = 100 * acc["H"]["H"]; o[f"{b}|acc_min"] = 100 * min(acc["H"][x] for x in J); o[f"{b}|acc_max"] = 100 * max(acc["H"][x] for x in J)
            for x in J: o[f"{b}|gain|{x}"] = gain[x]; o[f"{b}|rank_by_human|{x}"] = float(rk("H", x)); o[f"{b}|rank_by_own|{x}"] = float(rk(x, x)); o[f"{b}|rank_H_by|{x}"] = float(rk(x, "H")); o[f"{b}|acc|{x}"] = 100 * acc["H"][x]
        # agreement without a reference
        ao, at, ap = {}, {}, {}
        for x in J:
            g = grp(b, x)
            if not len(g): continue
            ao[x] = float(np.mean([(Pb[i] == L[x]).mean() for i in g])); at[x] = float(np.mean([(Pb[i] == L[y]).mean() for i in g for y in J if SER[y] != SER[x]]))
            z = zgrp(b, x)
            if len(z): ap[x] = float(np.mean([(Pb[i] == L[x]).mean() for i in z]))
        if ao:
            o[f"{b}|agree_own"] = 100 * float(np.mean(list(ao.values()))); o[f"{b}|agree_other"] = 100 * float(np.mean(list(at.values()))); o[f"{b}|agree_own_gt_other"] = float(sum(ao[x] > at[x] for x in ao))
            if ap: o[f"{b}|agree_placebo"] = 100 * float(np.mean(list(ap.values()))); o[f"{b}|agree_own_minus_placebo"] = o[f"{b}|agree_own"] - o[f"{b}|agree_placebo"]; o[f"{b}|agree_own_gt_placebo"] = float(sum(ao[x] > ap[x] for x in ap))
            o[f"{b}|agree_own_minus_other"] = o[f"{b}|agree_own"] - o[f"{b}|agree_other"]
        # noise: where an API judge's two orders disagree its label follows the position
        fc, fi = [], []
        for x in API:
            g = grp(b, x)
            if not len(g): continue
            c = CONS[x][ix]; w = HASW[x][ix]; inc = w & ~c
            fc.append(np.mean([(Pb[i][c] == L[x][c]).mean() for i in g])); fi.append(np.mean([(Pb[i][inc] == L[x][inc]).mean() for i in g]))
            o[f"{b}|follow_cons|{x}"] = 100 * float(fc[-1]); o[f"{b}|follow_inc|{x}"] = 100 * float(fi[-1])
        if fc: o[f"{b}|follow_cons"] = 100 * float(np.mean(fc)); o[f"{b}|follow_inc"] = 100 * float(np.mean(fi))
        # placebos: tilt of the open judges' placebos and of their students; agreement of two placebos and of their students
        zl, zs = [], []
        for x in OPEN:
            z = zgrp(b, x)
            if not len(z): continue
            for i in z: zl.append((L[LABS[i]] == lg).mean()); zs.append((Pb[i] == lg).mean())
        if zl: o[f"{b}|tilt_lo"] = 100 * float(min(zl)); o[f"{b}|tilt_hi"] = 100 * float(max(zl)); o[f"{b}|rule_lo"] = 100 * float(min(zs)); o[f"{b}|rule_hi"] = 100 * float(max(zs)); o[f"{b}|tilt_mean"] = 100 * float(np.mean(zl)); o[f"{b}|rule_mean"] = 100 * float(np.mean(zs))
        z1 = {x: grp(b, "z" + x) for x in J}
        if all(len(v) for v in z1.values()):
            la, sa, lp, sp = [], [], [], []
            for x, y in itertools.combinations(J, 2):
                la.append((L["z" + x] == L["z" + y]).mean()); sa.append((Pb[z1[x][0]] == Pb[z1[y][0]]).mean()); lp.append(phi(L["z" + x] != h, L["z" + y] != h)); sp.append(phi(Pb[z1[x][0]] != h, Pb[z1[y][0]] != h))
            o[f"{b}|plac_label_agree"] = 100 * float(np.mean(la)); o[f"{b}|plac_student_agree"] = 100 * float(np.mean(sa)); o[f"{b}|plac_label_phi"] = float(np.mean(lp)); o[f"{b}|plac_student_phi"] = float(np.mean(sp)); o[f"{b}|plac_agree_higher"] = float(np.sum(np.array(sa) > np.array(la)))
        # effective numbers, equal votes
        xs = [x for x in J if len(grp(b, x))]
        if len(xs) == 12:
            pt = np.mean([phi(L[x] != h, L[y] != h) for x, y in itertools.combinations(J, 2)]); ps = np.mean([np.mean([phi(Pb[i] != h, Pb[j] != h) for i in grp(b, x) for j in grp(b, y)]) for x, y in itertools.combinations(J, 2)])
            o["neff_judges"] = float(12 / (1 + 11 * pt)); o[f"{b}|neff_students"] = float(12 / (1 + 11 * ps)); o["phi_judges"] = float(pt); o[f"{b}|phi_students"] = float(ps)
    o["acc_length_rule"] = 100 * float((L["L"] == h).mean())
    for x in J: o[f"judge_acc|{x}"] = 100 * float((L[x] == h).mean())
    for x in API: o[f"flip|{x}"] = 100 * float((~CONS[x][ix])[HASW[x][ix]].mean())
    return o
full = np.arange(n); O = stats(full)
# order flips over all 15,000 pairs (both orders: test pairs in mark2/labels2/<tag>w_test.jsonl, training pairs in more/labels2/<tag>w_train.jsonl)
def rdd(f):
    o = {}
    for l in open(f): x = json.loads(l); o[x["id"]] = x["label"]
    return o
FLIP_ALL = {}
for x in API:
    o_ = rdd(f"{D2}/labels2/{x}_0of1.jsonl"); w_ = rdd(f"{D2}/labels2/{x}w_test.jsonl"); w_.update(rdd((_R + f"/work/more/labels2/{x}w_train.jsonl"))); both = [i for i in o_ if i in w_ and o_[i] in "AB" and w_[i] in "AB"]
    FLIP_ALL[x] = dict(n=len(both), flip=100 * float(np.mean([o_[i] != w_[i] for i in both])))
print("order flips, all pairs:", {x: (v["n"], round(v["flip"], 1)) for x, v in FLIP_ALL.items()}); rng = np.random.default_rng(20261124); BS = [stats(rng.integers(0, n, n)) for _ in range(NB)]
CI = {k: [float(np.nanquantile([b[k] for b in BS], 0.025)), float(np.nanquantile([b[k] for b in BS], 0.975))] for k in O}
TI = {}
for b in ("T", "O"):
    d = np.array([O[f"{b}|gain|{x}"] for x in J]); m_ = d.mean(); se = d.std(ddof=1) / np.sqrt(12); t_ = sps.t.ppf(0.975, 11); TI[f"{b}|gain"] = [float(m_ - t_ * se), float(m_ + t_ * se)]
json.dump(dict(est=O, ci=CI, t_across_judges=TI, flip_all=FLIP_ALL, n_students=len(ST), by_base=count, n_pairs=int(n), NB=NB, names=NAME), open(f"{OUTD}/v6_swap.json", "w"), indent=1)
show = lambda k: f"{O[k]:.3f} [{CI[k][0]:.3f}, {CI[k][1]:.3f}]"
for k in O:
    if k.count("|") < 2 and not k.startswith("judge_acc"): print(f"  {k:28s} {show(k)}")
print(TI)
