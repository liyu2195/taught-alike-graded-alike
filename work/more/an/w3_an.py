"""(2026-11-24) Wave 3 of the labeller swap: the pre-registered quantities (records/2026-11-24/wave3_design_and_bars.md).
Students: mark2/out2/<base>_<labelling>_s<seed>.json (bases T SmolLM2-1.7B, S SmolLM2-360M, O OLMo-2-1B, L8 Llama-3.1-8B; labellings: the
twelve judges, placebos z<tag> and z2<tag>, z3<tag>, order-averaged API labels <tag>b and their placebos z<tag>b, H human vote, L length rule).
Teachers: mark2/labels2/<tag>_0of1.jsonl (open judges debiased over both orders, API judges stored order) and <tag>b_0of1.jsonl.
Error = preference differs from the human vote, on the test pairs that carry every judge's label; phi between error indicators.
own = phi(student, its teacher); other = mean phi(student, judge of another series); placebo = phi(student of the teacher's placebo, teacher).
Intervals: test pairs resampled (NB times); for gaps also a t-interval across judges.
usage: python3 -I w3_an.py [NB]    (writes an/w3_an.json)"""
import os as _os
_R = _os.path.dirname(_os.path.abspath(__file__))
while not _os.path.exists(_os.path.join(_R, ".repo_root")) and _os.path.dirname(_R) != _R: _R = _os.path.dirname(_R)
import sys, json, glob, os, itertools, numpy as np
NB = int(sys.argv[1]) if len(sys.argv) > 1 else 200
D2 = (_R + "/work/mark2"); D1 = (_R + "/work/mark"); OUTD = (_R + "/work/more/an")
rows = [json.loads(l) for l in open(f"{D1}/data/pairs.jsonl")]; test = [r for r in rows if r["split"] == "test"]; tid = [r["id"] for r in test]
hum = np.array([r["human"] == "A" for r in test]); longer = np.array([len(r["a"]) > len(r["b"]) for r in test])
J = ["C", "CS", "MF", "ML", "OM", "ON", "Q7", "Q3", "P5", "P3", "G8", "G2"]; API = {"C", "CS", "MF", "ML", "OM", "ON"}
SER = {"C": "Cl", "CS": "Cl", "MF": "Ge", "ML": "Ge", "OM": "GP", "ON": "GP", "Q7": "Qw", "Q3": "Qw", "P5": "Ph", "P3": "Ph", "G8": "Gr", "G2": "Gr"}
def rdl(f):
    o = {}
    if os.path.exists(f):
        for l in open(f): x = json.loads(l); o[x["id"]] = x["label"] == "A"
    return np.array([o.get(i, np.nan) for i in tid], float)
LAB = {t: rdl(f"{D2}/labels2/{t}_0of1.jsonl") for t in J + ["L"] + [t + "b" for t in API if os.path.exists(f"{D2}/labels2/{t}b_0of1.jsonl")]}
V = np.all([np.isfinite(LAB[t]) for t in LAB], 0); cols = np.flatnonzero(V)
EJ = {t: (LAB[t][cols] != hum[cols]).astype(float) for t in LAB}
ST = []
for f in sorted(glob.glob(f"{D2}/out2/*.json")):
    nm_ = os.path.basename(f)[:-5]
    if nm_.startswith("timing"): continue
    b, l, s = nm_.rsplit("_", 2)[0], nm_.rsplit("_", 2)[1], nm_.rsplit("_", 2)[2]
    x = json.load(open(f)); sc = np.array([x["test"][i] for i in tid]); pref = sc[:, 0] > sc[:, 1]
    ST.append(dict(base=b, lab=l, seed=int(s[1:]), pref=pref[cols], err=(pref[cols] != hum[cols]).astype(float), minutes=x.get("minutes"), acc=x["acc_human"], agree=x["agree_labeller"]))
CONS = {}
for x in API:
    w_ = rdl(f"{D2}/labels2/{x}w_test.jsonl")[cols]; o_ = LAB[x][cols]; ok = np.isfinite(w_) & np.isfinite(o_)
    CONS[x] = ok & (w_ == o_)
E = np.array([s["err"] for s in ST]); P = np.array([s["pref"] for s in ST]); BASE = np.array([s["base"] for s in ST]); LABS = np.array([s["lab"] for s in ST])
print(f"{len(ST)} students on {len(cols)} test pairs; by base:", {b: int((BASE == b).sum()) for b in sorted(set(BASE))})
def teach_of(l):                                           # the labelling a student was trained on -> (teacher tag, role)
    if l in J: return l, "own"
    if l.endswith("b") and l[:-1] in API: return l, "own_b"
    if l.startswith("z") and l.endswith("b") and l[1:-1] in API: return l[1:], "placebo_b"
    for p in ("z3", "z2", "z"):
        if l.startswith(p) and l[len(p):] in J: return l[len(p):], "placebo"
    return None, None
def crow(A, b):
    A = A - A.mean(1, keepdims=True); b = b - b.mean(); d = np.sqrt((A * A).sum(1) * (b * b).sum()); return np.where(d > 0, (A @ b) / np.where(d > 0, d, 1), np.nan)
def mean(v):
    v = [x for x in v if x is not None and np.isfinite(x)]; return float(np.mean(v)) if v else np.nan
def stats(ix):
    o = {}; Eb = E[:, ix]; C_ = {t: crow(Eb, EJ[t][ix]) for t in EJ}; Pb = P[:, ix]
    for b in sorted(set(BASE)):
        for x in J:
            mo = (BASE == b) & (LABS == x); oth = [y for y in J if SER[y] != SER[x]]
            mz = (BASE == b) & np.array([teach_of(l) == (x, "placebo") for l in LABS])
            if mo.any():
                o[f"{b}|own|{x}"] = float(C_[x][mo].mean()); o[f"{b}|other|{x}"] = mean([C_[y][mo].mean() for y in oth])
                o[f"{b}|agree|{x}"] = float((Pb[mo] == (LAB[x][cols][ix] == 1)).mean()); o[f"{b}|rule_agree|{x}"] = float(((LAB["L"][cols][ix] == 1) == (LAB[x][cols][ix] == 1)).mean())
            if mz.any(): o[f"{b}|placebo|{x}"] = float(C_[x][mz].mean()); o[f"{b}|placebo_sd|{x}"] = float(C_[x][mz].std(ddof=1)) if mz.sum() > 1 else np.nan
            if x in API:
                mb = (BASE == b) & (LABS == x + "b"); mzb = (BASE == b) & (LABS == "z" + x + "b")
                if mb.any() and x + "b" in C_: o[f"{b}|own_b|{x}"] = float(C_[x + "b"][mb].mean()); o[f"{b}|other_b|{x}"] = mean([C_[y + "b" if (y in API and y + "b" in C_) else y][mb].mean() for y in oth]); o[f"{b}|own_b_vs_stored|{x}"] = float(C_[x][mb].mean())
                if mzb.any() and x + "b" in C_: o[f"{b}|placebo_b|{x}"] = float(C_[x + "b"][mzb].mean())
        for k in ("own", "other", "placebo"):
            o[f"{b}|{k}"] = mean([o.get(f"{b}|{k}|{x}") for x in J])
            for kd, S_ in (("API", API), ("open", set(J) - API)): o[f"{b}|{k}|{kd}"] = mean([o.get(f"{b}|{k}|{x}") for x in J if x in S_])
        o[f"{b}|gap_placebo"] = mean([o.get(f"{b}|own|{x}", np.nan) - o.get(f"{b}|placebo|{x}", np.nan) for x in J]); o[f"{b}|gap_other"] = mean([o.get(f"{b}|own|{x}", np.nan) - o.get(f"{b}|other|{x}", np.nan) for x in J])
        o[f"{b}|n own>placebo"] = float(sum(o.get(f"{b}|own|{x}", np.nan) > o.get(f"{b}|placebo|{x}", np.nan) for x in J)); o[f"{b}|n with both"] = float(sum(np.isfinite(o.get(f"{b}|own|{x}", np.nan)) and np.isfinite(o.get(f"{b}|placebo|{x}", np.nan)) for x in J))
        o[f"{b}|gap_other|API"] = mean([o.get(f"{b}|own|{x}", np.nan) - o.get(f"{b}|other|{x}", np.nan) for x in API])
        o[f"{b}|gap_other_b|API"] = mean([o.get(f"{b}|own_b|{x}", np.nan) - o.get(f"{b}|other_b|{x}", np.nan) for x in API])
        o[f"{b}|n agree>rule"] = float(sum(o.get(f"{b}|agree|{x}", np.nan) > o.get(f"{b}|rule_agree|{x}", np.nan) for x in J))
        # students of different judges on this base: their pair correlation against the teachers'
        xs = [x for x in J if ((BASE == b) & (LABS == x)).any()]
        if len(xs) >= 4:
            tp, sp = [], []
            for x, y in itertools.combinations(xs, 2):
                ex = Eb[(BASE == b) & (LABS == x)]; ey = Eb[(BASE == b) & (LABS == y)]
                sp.append(float(np.mean([np.corrcoef(u, v)[0, 1] for u in ex for v in ey]))); tp.append(float(np.corrcoef(EJ[x][ix], EJ[y][ix])[0, 1]))
            tp, sp = np.array(tp), np.array(sp); fm = np.isfinite(tp) & np.isfinite(sp); tp, sp = tp[fm], sp[fm]; sl, ic = np.polyfit(tp, sp, 1); o[f"{b}|pairs|slope"] = float(sl); o[f"{b}|pairs|intercept"] = float(ic); o[f"{b}|pairs|r"] = float(np.corrcoef(tp, sp)[0, 1])
            o[f"{b}|pairs|students"] = float(sp.mean()); o[f"{b}|pairs|teachers"] = float(tp.mean()); o[f"{b}|pairs|n"] = float(len(sp)); o[f"{b}|pairs|n above"] = float((sp > tp).sum())
    # X4, secondary: only the test pairs on which an API teacher prefers the same response in both orders (its order-free judgments)
    for b in sorted(set(BASE)):
        for x in API:
            if x not in CONS: continue
            keep = CONS[x][ix]; mb = (BASE == b) & (LABS == x + "b"); ms = (BASE == b) & (LABS == x)
            if keep.sum() < 100: continue
            Ek = Eb[:, keep]; oth = [y for y in J if SER[y] != SER[x]]
            for tag, m in (("b", mb), ("stored", ms)):
                if m.any():
                    o[f"{b}|cons_own_{tag}|{x}"] = float(crow(Ek[m], EJ[x][ix][keep]).mean()); o[f"{b}|cons_other_{tag}|{x}"] = mean([crow(Ek[m], EJ[y][ix][keep]).mean() for y in oth])
        for tag in ("b", "stored"):
            o[f"{b}|cons_gap_{tag}|API"] = mean([o.get(f"{b}|cons_own_{tag}|{x}", np.nan) - o.get(f"{b}|cons_other_{tag}|{x}", np.nan) for x in API])
    # two teachers: label and base, pairs of students trained on real judges
    real = [k for k in range(len(ST)) if LABS[k] in J]; cell = {}
    for a, c in itertools.combinations(real, 2):
        key = ("same label" if LABS[a] == LABS[c] else "other label", "same base" if BASE[a] == BASE[c] else f"{min(BASE[a], BASE[c])}-{max(BASE[a], BASE[c])}")
        cell.setdefault(key, []).append(float(np.corrcoef(Eb[a], Eb[c])[0, 1]))
    for k, v in cell.items(): o[f"2x2|{k[0]}|{k[1]}"] = float(np.mean(v)); o[f"2x2n|{k[0]}|{k[1]}"] = float(len(v))
    return o
full = np.arange(len(cols)); O = stats(full)
rng = np.random.default_rng(20261124); BS = [stats(rng.integers(0, len(cols), len(cols))) for _ in range(NB)]
CI = {k: [float(np.nanquantile([b_[k] for b_ in BS if k in b_], 0.025)), float(np.nanquantile([b_[k] for b_ in BS if k in b_], 0.975))] for k in O if isinstance(O[k], float) and not k.startswith("2x2n")}
from scipy import stats as sps
TI = {}
for b in sorted(set(BASE)):
    for nm2, (u, v) in (("gap_placebo", ("own", "placebo")), ("gap_other", ("own", "other"))):
        d = np.array([O.get(f"{b}|{u}|{x}", np.nan) - O.get(f"{b}|{v}|{x}", np.nan) for x in J]); d = d[np.isfinite(d)]
        if len(d) >= 3: m_ = d.mean(); se = d.std(ddof=1) / np.sqrt(len(d)); t_ = sps.t.ppf(0.975, len(d) - 1); TI[f"{b}|{nm2}"] = [float(m_ - t_ * se), float(m_ + t_ * se), int(len(d))]
json.dump(dict(est=O, ci=CI, t_across_judges=TI, n_students=len(ST), n_pairs=int(len(cols)), NB=NB), open(f"{OUTD}/w3_an.json", "w"), indent=1)
def show(k): return f"{O[k]:.3f} [{CI[k][0]:.3f}, {CI[k][1]:.3f}]" if k in CI else (f"{O[k]:.3f}" if k in O else "-")
for b in sorted(set(BASE)):
    print(f"base {b}: own {show(b + '|own')}, other {show(b + '|other')}, placebo {show(b + '|placebo')}, gap own-placebo {show(b + '|gap_placebo')} (across judges {TI.get(b + '|gap_placebo')}), own>placebo {O.get(b + '|n own>placebo')}/{O.get(b + '|n with both')}")
    print(f"        API own {show(b + '|own|API')}, other {show(b + '|other|API')}; open own {show(b + '|own|open')}, other {show(b + '|other|open')}; API gap own-other {show(b + '|gap_other|API')}; with both-order labels {show(b + '|gap_other_b|API')}")
    if f"{b}|pairs|slope" in O: print(f"        pairs of students vs teachers: {O[b + '|pairs|intercept']:.3f} + {O[b + '|pairs|slope']:.3f} x teachers, r = {O[b + '|pairs|r']:.3f}; students {O[b + '|pairs|students']:.3f}, teachers {O[b + '|pairs|teachers']:.3f}, above {O[b + '|pairs|n above']:.0f}/{O[b + '|pairs|n']:.0f}")
for b in sorted(set(BASE)): print(f"base {b}: API gap own-other on order-consistent test pairs: stored-order students {show(b + '|cons_gap_stored|API')}, order-averaged students {show(b + '|cons_gap_b|API')}")
print("two teachers:", {k[4:]: round(v, 3) for k, v in O.items() if k.startswith("2x2|")})
