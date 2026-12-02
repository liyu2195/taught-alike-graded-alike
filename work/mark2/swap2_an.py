"""(2026-11-23) The labeller-swap experiment, second wave: twelve judges in six series pairs fixed in advance.
Judges (tags): C, CS = Claude Haiku 5.5, Sonnet 5.5; Q7, Q3 = Qwen2.5-7B, 3B; P5, P3 = Phi-3.5-mini, Phi-3-mini-4k; G8, G2 = Granite-3.1-8B, 2B;
MF, ML = Gemini 3.6 Flash (requested as gemini-3.5-flash), Gemini 3.5 Flash-Lite; OM, ON = GPT-5.4 mini, nano. Open judges: labels debiased over the two presentation orders; API judges:
stored order. L = 'the longer response wins'; H = human vote; z<tag> = the judge's length-matched placebo.
Students: reward models trained on one labelling each; base T = SmolLM2-1.7B with LoRA (2 seeds per judge, 1 per placebo, H 2, L 1),
base S = SmolLM2-360M in full (1 seed per judge; C, H, L from the first wave). Test: the held-out pairs that carry every judge's label;
error = preference differs from the human vote. Kinship of (student, judge): own = its teacher; related = the other judge of the
teacher's series; unrelated = a judge of another series. Intervals: 1,000 resamples that redraw the seeds within every (base, labelling)
cell and the test pairs; also t-intervals across judges or series, and exact tests over all ways to pair the judges.
usage: python3 -I swap2_an.py [resamples]   (reads out2/*.json, labels2/, ../mark/out; writes swap2_an.json)"""
import os as _os
_R = _os.path.dirname(_os.path.abspath(__file__))
while not _os.path.exists(_os.path.join(_R, ".repo_root")) and _os.path.dirname(_R) != _R: _R = _os.path.dirname(_R)
import sys, json, glob, os, itertools, numpy as np, pandas as pd
from scipy import stats as sps
D = (_R + "/work/mark2"); D1 = (_R + "/work/mark"); NB = int(sys.argv[1]) if len(sys.argv) > 1 else 1000
rows = [json.loads(l) for l in open(f"{D1}/data/pairs.jsonl")]; test = [r for r in rows if r["split"] == "test"]; tid = [r["id"] for r in test]; hum = np.array([r["human"] == "A" for r in test])
longer = np.array([len(r["a"]) > len(r["b"]) for r in test]); lentie = np.array([len(r["a"]) == len(r["b"]) for r in test])
TEACH = ["C", "CS", "Q7", "Q3", "P5", "P3", "G8", "G2", "MF", "ML", "OM", "ON"]
SER = {"C": "Claude", "CS": "Claude", "Q7": "Qwen", "Q3": "Qwen", "P5": "Phi", "P3": "Phi", "G8": "Granite", "G2": "Granite", "MF": "Gemini", "ML": "Gemini", "OM": "GPT", "ON": "GPT"}
KIND = {"C": "API", "CS": "API", "MF": "API", "ML": "API", "OM": "API", "ON": "API", "Q7": "open", "Q3": "open", "P5": "open", "P3": "open", "G8": "open", "G2": "open"}      # served through an API / open weights run by us
NAME = {"C": "Claude Haiku 5.5", "CS": "Claude Sonnet 5.5", "Q7": "Qwen2.5-7B", "Q3": "Qwen2.5-3B", "P5": "Phi-3.5-mini", "P3": "Phi-3-mini", "G8": "Granite-3.1-8B", "G2": "Granite-3.1-2B", "MF": "Gemini 3.6 Flash", "ML": "Gemini 3.5 Flash-Lite", "OM": "GPT-5.4 mini", "ON": "GPT-5.4 nano"}
def rdf(f):
    o = {}
    if os.path.exists(f):
        for l in open(f): x = json.loads(l); o[x["id"]] = x["label"] == "A"
    return np.array([o.get(i, np.nan) for i in tid], float)
LAB = {t: rdf(f"{D}/labels2/{t}_0of1.jsonl") for t in TEACH + ["L"] + ["z" + t for t in TEACH]}
JN = [t for t in TEACH if np.isfinite(LAB[t]).mean() > 0.95]; SIB = {x: next((y for y in JN if y != x and SER[y] == SER[x]), None) for x in JN}
V = np.all([np.isfinite(LAB[k]) for k in JN + ["L"]], 0); cols0 = np.flatnonzero(V); EJ = {k: (LAB[k] != hum).astype(float) for k in LAB}
RM = []
def add(f, wave, base=None, lab=None):
    x = json.load(open(f)); b, l, s = os.path.basename(f)[:-5].split("_"); sc = np.array([x["test"][i] for i in tid]); pref = sc[:, 0] > sc[:, 1]
    RM.append(dict(base=base or b, lab=lab or l, seed=int(s[1:]), wave=wave, pref=pref, err=(pref != hum).astype(float), acc=float(x["acc_human"]), agree=float(x["agree_labeller"]), rb2=float(x["rb2_acc"]), minutes=x.get("minutes")))
W2 = set(json.load(open(f"{D}/wave2_students.json")))   # the second wave's students (listed in swap2_an.json); later waves added files to out2/
for f in sorted(glob.glob(f"{D}/out2/*.json")):
    if os.path.basename(f) in W2: add(f, 2)
for f in sorted(glob.glob(f"{D1}/out/S_[CHL]_s*.json")): add(f, 1)                              # the 360M students of the first wave whose labels are unchanged
W1 = []                                                                                       # first-wave students trained on single-order labels of Qwen2.5-7B (Q) and Phi-3.5-mini (P)
for f in sorted(glob.glob(f"{D1}/out/[SB]_[QP]_s*.json")):
    x = json.load(open(f)); b, l, s = os.path.basename(f)[:-5].split("_"); sc = np.array([x["test"][i] for i in tid]); W1.append(dict(base=b, lab=l, pref=sc[:, 0] > sc[:, 1]))
K = len(RM); ER = np.array([r["err"] for r in RM]); PR = np.array([r["pref"] for r in RM]); bases = np.array([r["base"] for r in RM]); labs = np.array([r["lab"] for r in RM]); cellid = np.array([f"{b}|{l}" for b, l in zip(bases, labs)])
cnt = {c: int((cellid == c).sum()) for c in sorted(set(cellid))}; print(f"{K} reward models; judges with test labels: {JN}; test pairs with every label: {len(cols0)}"); print("   cells:", cnt)
OUT = {"n_rm": K, "n_wave2": int(sum(r["wave"] == 2 for r in RM)), "n_T": int((bases == "T").sum()), "n_S": int((bases == "S").sum()), "n_S_wave2": int(sum(r["wave"] == 2 and r["base"] == "S" for r in RM)), "valid_pairs": int(len(cols0)), "counts": cnt, "judges_present": JN, "names": NAME, "series": SER}
def crow(A, b):
    A = A - A.mean(1, keepdims=True); b = b - b.mean(); d = np.sqrt((A * A).sum(1) * (b * b).sum()); return np.where(d > 0, (A @ b) / np.where(d > 0, d, 1), np.nan)
def wm(v, w): return float(np.sum(v * w) / w.sum()) if (len(v) and w.sum() > 0) else np.nan
def nm(v):
    v = [x for x in v if x is not None and np.isfinite(x)]; return float(np.mean(v)) if v else np.nan
def stats(cols, w, full=True):
    o = {}; E = ER[:, cols]; Pc = PR[:, cols]; hc = hum[cols]; C_ = {y: crow(E, EJ[y][cols]) for y in JN + ["L"]}; LB = {y: LAB[y][cols] == 1 for y in JN + ["L"]}
    sel = lambda b, l: (bases == b) & (labs == l) & (w > 0)
    for b in ("T", "S"):
        for x in JN:
            m = sel(b, x); mz = sel(b, "z" + x); oth = [y for y in JN if SER[y] != SER[x]]; s = SIB[x]; sk = [y for y in oth if KIND[y] == KIND[x]]; okd = [y for y in oth if KIND[y] != KIND[x]]
            if m.any(): o[f"{b}|samekind|{x}"] = nm([wm(C_[y][m], w[m]) for y in sk]); o[f"{b}|otherkind|{x}"] = nm([wm(C_[y][m], w[m]) for y in okd])
            if mz.any(): o[f"{b}|zsamekind|{x}"] = nm([wm(C_[y][mz], w[mz]) for y in sk]); o[f"{b}|zotherkind|{x}"] = nm([wm(C_[y][mz], w[mz]) for y in okd])
            if m.any():
                o[f"{b}|own|{x}"] = wm(C_[x][m], w[m]); o[f"{b}|unrel|{x}"] = nm([wm(C_[y][m], w[m]) for y in oth]); o[f"{b}|rel|{x}"] = wm(C_[s][m], w[m]) if s else np.nan
                o[f"{b}|rule|{x}"] = wm(C_["L"][m], w[m]); o[f"{b}|acc|{x}"] = wm(1 - E[m].mean(1), w[m]); o[f"{b}|agree|{x}"] = wm((Pc[m] == LB[x]).mean(1), w[m]); o[f"{b}|longer|{x}"] = wm((Pc[m] == longer[cols]).mean(1), w[m])
                for y in JN: o[f"{b}|M|{x}|{y}"] = wm(C_[y][m], w[m])
            if mz.any():
                o[f"{b}|zown|{x}"] = wm(C_[x][mz], w[mz]); o[f"{b}|zunrel|{x}"] = nm([wm(C_[y][mz], w[mz]) for y in oth]); o[f"{b}|zrel|{x}"] = wm(C_[s][mz], w[mz]) if s else np.nan
                o[f"{b}|zacc|{x}"] = wm(1 - E[mz].mean(1), w[mz]); o[f"{b}|zlonger|{x}"] = wm((Pc[mz] == longer[cols]).mean(1), w[mz]); o[f"{b}|zflips|{x}"] = wm(crow(E[mz], EJ["z" + x][cols]), w[mz])
            g = lambda k: o.get(f"{b}|{k}|{x}", np.nan)
            o[f"{b}|own-unrel|{x}"] = g("own") - g("unrel"); o[f"{b}|rel-unrel|{x}"] = g("rel") - g("unrel"); o[f"{b}|own-rel|{x}"] = g("own") - g("rel")
            o[f"{b}|own-zown|{x}"] = g("own") - g("zown"); o[f"{b}|rel-zrel|{x}"] = g("rel") - g("zrel"); o[f"{b}|unrel-zunrel|{x}"] = g("unrel") - g("zunrel")
            o[f"{b}|rel-samekind|{x}"] = g("rel") - g("samekind"); o[f"{b}|samekind-otherkind|{x}"] = g("samekind") - g("otherkind"); o[f"{b}|own-samekind|{x}"] = g("own") - g("samekind"); o[f"{b}|samekind-zsamekind|{x}"] = g("samekind") - g("zsamekind"); o[f"{b}|otherkind-zotherkind|{x}"] = g("otherkind") - g("zotherkind")
        for k in ("own", "rel", "unrel", "zown", "zrel", "zunrel", "own-unrel", "rel-unrel", "own-rel", "own-zown", "rel-zrel", "unrel-zunrel", "acc", "agree", "longer", "zacc", "rule", "zlonger",
                  "samekind", "otherkind", "zsamekind", "zotherkind", "rel-samekind", "samekind-otherkind", "own-samekind", "samekind-zsamekind", "otherkind-zotherkind"):
            o[f"{b}|{k}"] = nm([o.get(f"{b}|{k}|{x}") for x in JN])
        for kd in ("API", "open"):
            for k in ("own", "rel", "unrel", "own-unrel", "rel-unrel", "samekind", "otherkind", "zown", "zrel", "zsamekind", "zotherkind", "rel-samekind", "own-zown", "longer", "zlonger", "agree", "acc"): o[f"{b}|{k}|kind {kd}"] = nm([o.get(f"{b}|{k}|{x}") for x in JN if KIND[x] == kd])
        o[f"{b}|n rel>samekind"] = float(sum(o[f"{b}|rel-samekind|{x}"] > 0 for x in JN if np.isfinite(o[f"{b}|rel-samekind|{x}"])))
        o[f"{b}|n own>unrel"] = float(sum(o[f"{b}|own-unrel|{x}"] > 0 for x in JN if np.isfinite(o[f"{b}|own-unrel|{x}"]))); o[f"{b}|n rel>unrel"] = float(sum(o[f"{b}|rel-unrel|{x}"] > 0 for x in JN if np.isfinite(o[f"{b}|rel-unrel|{x}"])))
        for s_ in sorted(set(SER[x] for x in JN)):
            for k in ("own-unrel", "rel-unrel", "own-zown", "rel-zrel", "rel-samekind"): o[f"{b}|{k}|series {s_}"] = nm([o.get(f"{b}|{k}|{x}") for x in JN if SER[x] == s_])
        for l in ("H", "L"):
            m = sel(b, l)
            if m.any():
                o[f"{b}|acc|{l}"] = wm(1 - E[m].mean(1), w[m]); o[f"{b}|longer|{l}"] = wm((Pc[m] == longer[cols]).mean(1), w[m]); o[f"{b}|judges|{l}"] = nm([wm(C_[y][m], w[m]) for y in JN]); o[f"{b}|rule|{l}"] = wm(C_["L"][m], w[m])
                for y in JN: o[f"{b}|M|{l}|{y}"] = wm(C_[y][m], w[m])
        o[f"{b}|H - rule"] = o.get(f"{b}|acc|H", np.nan) - float(np.mean(LB["L"] == hc))
    # size: the larger student against the smaller one, same teacher
    both = [x for x in JN if np.isfinite(o.get(f"T|own|{x}", np.nan)) and np.isfinite(o.get(f"S|own|{x}", np.nan))]
    for x in both: o[f"size|agree|{x}"] = o[f"T|agree|{x}"] - o[f"S|agree|{x}"]; o[f"size|own|{x}"] = o[f"T|own|{x}"] - o[f"S|own|{x}"]; o[f"size|acc|{x}"] = o[f"T|acc|{x}"] - o[f"S|acc|{x}"]
    for k in ("agree", "own", "acc"): o[f"size|{k}"] = nm([o[f"size|{k}|{x}"] for x in both]); o[f"size|n {k}>0"] = float(sum(o[f"size|{k}|{x}"] > 0 for x in both))
    for i_, a_ in enumerate(JN):
        for c_ in JN[i_ + 1:]: o[f"JC|{a_}|{c_}"] = float(np.corrcoef(EJ[a_][cols], EJ[c_][cols])[0, 1])
    # transmission, cell by cell: the students' error correlation with a third judge against their teacher's with that judge
    rowsT = [x for x in JN if np.isfinite(o.get(f"T|own|{x}", np.nan))]; jc = lambda a_, c_: o.get(f"JC|{a_}|{c_}", o.get(f"JC|{c_}|{a_}"))
    cellsT = [(x, y) for x in rowsT for y in JN if y != x]
    if len(rowsT) >= 3:
        Xc = np.array([jc(x, y) for x, y in cellsT]); Yc = np.array([o[f"T|M|{x}|{y}"] for x, y in cellsT]); samek = np.array([KIND[x] == KIND[y] for x, y in cellsT])
        o["cells|r"] = float(np.corrcoef(Xc, Yc)[0, 1]); o["cells|slope"] = float(np.polyfit(Xc, Yc, 1)[0])
        if samek.sum() > 3: o["cells|r same kind"] = float(np.corrcoef(Xc[samek], Yc[samek])[0, 1])
        if (~samek).sum() > 3: o["cells|r other kind"] = float(np.corrcoef(Xc[~samek], Yc[~samek])[0, 1])
        # with a constant for every group of students (row) and every judge (column): does the teacher's SPECIFIC closeness to a judge pass on?
        ri = {x: i for i, x in enumerate(rowsT)}; ci_ = {y: i for i, y in enumerate(JN)}; Dm = np.zeros((len(cellsT), len(rowsT) + len(JN) + 1))
        for k_, (x, y) in enumerate(cellsT): Dm[k_, ri[x]] = 1; Dm[k_, len(rowsT) + ci_[y]] = 1
        Dm[:, -1] = Xc; beta = np.linalg.lstsq(Dm, Yc, rcond=None)[0]; o["cells|beta two-way"] = float(beta[-1])
        # the path rule (ii) in its own terms: covariances, one constant per judge (what every student owes to its base, its seed and the root), one slope h
        cv = lambda u, v_: float(np.mean(u * v_) - u.mean() * v_.mean()); Ej = {y: EJ[y][cols] for y in JN}
        Xv = np.array([cv(Ej[x], Ej[y]) for x, y in cellsT]); Yv = np.array([wm(np.array([cv(E[k_], Ej[y]) for k_ in np.flatnonzero(sel("T", x))]), w[np.flatnonzero(sel("T", x))]) for x, y in cellsT])
        Dj = np.zeros((len(cellsT), len(JN) + 1))
        for k_, (x, y) in enumerate(cellsT): Dj[k_, ci_[y]] = 1
        Dj[:, -1] = Xv; bj = np.linalg.lstsq(Dj, Yv, rcond=None)[0]; fit = Dj @ bj; o["path|h"] = float(bj[-1])
        yc = Yv - np.array([np.mean([Yv[i] for i, (x2, y2) in enumerate(cellsT) if y2 == y]) for x, y in cellsT]); xc = Xv - np.array([np.mean([Xv[i] for i, (x2, y2) in enumerate(cellsT) if y2 == y]) for x, y in cellsT])
        o["path|r within judge"] = float(np.corrcoef(xc, yc)[0, 1]); o["path|R2"] = float(1 - np.sum((Yv - fit) ** 2) / np.sum((Yv - Yv.mean()) ** 2))
        for kd in ("API", "open"):
            mk = np.array([KIND[x] == kd for x, y in cellsT])
            if mk.sum() > len(JN) + 3: bk = np.linalg.lstsq(Dj[mk], Yv[mk], rcond=None)[0]; o[f"path|h|teachers {kd}"] = float(bk[-1])
        # the student's covariance with its OWN teacher against what the rule fitted on third judges gives if all of the teacher's error variance were passed on at rate h:
        # pi = (Cov(student, teacher) - c_teacher) / (h Var(teacher)), the share of the teacher's error variance that behaves like a tendency (passed on) and not like noise
        for x in rowsT:
            mx = np.flatnonzero(sel("T", x)); own = wm(np.array([cv(E[k_], Ej[x]) for k_ in mx]), w[mx]); vx = cv(Ej[x], Ej[x]); cx = float(bj[ci_[x]])
            o[f"path|own obs|{x}"] = own; o[f"path|own full|{x}"] = cx + float(bj[-1]) * vx; o[f"path|pi|{x}"] = (own - cx) / (float(bj[-1]) * vx) if bj[-1] > 0 else np.nan; o[f"path|c|{x}"] = cx
        o["path|pi"] = nm([o[f"path|pi|{x}"] for x in rowsT]); o["path|own obs"] = nm([o[f"path|own obs|{x}"] for x in rowsT]); o["path|own full"] = nm([o[f"path|own full|{x}"] for x in rowsT])
        for kd in ("API", "open"): o[f"path|pi|kind {kd}"] = nm([o[f"path|pi|{x}"] for x in rowsT if KIND[x] == kd])
    if not full: return o
    # references (base T): a judge used as the answer key for the students of x; q = share of the judge's errors that the students repeat
    b = "T"; gains = {"own": [], "rel": [], "unrel": []}; qs = {"own": [], "rel": [], "unrel": []}; ind = []
    for x in JN:
        m = np.flatnonzero(sel(b, x))
        if not len(m): continue
        ah = wm(1 - E[m].mean(1), w[m]); gu, qu = [], []; gk = {"samekind": [], "otherkind": []}; qk_ = {"samekind": [], "otherkind": []}
        for y in JN:
            a_y = wm((Pc[m] == LB[y]).mean(1), w[m]); ey = EJ[y][cols] == 1; q = wm(E[m][:, ey].mean(1), w[m]); gain = a_y - ah
            kin = "own" if y == x else "rel" if y == SIB[x] else "unrel"
            if kin == "unrel": gu.append(gain); qu.append(q); kk = "samekind" if KIND[y] == KIND[x] else "otherkind"; gk[kk].append(gain); qk_[kk].append(q)
            else: gains[kin].append(gain); qs[kin].append(q); o[f"gain|{kin}|{x}"] = gain; o[f"q|{kin}|{x}"] = q
            ind.append(-EJ[y][cols].mean() * (1 - 2 * (1 - ah)))
        gains["unrel"].append(nm(gu)); qs["unrel"].append(nm(qu)); o[f"gain|unrel|{x}"] = nm(gu); o[f"q|unrel|{x}"] = nm(qu)
        for kk in gk: o[f"gain|{kk}|{x}"] = nm(gk[kk]); o[f"q|{kk}|{x}"] = nm(qk_[kk])
    for kin in gains: o[f"gain|{kin}"] = nm(gains[kin]); o[f"q|{kin}"] = nm(qs[kin])
    for kk in ("samekind", "otherkind"): o[f"gain|{kk}"] = nm([o.get(f"gain|{kk}|{x}") for x in JN]); o[f"q|{kk}"] = nm([o.get(f"q|{kk}|{x}") for x in JN])
    for kd in ("API", "open"):
        for kin in ("own", "rel", "samekind", "otherkind"): o[f"gain|{kin}|kind {kd}"] = nm([o.get(f"gain|{kin}|{x}") for x in JN if KIND[x] == kd])
    o["gain|independent"] = nm(ind); o["gain|own-rel"] = o["gain|own"] - o["gain|rel"]; o["gain|rel-unrel"] = o["gain|rel"] - o["gain|unrel"]; o["gain|n own>0"] = float(sum(o.get(f"gain|own|{x}", -1) > 0 for x in JN))
    mH = np.flatnonzero(sel(b, "H"))
    if len(mH): o["q|human-trained"] = nm([wm(E[mH][:, EJ[y][cols] == 1].mean(1), w[mH]) for y in JN]); o["gain|human-trained"] = nm([wm((Pc[mH] == LB[y]).mean(1), w[mH]) - wm(1 - E[mH].mean(1), w[mH]) for y in JN])
    o["q|placebo"] = nm([wm(E[np.flatnonzero(sel(b, "z" + x))][:, EJ[x][cols] == 1].mean(1), w[np.flatnonzero(sel(b, "z" + x))]) for x in JN if sel(b, "z" + x).any()])
    # leaderboards: every judge as the reference for the groups of students (one group per teacher, and the human-trained group)
    groups = [x for x in JN if sel(b, x).any()] + (["H"] if len(mH) else []); ro, rs = [], []
    for y in JN + ["human"]:
        ref = hc if y == "human" else LB[y]; sc = {g: wm((Pc[np.flatnonzero(sel(b, g))] == ref).mean(1), w[np.flatnonzero(sel(b, g))]) for g in groups}
        order = sorted(groups, key=lambda g: -sc[g]); own_g = "H" if y == "human" else y
        if own_g in groups:
            o[f"crown rank|{y}"] = float(order.index(own_g) + 1); o[f"crown margin|{y}"] = sc[own_g] - max(v for g, v in sc.items() if g != own_g)
            if y != "human": ro.append(order.index(own_g) + 1)
        if y != "human" and SIB.get(y) in groups: o[f"crown rank sib|{y}"] = float(order.index(SIB[y]) + 1); rs.append(order.index(SIB[y]) + 1)
        if y != "human" and "H" in groups: o[f"crown rank H|{y}"] = float(order.index("H") + 1)
        for g in groups: o[f"board|{g}|{y}"] = sc[g]
    o["crown|n own first"] = float(sum(r == 1 for r in ro)); o["crown|n judges"] = float(len(ro)); o["crown|mean rank sib"] = nm(rs); o["crown|n sib in top 2"] = float(sum(r <= 2 for r in rs)); o["crown|mean rank H"] = nm([o.get(f"crown rank H|{y}") for y in JN])
    # two students by what they share (base T; distinct models)
    mT = np.flatnonzero((bases == "T") & (w > 0)); R = np.corrcoef(E[mT]); ii, jj = np.triu_indices(len(mT), 1); ww = w[mT][ii] * w[mT][jj]; la, lb = labs[mT][ii], labs[mT][jj]; rr = R[ii, jj]
    isj = np.isin(la, JN) & np.isin(lb, JN); same = isj & (la == lb); sib = isj & (la != lb) & np.array([SER.get(a) == SER.get(c) for a, c in zip(la, lb)]); unr = isj & ~same & ~sib
    plc = np.array([(a == "z" + c) or (c == "z" + a) for a, c in zip(la, lb)])
    for nmk, m in (("same teacher", same), ("sibling teachers", sib), ("unrelated teachers", unr), ("teacher and its placebo", plc)): o[f"pairs|{nmk}"] = wm(rr[m], ww[m]) if m.any() else np.nan
    o["pairs|same - unrelated"] = o["pairs|same teacher"] - o["pairs|unrelated teachers"]; o["pairs|sibling - unrelated"] = o["pairs|sibling teachers"] - o["pairs|unrelated teachers"]
    # students of two teachers against the two teachers themselves: are the students more alike than their teachers?
    cls_ss = {"related": [], "same kind": [], "other kind": []}; cls_jc = {"related": [], "same kind": [], "other kind": []}; more = []
    for i_, x in enumerate(rowsT):
        for y in rowsT[i_ + 1:]:
            mm = isj & (((la == x) & (lb == y)) | ((la == y) & (lb == x)))
            if not mm.any(): continue
            ss = wm(rr[mm], ww[mm]); jv = jc(x, y); c = "related" if SER[x] == SER[y] else "same kind" if KIND[x] == KIND[y] else "other kind"; o[f"SS|{x}|{y}"] = ss; cls_ss[c].append(ss); cls_jc[c].append(jv); more.append(ss > jv)
    for c in cls_ss: o[f"SS|{c}"] = nm(cls_ss[c]); o[f"JJ|{c}"] = nm(cls_jc[c]); o[f"SS-JJ|{c}"] = o[f"SS|{c}"] - o[f"JJ|{c}"]
    o["SS>JJ n"] = float(sum(more)); o["SS>JJ of"] = float(len(more))
    return o
pt = stats(cols0, np.ones(K)); rng = np.random.default_rng(7); cells = sorted(set(cellid)); B = []
for b in range(NB):
    w = np.zeros(K)
    for c in cells: idx = np.flatnonzero(cellid == c); np.add.at(w, rng.choice(idx, len(idx)), 1)
    B.append(stats(rng.choice(cols0, len(cols0)), w))
Bd = pd.DataFrame(B); OUT["stats"] = {k: ([float(pt[k]), float(Bd[k].quantile(0.025)), float(Bd[k].quantile(0.975))] if np.isfinite(pt[k]) else None) for k in pt}
f = lambda k, d=3: (f"{pt[k]:+.{d}f} [{Bd[k].quantile(0.025):+.{d}f}, {Bd[k].quantile(0.975):+.{d}f}]" if np.isfinite(pt.get(k, np.nan)) else "n/a")
def tint(v):                                               # mean and t-interval across units (judges or series)
    v = np.array([x for x in v if np.isfinite(x)]); n = len(v)
    if n < 2: return None
    h = sps.t.ppf(0.975, n - 1) * v.std(ddof=1) / np.sqrt(n); return [float(v.mean()), float(v.mean() - h), float(v.mean() + h), int(n), float(sps.ttest_1samp(v, 0).pvalue), int((v > 0).sum())]
OUT["across"] = {}
for b in ("T", "S"):
    for k in ("own-unrel", "rel-unrel", "own-zown", "rel-zrel", "own-rel"):
        OUT["across"][f"{b}|{k}|judges"] = tint([pt.get(f"{b}|{k}|{x}", np.nan) for x in JN]); OUT["across"][f"{b}|{k}|series"] = tint([pt.get(f"{b}|{k}|series {s}", np.nan) for s in sorted(set(SER[x] for x in JN))])
for k in ("gain|own", "gain|rel", "gain|unrel"): OUT["across"][k + "|judges"] = tint([pt.get(f"{k}|{x}", np.nan) for x in JN])
print("\n1. judges"); E0 = {y: EJ[y][cols0] for y in JN + ["L"]}; JC = pd.DataFrame([[float(np.corrcoef(E0[a], E0[b])[0, 1]) for b in JN + ["L"]] for a in JN + ["L"]], index=JN + ["L"], columns=JN + ["L"])
OUT["judges"] = {y: dict(acc=float(1 - E0[y].mean()), longer=float(np.mean((LAB[y][cols0] == 1)[~lentie[cols0]] == longer[cols0][~lentie[cols0]])), picks_first=float(np.mean(LAB[y][cols0])),
                         sib=(float(JC.loc[y, SIB[y]]) if SIB.get(y) else None), cross=float(np.mean([JC.loc[y, z] for z in JN if SER[z] != SER[y]])) if y in JN else None, rule=float(JC.loc[y, "L"])) for y in JN + ["L"]}
OUT["judge_corr"] = {a: {b: float(JC.loc[a, b]) for b in JN + ["L"]} for a in JN + ["L"]}; OUT["human_longer"] = float(np.mean(hum[cols0][~lentie[cols0]] == longer[cols0][~lentie[cols0]]))
for y in JN: print(f"   {y:3s} {NAME[y]:22s} accuracy {OUT['judges'][y]['acc']:.3f}  prefers longer {OUT['judges'][y]['longer']:.3f}  error correlation: sibling {OUT['judges'][y]['sib'] if OUT['judges'][y]['sib'] is None else round(OUT['judges'][y]['sib'], 3)}, other series {OUT['judges'][y]['cross']:.3f}, rule {OUT['judges'][y]['rule']:.3f}")
def matchings(xs):                                         # every way to split the judges into pairs
    if not xs: yield []; return
    a = xs[0]
    for i in range(1, len(xs)):
        for rest in matchings(xs[1:i] + xs[i + 1:]): yield [(a, xs[i])] + rest
paired = [x for x in JN if SIB.get(x)]; true_pairs = sorted({tuple(sorted((x, SIB[x]))) for x in paired})
def exact(score):                                          # exact test: the true pairing's mean score among all pairings of the paired judges
    obs = np.mean([score(a, b) for a, b in true_pairs]); allv = [np.mean([score(a, b) for a, b in mt]) for mt in matchings(sorted(paired))]
    allv = np.array(allv); hc, he = np.histogram(allv, bins=40)
    return dict(observed=float(obs), n_pairings=len(allv), n_at_least=int(np.sum(allv >= obs - 1e-12)), p=float(np.mean(allv >= obs - 1e-12)), null_mean=float(np.mean(allv)), null_max=float(allv.max()), null_q975=float(np.quantile(allv, 0.975)), hist=[hc.tolist(), he.tolist()])
if len(true_pairs) >= 2:
    OUT["exact"] = {"judges": exact(lambda a, b: JC.loc[a, b])}
    for b in ("T", "S"):
        Mx = {(x, y): pt.get(f"{b}|M|{x}|{y}", np.nan) for x in paired for y in paired}
        if all(np.isfinite(Mx[(x, SIB[x])]) for x in paired): OUT["exact"][f"students {b}"] = exact(lambda a, c: 0.5 * (Mx[(a, c)] + Mx[(c, a)]))
    print("   exact tests over all pairings:", {k: (round(v["observed"], 3), round(v["null_mean"], 3), v["n_pairings"], v["n_at_least"], round(v["p"], 5)) for k, v in OUT["exact"].items()})
OUT["k1"] = {s: dict(pair=list(p_), sib=float(JC.loc[p_[0], p_[1]]), cross=float(np.mean([JC.loc[a, z] for a in p_ for z in JN if SER[z] != SER[a]]))) for p_ in true_pairs for s in [SER[p_[0]]]}
print("   same-series pairs: " + "; ".join(f"{s} {v['sib']:.3f} vs {v['cross']:.3f}" for s, v in OUT["k1"].items()))
print("\n2. students' error correlation with judges, by kinship (base T)")
for x in JN:
    if np.isfinite(pt.get(f"T|own|{x}", np.nan)): print(f"   {x:3s} own {pt['T|own|' + x]:.3f}  related {pt.get('T|rel|' + x, np.nan):.3f}  unrelated {pt['T|unrel|' + x]:.3f} | placebo students: {pt.get('T|zown|' + x, np.nan):.3f} {pt.get('T|zrel|' + x, np.nan):.3f} {pt.get('T|zunrel|' + x, np.nan):.3f} | accuracy {pt['T|acc|' + x]:.3f} agrees with teacher {pt['T|agree|' + x]:.3f}")
for b in ("T", "S"):
    print(f"   base {b}: " + "; ".join(f"{k} {f(b + '|' + k)}" for k in ("own", "rel", "unrel", "own-unrel", "rel-unrel", "own-zown", "rel-zrel", "unrel-zunrel")) + f"; own > unrelated for {pt[b + '|n own>unrel']:.0f}, related > unrelated for {pt[b + '|n rel>unrel']:.0f} judges")
    print(f"      across judges / series (mean, t-interval, n, p, n > 0): " + "; ".join(f"{k}: {OUT['across'][b + '|' + k + '|judges']} / {OUT['across'][b + '|' + k + '|series']}" for k in ("own-unrel", "rel-unrel", "own-zown")))
print("\n3. references (base T): overstatement of accuracy in points; q"); print("   " + "; ".join(f"{k} {f('gain|' + k)}" for k in ("own", "rel", "unrel", "independent", "human-trained", "own-rel", "rel-unrel")) + f"; own gain > 0 for {pt['gain|n own>0']:.0f} judges")
print("   q: " + "; ".join(f"{k} {f('q|' + k)}" for k in ("own", "rel", "unrel", "samekind", "otherkind", "human-trained", "placebo")) + " | gain by kind: " + "; ".join(f"{k} {f('gain|' + k)}" for k in ("samekind", "otherkind")))
for kd in ("API", "open"): print(f"      teachers of kind {kd}: gain " + "; ".join(f"{k} {100 * pt.get('gain|' + k + '|kind ' + kd, np.nan):+.1f}" for k in ("own", "rel", "samekind", "otherkind")))
print(f"   leaderboards: own students first under {pt['crown|n own first']:.0f} of {pt['crown|n judges']:.0f} judges (in {100 * np.mean(Bd['crown|n own first'] == Bd['crown|n judges']):.0f}% of resamples under all); sibling's students in the top two under {pt['crown|n sib in top 2']:.0f}; mean rank of the human-trained group {pt['crown|mean rank H']:.1f} of {len([x for x in JN if np.isfinite(pt.get('T|own|' + x, np.nan))]) + 1}; under the human vote the human-trained group ranks {pt.get('crown rank|human', np.nan):.0f}")
print("\n4. size, human-trained students, the rule"); print("   " + "; ".join(f"{k} {f(k)}" for k in ("size|agree", "size|own", "size|acc", "T|H - rule", "S|H - rule", "T|acc|H", "T|acc|L", "S|acc|H")) + f"; larger agrees more for {pt['size|n agree>0']:.0f}, larger carries the larger mark for {pt['size|n own>0']:.0f} judges")
print("   two students (base T): " + "; ".join(f"{k.split('|')[1]} {f(k)}" for k in pt if k.startswith("pairs|")))
print("   students of two teachers / the two teachers: " + "; ".join(f"{c}: {f('SS|' + c)} / {f('JJ|' + c)} (diff {f('SS-JJ|' + c)})" for c in ("related", "same kind", "other kind")) + f"; students more alike than their teachers for {pt['SS>JJ n']:.0f} of {pt['SS>JJ of']:.0f} pairs of teachers")
# kinds: the unrelated judges split into the same kind (API or open weights) and the other kind
print("\n2b. by kind of judge (base T): " + "; ".join(f"{k} {f('T|' + k)}" for k in ("own", "rel", "samekind", "otherkind", "rel-samekind", "samekind-otherkind", "zown", "zrel", "zsamekind", "zotherkind", "samekind-zsamekind")) + f"; related > same kind for {pt['T|n rel>samekind']:.0f} judges")
for kd in ("API", "open"): print(f"      teachers of kind {kd}: " + "; ".join(f"{k} {pt.get('T|' + k + '|kind ' + kd, np.nan):.3f}" for k in ("own", "rel", "samekind", "otherkind", "zown", "zrel", "zsamekind", "zotherkind", "rel-samekind", "longer", "agree", "acc")))
OUT["across"]["T|rel-samekind|judges"] = tint([pt.get(f"T|rel-samekind|{x}", np.nan) for x in JN]); OUT["across"]["T|rel-samekind|series"] = tint([pt.get(f"T|rel-samekind|series {s_}", np.nan) for s_ in sorted(set(SER[x] for x in JN))])
print("      related minus same kind across judges / series:", OUT["across"]["T|rel-samekind|judges"], "/", OUT["across"]["T|rel-samekind|series"])
# exact tests restricted to pairings that keep API judges with API judges and open judges with open judges
def exact_kind(score):
    ap = sorted(x for x in paired if KIND[x] == "API"); op = sorted(x for x in paired if KIND[x] == "open"); obs = np.mean([score(a, b) for a, b in true_pairs])
    allv = np.array([np.mean([score(a, b) for a, b in m1 + m2]) for m1 in matchings(ap) for m2 in matchings(op)]); return dict(observed=float(obs), n_pairings=len(allv), n_at_least=int(np.sum(allv >= obs - 1e-12)), p=float(np.mean(allv >= obs - 1e-12)), null_mean=float(np.mean(allv)), null_max=float(allv.max()))
if len(true_pairs) >= 4 and all(sum(KIND[x] == kd for x in paired) % 2 == 0 for kd in ("API", "open")):
    OUT["exact_kind"] = {"judges": exact_kind(lambda a, b: JC.loc[a, b])}
    Mx = {(x, y): pt.get(f"T|M|{x}|{y}", np.nan) for x in paired for y in paired}
    if all(np.isfinite(Mx[(x, SIB[x])]) for x in paired): OUT["exact_kind"]["students T"] = exact_kind(lambda a, c: 0.5 * (Mx[(a, c)] + Mx[(c, a)]))
    print("      exact tests within kind:", {k: (round(v["observed"], 3), round(v["null_mean"], 3), v["n_pairings"], v["n_at_least"], round(v["p"], 4)) for k, v in OUT["exact_kind"].items()})
# transmission cell by cell: permutation of the teachers across the groups of students (which group belongs to which teacher)
rowsT = [x for x in JN if np.isfinite(pt.get(f"T|own|{x}", np.nan))]
if len(rowsT) >= 4:
    Mrow = {x: np.array([pt[f"T|M|{x}|{y}"] for y in JN]) for x in rowsT}; ji = {y: i for i, y in enumerate(JN)}
    def cell_r(assign):                                     # assign: group of students -> the teacher it is treated as belonging to
        X_, Y_ = [], []
        for g_, x in assign.items():
            for y in JN:
                if y != x: X_.append(JC.loc[x, y]); Y_.append(Mrow[g_][ji[y]])
        return float(np.corrcoef(X_, Y_)[0, 1])
    obs = cell_r({x: x for x in rowsT}); rq = np.random.default_rng(5); cnt_ = 0; NP = 10000
    for _ in range(NP):
        perm = rq.permutation(len(rowsT)); cnt_ += cell_r({rowsT[i]: rowsT[j] for i, j in enumerate(perm)}) >= obs - 1e-12
    OUT["cells"] = dict(n_cells=len(rowsT) * (len(JN) - 1), r=obs, perm_p=float((cnt_ + 1) / (NP + 1)), points=[dict(x=x, y=y, teacher=float(JC.loc[x, y]), student=float(Mrow[x][ji[y]]), cls=("related" if SER[x] == SER[y] else "same kind" if KIND[x] == KIND[y] else "other kind")) for x in rowsT for y in JN if y != x])
    print(f"      path rule (ii), covariances with one constant per judge: h = {f('path|h')}, r within judge = {f('path|r within judge')}, R2 = {f('path|R2')}; h for API teachers {f('path|h|teachers API')}, open teachers {f('path|h|teachers open')}")
    print(f"      cell by cell ({OUT['cells']['n_cells']} student-group x third-judge cells): r = {f('cells|r')}, slope {f('cells|slope')}, within kind r = {f('cells|r same kind')}, across kinds r = {f('cells|r other kind')}, slope with row and column constants {f('cells|beta two-way')}; teachers permuted across groups p = {OUT['cells']['perm_p']:.4f}")
# heritability: the share of a teacher's error variance that its students reproduce reliably, rho(student, teacher)^2 / rho(student, student'), two seeds per teacher
def herit(Es, e_t, cols):
    rs = [np.corrcoef(E_[cols], e_t[cols])[0, 1] for E_ in Es]; rss = np.mean([np.corrcoef(Es[i][cols], Es[j][cols])[0, 1] for i in range(len(Es)) for j in range(i + 1, len(Es))]); r = float(np.mean(rs))
    return r, float(rss), (float(r * abs(r) / rss) if rss > 0 else np.nan)
OUT["herit"] = {}; rh = np.random.default_rng(13)
def herit_ci(Es, e_t, cols, nb=400):
    pt_ = herit(Es, e_t, cols); bs = [herit(Es, e_t, rh.choice(cols, len(cols)))[2] for _ in range(nb)]; return dict(r_teacher=pt_[0], r_seeds=pt_[1], h2=[pt_[2], float(np.nanquantile(bs, 0.025)), float(np.nanquantile(bs, 0.975))], n_students=len(Es))
for b in ("T", "S"):
    for x in JN + ["L"]:
        idx = np.flatnonzero((bases == b) & (labs == x))
        if len(idx) >= 2: OUT["herit"][f"{b}|{x}"] = herit_ci([ER[k] for k in idx], EJ[x], cols0)
# the first wave gives the rule and the random-flip placebos with several seeds (bases S = SmolLM2-360M, B = Qwen2.5-0.5B; single-order judges Q, P; placebos N, M, O)
def rd1(fs):
    o1 = {}
    for fn in fs:
        for ln in open(f"{D1}/labels/{fn}"): x_ = json.loads(ln); o1[x_["id"]] = x_["label"] == "A"
    return np.array([o1.get(i, np.nan) for i in tid], float)
L1 = {"C": ["labels_C.jsonl"], "Q": ["Q_0of3.jsonl", "Q_1of3.jsonl", "Q_2of3.jsonl"], "P": ["P_0of2.jsonl", "P_1of2.jsonl"], "L": ["L_0of1.jsonl"], "N": ["N_0of1.jsonl"], "M": ["M_0of1.jsonl"], "O": ["O_0of1.jsonl"]}
for l1, fs in L1.items():
    lab1 = rd1(fs); ok1 = np.flatnonzero(np.isfinite(lab1)); e1 = (lab1 != hum).astype(float)
    for b in ("S", "B"):
        Es = []
        for fn in sorted(glob.glob(f"{D1}/out/{b}_{l1}_s*.json")):
            x_ = json.load(open(fn)); sc = np.array([x_["test"][i] for i in tid]); Es.append(((sc[:, 0] > sc[:, 1]) != hum).astype(float))
        if len(Es) >= 2: OUT["herit"][f"w1 {b}|{l1}"] = herit_ci(Es, e1, ok1)
print("\n2c. heritability h2 = rho(student, teacher)^2 / rho(two seeds) [rho with teacher, rho between seeds]:")
print("      " + "; ".join(f"{k}: {v['h2'][0]:.2f} [{v['h2'][1]:.2f}, {v['h2'][2]:.2f}] ({v['r_teacher']:.2f}, {v['r_seeds']:.2f})" for k, v in OUT["herit"].items()))
for kd in ("API", "open"):
    hv = [OUT["herit"][f"T|{x}"]["h2"][0] for x in JN if KIND[x] == kd and f"T|{x}" in OUT["herit"]]
    if hv: OUT["herit"][f"mean T {kd}"] = float(np.mean(hv)); print(f"      mean over {kd} judges (base T): {np.mean(hv):.2f} (n = {len(hv)})")
# the length cue: teacher's labels and students
OUT["length"] = {x: dict(teacher=OUT["judges"][x]["longer"], student=pt.get(f"T|longer|{x}"), placebo_student=pt.get(f"T|zlonger|{x}")) for x in JN}
print("      prefers the longer response, teacher -> its 1.7B students (placebo students): " + "; ".join(f"{x} {v['teacher']:.2f} -> {v['student']:.2f} ({v['placebo_student'] if v['placebo_student'] is None else round(v['placebo_student'], 2)})" for x, v in OUT["length"].items() if v["student"] is not None))
# position noise (K8): first-wave students trained on single-order labels, against the debiased and the single-order test labels of the same judge
OUT["k8"] = {}
for l, tag, files in (("Q", "Q7", ["Q_0of3.jsonl", "Q_1of3.jsonl", "Q_2of3.jsonl"]), ("P", "P5", ["P_0of2.jsonl", "P_1of2.jsonl"])):
    o1 = {}
    for fn in files:
        for ln in open(f"{D1}/labels/{fn}"): x = json.loads(ln); o1[x["id"]] = x["label"] == "A"
    single = np.array([o1.get(i, np.nan) for i in tid], float); ok = np.isfinite(single) & np.isfinite(LAB[tag]) if tag in LAB else None
    S = [r for r in W1 if r["lab"] == l]
    if ok is None or not S or ok.sum() < 100: continue
    a_s = [float(np.mean(r["pref"][ok] == (single[ok] == 1))) for r in S]; a_d = [float(np.mean(r["pref"][ok] == (LAB[tag][ok] == 1))) for r in S]; d = np.array(a_d) - np.array(a_s); rb = np.random.default_rng(3); bs = []
    for _ in range(1000):
        c = rb.choice(np.flatnonzero(ok), ok.sum()); k_ = rb.choice(len(S), len(S)); bs.append(np.mean([np.mean(S[i]["pref"][c] == (LAB[tag][c] == 1)) - np.mean(S[i]["pref"][c] == (single[c] == 1)) for i in k_]))
    OUT["k8"][tag] = dict(n_students=len(S), single=float(np.mean(a_s)), debiased=float(np.mean(a_d)), diff=[float(d.mean()), float(np.quantile(bs, 0.025)), float(np.quantile(bs, 0.975))], labels_agree=float(np.mean((single[ok] == 1) == (LAB[tag][ok] == 1))))
if OUT["k8"]: print("\n5. position noise: first-wave students agree with the single-order labels they were trained on / with the debiased labels of the same judge: " + "; ".join(f"{t}: {v['single']:.3f} / {v['debiased']:.3f} (diff {v['diff'][0]:+.3f} [{v['diff'][1]:+.3f}, {v['diff'][2]:+.3f}], {v['n_students']} students)" for t, v in OUT["k8"].items()))
# API judges: where the stored and the swapped order disagree, the label is position noise; do students follow it?
OUT["position"] = {}
for x in JN:
    fw = f"{D}/labels2/{x}w_test.jsonl"
    if not os.path.exists(fw): continue
    sw = rdf(fw); ok = np.isfinite(sw) & np.isfinite(LAB[x]); con = ok & (sw == LAB[x]); inc = ok & (sw != LAB[x]); m = np.flatnonzero((bases == "T") & (labs == x))
    OUT["position"][x] = dict(consistent=float(con.sum() / ok.sum()), n=int(ok.sum()), follow_consistent=(float(np.mean([np.mean(PR[k][con] == (LAB[x][con] == 1)) for k in m])) if len(m) else None), follow_inconsistent=(float(np.mean([np.mean(PR[k][inc] == (LAB[x][inc] == 1)) for k in m])) if len(m) else None))
if OUT["position"]: print("   API judges, same response preferred in both orders / students follow the teacher where it is consistent / where it is not: " + "; ".join(f"{x} {v['consistent']:.3f} / {v['follow_consistent']} / {v['follow_inconsistent']}" for x, v in OUT["position"].items()))
# open judges: the two presentation orders on the test pairs (the label used is the debiased one)
for x in JN:
    fo = sorted(glob.glob(f"{D}/raw/{x}o_*of*.jsonl")); fw = sorted(glob.glob(f"{D}/raw/{x}w_*of*.jsonl"))
    if not fo or not fw: continue
    do, dw = {}, {}
    for fn in fo:
        for ln in open(fn): q_ = json.loads(ln); do[q_["id"]] = q_["d"]
    for fn in fw:
        for ln in open(fn): q_ = json.loads(ln); dw[q_["id"]] = q_["d"]
    a_ = np.array([do.get(i, np.nan) for i in tid]); c_ = np.array([dw.get(i, np.nan) for i in tid]); ok = np.isfinite(a_) & np.isfinite(c_); single = a_ > 0; con = ok & ((a_ > 0) == (c_ < 0)); inc = ok & ~con; m = np.flatnonzero((bases == "T") & (labs == x))
    OUT["position"][x] = dict(consistent=float(con.sum() / ok.sum()), n=int(ok.sum()), first_shown=float(np.mean(a_[ok] > 0)), debiased=True, single_acc=float(np.mean(single[ok] == hum[ok])), debiased_vs_single=float(np.mean((LAB[x][ok] == 1) == single[ok])),
                              follow_consistent=(float(np.mean([np.mean(PR[k][con] == (LAB[x][con] == 1)) for k in m])) if len(m) else None), follow_inconsistent=(float(np.mean([np.mean(PR[k][inc] == (LAB[x][inc] == 1)) for k in m])) if len(m) else None))
# the tendency share pi of each teacher (from the path rule) against how consistent the teacher is across the two presentation orders
pix = [(x, pt.get(f"path|pi|{x}"), OUT["position"].get(x, {}).get("consistent")) for x in JN]; pix = [(x, a_, c_) for x, a_, c_ in pix if a_ is not None and c_ is not None and np.isfinite(a_)]
if len(pix) >= 4:
    OUT["pi"] = dict(points=[dict(judge=x, pi=float(a_), consistent=float(c_), h2=(OUT["herit"].get(f"T|{x}", {}).get("h2", [None])[0])) for x, a_, c_ in pix], r_consistency=float(np.corrcoef([a_ for _, a_, _ in pix], [c_ for _, _, c_ in pix])[0, 1]), rho_consistency=float(sps.spearmanr([a_ for _, a_, _ in pix], [c_ for _, _, c_ in pix]).correlation))
    api_p = [p_ for p_ in OUT["pi"]["points"] if KIND[p_["judge"]] == "API"]
    for p_ in api_p: v_ = float(np.var(EJ[p_["judge"]][cols0])); p_["direct"] = float(1 - 0.25 * (1 - p_["consistent"]) / v_)      # share of error variance that is not order noise, if inconsistent pairs are coin flips
    if len(api_p) >= 4: OUT["pi"]["api_spearman_direct"] = float(sps.spearmanr([p_["pi"] for p_ in api_p], [p_["direct"] for p_ in api_p]).correlation); OUT["pi"]["api_r_direct"] = float(np.corrcoef([p_["pi"] for p_ in api_p], [p_["direct"] for p_ in api_p])[0, 1]); print("   API judges: pi from the path rule against the direct share (1 - order noise): " + "; ".join(f"{p_['judge']} {p_['pi']:.2f} / {p_['direct']:.2f}" for p_ in api_p) + f" | Spearman {OUT['pi']['api_spearman_direct']:.2f}, r {OUT['pi']['api_r_direct']:.2f}")
    hh = [(p_["pi"], p_["h2"]) for p_ in OUT["pi"]["points"] if p_["h2"] is not None]
    if len(hh) >= 4: OUT["pi"]["r_h2"] = float(np.corrcoef([a_ for a_, _ in hh], [c_ for _, c_ in hh])[0, 1])
    print("   tendency share pi by teacher (pi, consistency across orders, h2): " + "; ".join(f"{p_['judge']} {p_['pi']:.2f} {p_['consistent']:.2f} {p_['h2'] if p_['h2'] is None else round(p_['h2'], 2)}" for p_ in OUT["pi"]["points"]) + f" | r(pi, consistency) = {OUT['pi']['r_consistency']:.2f}, Spearman {OUT['pi']['rho_consistency']:.2f}, r(pi, h2) = {OUT['pi'].get('r_h2')}; mean pi {f('path|pi')}, API {f('path|pi|kind API')}, open {f('path|pi|kind open')}; own covariance observed {f('path|own obs', 4)} against {f('path|own full', 4)} if all variance were passed on")
api_t = [x for x in JN if KIND[x] == "API" and OUT["position"].get(x, {}).get("follow_inconsistent") is not None]
if api_t: OUT["position_api"] = dict(n_judges=len(api_t), consistent=float(np.mean([OUT["position"][x]["consistent"] for x in api_t])), follow_consistent=float(np.mean([OUT["position"][x]["follow_consistent"] for x in api_t])), follow_inconsistent=float(np.mean([OUT["position"][x]["follow_inconsistent"] for x in api_t]))); print("   API judges with students, means:", {k: round(v, 3) for k, v in OUT["position_api"].items()})
# training labels: coverage, agreement with the human vote, the two flip rates of each judge's placebo, constrained re-asks of the API judges
alli = [r["id"] for r in rows]; humall = {r["id"]: r["human"] == "A" for r in rows}; lgr = {r["id"]: (len(r["a"]) > len(r["b"])) if len(r["a"]) != len(r["b"]) else None for r in rows}; trn = {r["id"] for r in rows if r["split"] == "train"}
OUT["labels"] = {}
for x in JN + ["L"]:
    lb_ = {}
    for ln in open(f"{D}/labels2/{x}_0of1.jsonl"): q_ = json.loads(ln); lb_[q_["id"]] = q_["label"] == "A"
    hl = [i for i in lb_ if lgr[i] is not None and humall[i] == lgr[i]]; hs = [i for i in lb_ if not (lgr[i] is not None and humall[i] == lgr[i])]
    OUT["labels"][x] = dict(n=len(lb_), n_train=int(sum(i in trn for i in lb_)), agree_train=float(np.mean([lb_[i] == humall[i] for i in lb_ if i in trn])), flip_longer=float(np.mean([lb_[i] != humall[i] for i in hl])), flip_shorter=float(np.mean([lb_[i] != humall[i] for i in hs])),
                            picks_A_train=float(np.mean([lb_[i] for i in lb_ if i in trn])))
    fr = f"{D}/api_raw/{x}o.jsonl"
    if os.path.exists(fr):
        best = {}
        for ln in open(fr):
            q_ = json.loads(ln)
            if q_.get("label") or q_["id"] not in best: best[q_["id"]] = q_
        OUT["labels"][x]["constrained"] = float(np.mean([bool(q_.get("forced")) for q_ in best.values() if q_.get("label")])); OUT["labels"][x]["batch"] = float(np.mean([bool(q_.get("batch")) for q_ in best.values() if q_.get("label")]))
OUT["rb2"] = {l: float(np.mean([r["rb2"] for r in RM if r["base"] == "T" and r["lab"] == l])) for l in sorted(set(labs[bases == "T"]))}
OUT["minutes"] = {b: float(np.mean([r["minutes"] for r in RM if r["base"] == b and r["wave"] == 2 and r["minutes"]])) for b in ("T", "S") if any(r["base"] == b and r["wave"] == 2 for r in RM)}
OUT["runs"] = [dict(base=r["base"], lab=r["lab"], seed=r["seed"], wave=r["wave"], acc=r["acc"], agree=r["agree"], rb2=r["rb2"], minutes=r["minutes"]) for r in RM]
OUT["gpu_minutes_wave2"] = float(sum(r["minutes"] or 0 for r in RM if r["wave"] == 2))
json.dump(OUT, open(f"{D}/swap2_an.json", "w"), indent=1); print(f"\nwritten swap2_an.json ({NB} resamples)")
