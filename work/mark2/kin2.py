"""(2026-11-23) Kinship correction of a judge-scored leaderboard, second wave: twelve judges in six series.
A judge y that errs on a share eta_y of pairs overstates a student's accuracy by eta_y (2 q - 1), q = the share of the judge's errors
that the student repeats. q is predicted from the kinship class of (student's teacher, judge) alone: own, related (same series),
of the same kind (API or open weights) or of the other kind, human-trained, placebo, rule; the class means are fitted on the judges of the OTHER five series (leave one series out).
eta_y is taken as known (one rate per judge; a small labelled sample gives it). Baselines: the raw judge score; one shift (one q for all).
Students: every reward model of base T (SmolLM2-1.7B). usage: python3 -I kin2.py [resamples]   (writes kin2.json)"""
import os as _os
_R = _os.path.dirname(_os.path.abspath(__file__))
while not _os.path.exists(_os.path.join(_R, ".repo_root")) and _os.path.dirname(_R) != _R: _R = _os.path.dirname(_R)
import sys, json, glob, os, numpy as np, pandas as pd
from scipy.stats import spearmanr
D = (_R + "/work/mark2"); D1 = (_R + "/work/mark"); NB = int(sys.argv[1]) if len(sys.argv) > 1 else 300
rows = [json.loads(l) for l in open(f"{D1}/data/pairs.jsonl")]; test = [r for r in rows if r["split"] == "test"]; tid = [r["id"] for r in test]; hum = np.array([r["human"] == "A" for r in test])
SER = {"C": "Claude", "CS": "Claude", "Q7": "Qwen", "Q3": "Qwen", "P5": "Phi", "P3": "Phi", "G8": "Granite", "G2": "Granite", "MF": "Gemini", "ML": "Gemini", "OM": "GPT", "ON": "GPT"}
def rdf(f):
    o = {}
    if os.path.exists(f):
        for l in open(f): x = json.loads(l); o[x["id"]] = x["label"] == "A"
    return np.array([o.get(i, np.nan) for i in tid], float)
LAB = {t: rdf(f"{D}/labels2/{t}_0of1.jsonl") for t in SER}; JU = [t for t in SER if np.isfinite(LAB[t]).mean() > 0.95]; V = np.all([np.isfinite(LAB[k]) for k in JU], 0); cols = np.flatnonzero(V); h = hum[cols]
RM = []
W2 = set(json.load(open(f"{D}/wave2_students.json")))   # the second wave's students; later waves added files to out2/
for f in [g for g in sorted(glob.glob(f"{D}/out2/T_*.json")) if os.path.basename(g) in W2]:
    x = json.load(open(f)); b, l, s = os.path.basename(f)[:-5].split("_"); sc = np.array([x["test"][i] for i in tid]); RM.append(dict(lab=l, seed=int(s[1:]), pref=(sc[:, 0] > sc[:, 1])[cols]))
K = len(RM); cell = np.array([r["lab"] for r in RM])
KIND = {"C": "API", "CS": "API", "MF": "API", "ML": "API", "OM": "API", "ON": "API", "Q7": "open", "Q3": "open", "P5": "open", "P3": "open", "G8": "open", "G2": "open"}
def kin(l, y): return "own" if l == y else "related" if (l in SER and SER[l] == SER[y]) else ("same kind" if KIND[l] == KIND[y] else "other kind") if l in SER else "human-trained" if l == "H" else "rule" if l == "L" else "placebo"
def table(c, w):
    R = []
    for k, r in enumerate(RM):
        if w[k] == 0: continue
        p = r["pref"][c]; ah = float(np.mean(p == h[c]))
        for y in JU:
            yl = (LAB[y][cols][c] == 1); e = yl != h[c]; R.append(dict(m=k, w=w[k], lab=r["lab"], y=y, ser=SER[y], kin=kin(r["lab"], y), A_y=float(np.mean(p == yl)), A_h=ah, eta=float(e.mean()), q=float(np.mean(p[e] == yl[e]))))
    return pd.DataFrame(R)
def evaluate(T):
    out = {}; P = []
    for s in sorted(set(SER[y] for y in JU)):
        tr = T[T.ser != s]; te = T[T.ser == s].copy(); qk = tr.groupby("kin").apply(lambda d: np.average(d.q, weights=d.w)); q1 = np.average(tr.q, weights=tr.w)
        te["raw"] = te.A_y; te["one shift"] = te.A_y - te.eta * (2 * q1 - 1); te["kinship"] = te.A_y - te.eta * (2 * te.kin.map(qk).fillna(q1) - 1); P.append(te)
    P = pd.concat(P)
    for y in JU:
        d = P[P.y == y]
        for m in ("raw", "one shift", "kinship"): out[f"spearman|{m}|{y}"] = float(spearmanr(d[m], d.A_h).correlation); out[f"mae|{m}|{y}"] = float(np.average(np.abs(d[m] - d.A_h), weights=d.w))
        for m in ("raw", "kinship"):                      # groups of students under this judge: is the human-trained group on top?
            g = d[d.lab.isin(JU + ["H"])].groupby("lab").apply(lambda z: np.average(z[m], weights=z.w))
            if "H" in g.index: out[f"H rank|{m}|{y}"] = float((g > g["H"]).sum() + 1); out[f"top|{m}|{y}"] = str(g.idxmax())
            gh = d[d.lab.isin(JU + ["H"])].groupby("lab").apply(lambda z: np.average(z.A_h, weights=z.w)); out[f"group spearman|{m}|{y}"] = float(spearmanr(g, gh.loc[g.index]).correlation)
    for m in ("raw", "one shift", "kinship"):
        out[f"mae|{m}"] = float(np.average(np.abs(P[m] - P.A_h), weights=P.w)); out[f"spearman|{m}"] = float(np.mean([out[f"spearman|{m}|{y}"] for y in JU]))
        for kn in ("own", "related", "same kind", "other kind", "human-trained", "placebo", "rule"):
            d = P[P.kin == kn]
            if len(d): out[f"bias|{m}|{kn}"] = float(np.average(d[m] - d.A_h, weights=d.w))
    for m in ("raw", "kinship"):
        out[f"H rank|{m}"] = float(np.nanmean([out.get(f"H rank|{m}|{y}", np.nan) for y in JU])); out[f"H top|{m}"] = float(np.nansum([out.get(f"H rank|{m}|{y}", np.nan) == 1 for y in JU])); out[f"group spearman|{m}"] = float(np.nanmean([out.get(f"group spearman|{m}|{y}", np.nan) for y in JU]))
    out["mae ratio kinship / raw"] = out["mae|kinship"] / out["mae|raw"]; out["mae ratio kinship / one shift"] = out["mae|kinship"] / out["mae|one shift"]; out["n better mae"] = float(sum(out[f"mae|kinship|{y}"] < out[f"mae|raw|{y}"] for y in JU))
    out["n better spearman"] = float(sum(out[f"spearman|kinship|{y}"] > out[f"spearman|raw|{y}"] for y in JU))
    return out, P
n = len(cols); T0 = table(np.arange(n), np.ones(K)); pt, P0 = evaluate(T0); rng = np.random.default_rng(11); B = []
for b in range(NB):
    w = np.zeros(K)
    for c in sorted(set(cell)): idx = np.flatnonzero(cell == c); np.add.at(w, rng.choice(idx, len(idx)), 1)
    B.append(evaluate(table(rng.choice(n, n), w))[0])
Bd = pd.DataFrame(B); OUT = {"models": K, "pairs": int(n), "judges": JU, "stats": {}}
for k, v in pt.items():
    if isinstance(v, str): OUT["stats"][k] = [v, float(np.mean(Bd[k] == v))]
    else: OUT["stats"][k] = [v, float(Bd[k].quantile(0.025)), float(Bd[k].quantile(0.975))]
f = lambda k, s=100, d=1: f"{s * pt[k]:.{d}f} [{s * Bd[k].quantile(0.025):.{d}f}, {s * Bd[k].quantile(0.975):.{d}f}]"
print(f"{K} students x {len(JU)} judges, {n} pairs; q by kinship class fitted on the other series")
for m in ("raw", "one shift", "kinship"): print(f"   {m:10s} MAE {f('mae|' + m)} points; rank correlation with the human-vote leaderboard {f('spearman|' + m, 1, 2)}; bias by kinship: " + ", ".join(f"{kn} {100 * pt['bias|' + m + '|' + kn]:+.1f}" for kn in ("own", "related", "same kind", "other kind", "human-trained", "placebo", "rule") if f"bias|{m}|{kn}" in pt))
print(f"   MAE ratio kinship / raw {f('mae ratio kinship / raw', 1, 2)}; kinship / one shift {f('mae ratio kinship / one shift', 1, 2)}; lower MAE under {pt['n better mae']:.0f} of {len(JU)} judges; higher rank correlation under {pt['n better spearman']:.0f}")
if "H rank|raw" in pt: print(f"   human-trained group: mean rank among the groups raw {f('H rank|raw', 1, 1)}, corrected {f('H rank|kinship', 1, 1)}; on top under {pt['H top|raw']:.0f} judges raw, {pt['H top|kinship']:.0f} corrected; group rank correlation raw {f('group spearman|raw', 1, 2)}, corrected {f('group spearman|kinship', 1, 2)}")
OUT["q_by_kin"] = {k: float(np.average(d.q, weights=d.w)) for k, d in T0.groupby("kin")}; print("   q by kinship class (all judges):", {k: round(v, 3) for k, v in OUT["q_by_kin"].items()})
OUT["by_judge"] = {y: dict(mae_raw=pt[f"mae|raw|{y}"], mae_kin=pt[f"mae|kinship|{y}"], sp_raw=pt[f"spearman|raw|{y}"], sp_kin=pt[f"spearman|kinship|{y}"], H_rank_raw=pt.get(f"H rank|raw|{y}"), H_rank_kin=pt.get(f"H rank|kinship|{y}"), top_raw=pt.get(f"top|raw|{y}"), top_kin=pt.get(f"top|kinship|{y}")) for y in JU}
json.dump(OUT, open(f"{D}/kin2.json", "w"), indent=1)
