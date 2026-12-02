"""(2026-11-25) Version 12: recusal by family, a label-free way to grade students with judges. Specified before computing (see
v12_recuse_quick.py, which ran on the stored group-level grade matrices first):
  M0 one judge grades every group (each judge in turn);
  M1 every judge grades every group and the grades are averaged;
  M2 recusal by family: a group taught by a judge is graded by the judges of the other family only (API vs open-weight); the students of
     the human vote are graded by every judge;
  M3 recusal by series: a group is graded by every judge except its teacher and the teacher's series partner.
Graders are the judges with students on the base (as in the paper's grader analysis). A group's grade is the mean, over its students (all
seeds), of the share of test pairs on which the student prefers the same response as the grader. Each method is scored against the
human vote's grades: Spearman over all groups (rho_all), over the judges' groups (rho_judges) and the rank of the human-vote students.
Also: the cross-half version (method on one half of the test pairs, human vote on the other; 200 splits) with the human vote's own
split-half agreement as the ceiling, and 1,000 pair resamples for intervals.
usage: python3 -I v12_recuse.py   (writes v12/v12_recuse.json)"""
import os as _os
_R = _os.path.dirname(_os.path.abspath(__file__))
while not _os.path.exists(_os.path.join(_R, ".repo_root")) and _os.path.dirname(_R) != _R: _R = _os.path.dirname(_R)
import json, glob, os, numpy as np
from scipy.stats import spearmanr
D1, D2 = (_R + "/work/mark"), (_R + "/work/mark2")
test = [json.loads(l) for l in open(f"{D1}/data/pairs.jsonl")]; test = [r for r in test if r["split"] == "test"]; tid = [r["id"] for r in test]
hum = np.array([r["human"] == "A" for r in test])
J = ["C", "CS", "MF", "ML", "OM", "ON", "Q7", "Q3", "P5", "P3", "G8", "G2"]; API = {"C", "CS", "MF", "ML", "OM", "ON"}
SER = {"C": "Cl", "CS": "Cl", "MF": "Ge", "ML": "Ge", "OM": "GP", "ON": "GP", "Q7": "Qw", "Q3": "Qw", "P5": "Ph", "P3": "Ph", "G8": "Gr", "G2": "Gr"}
def lab(f):
    o = {}
    for l in open(f): x = json.loads(l); o[x["id"]] = x["label"] == "A"
    return np.array([o.get(i, np.nan) for i in tid], float)
L = {os.path.basename(f)[:-len("_0of1.jsonl")]: lab(f) for f in glob.glob(f"{D2}/labels2/*_0of1.jsonl")}
use = [t for t in L if t in J or t == "L" or (t.endswith("b") and t[:-1] in J)]
cols = np.all([np.isfinite(L[t]) for t in use], 0); N = int(cols.sum())
LAB = {t: (L[t][cols] == 1) for t in J}; LAB["H"] = hum[cols]
ST = {}
for f in glob.glob(f"{D2}/out2/*.json"):
    n = os.path.basename(f)[:-5]
    if n.startswith("timing"): continue
    b, l, s = n.rsplit("_", 2)
    if l not in J and l != "H": continue
    x = json.load(open(f)); sc = np.array([x["test"][i] for i in tid]); ST.setdefault(b, {}).setdefault(l, []).append((sc[:, 0] > sc[:, 1])[cols])
def ranks_of_H(g, groups): return 1 + int(np.sum(g > g[groups.index("H")])) if "H" in groups else None
def run(b, ix_m, ix_h=None):
    """grades by each method on pairs ix_m; human-vote grades on pairs ix_h (default: the same pairs)"""
    ix_h = ix_m if ix_h is None else ix_h
    groups = [g for g in J if g in ST[b]] + (["H"] if "H" in ST[b] else []); graders = [g for g in J if g in ST[b]]
    A = {s: np.array([[np.mean([np.mean(p[ix_m] == LAB[g][ix_m]) for p in ST[b][s]]) for s in groups] for g in graders]) for s in [0]}[0]   # graders x groups
    hv = np.array([np.mean([np.mean(p[ix_h] == LAB["H"][ix_h]) for p in ST[b][s]]) for s in groups])
    fam = lambda x: x in API
    m1 = A.mean(0)
    m2 = np.array([A[:, k].mean() if s == "H" else A[[i for i, g in enumerate(graders) if fam(g) != fam(s)], k].mean() for k, s in enumerate(groups)])
    m3 = np.array([A[:, k].mean() if s == "H" else A[[i for i, g in enumerate(graders) if SER[g] != SER[s]], k].mean() for k, s in enumerate(groups)])
    jg = [k for k, s in enumerate(groups) if s != "H"]
    def sc(g): return dict(rho_all=float(spearmanr(g, hv)[0]), rho_judges=float(spearmanr(g[jg], hv[jg])[0]), rank_H=ranks_of_H(g, groups))
    m0 = [sc(A[i]) for i in range(len(graders))]
    out = dict(M0_mean={k: float(np.mean([m[k] for m in m0])) for k in ("rho_all", "rho_judges", "rank_H") if m0[0][k] is not None},
               M0_max={k: float(np.max([m[k] for m in m0])) for k in ("rho_all", "rho_judges") if m0[0][k] is not None},
               M0_each={g: m for g, m in zip(graders, m0)}, M1=sc(m1), M2=sc(m2), M3=sc(m3))
    if "H" not in groups:
        for k in ("M0_mean",): out[k].pop("rank_H", None)
    return out
rng = np.random.default_rng(20261125); OUT = {"pairs": N}
for b in ("T", "O", "L8", "S"):
    full = np.arange(N); e = run(b, full)
    # cross-half: method on half A, human vote on half B; ceiling: human vote on A against human vote on B
    ch = {"M0_mean": [], "M1": [], "M2": [], "M3": [], "ceiling": []}
    for _ in range(200):
        p = rng.permutation(N); a, c = p[: N // 2], p[N // 2:]
        r = run(b, a, c); key = "rho_all" if "H" in ST[b] else "rho_judges"
        ch["M0_mean"].append(r["M0_mean"][key]); ch["M1"].append(r["M1"][key]); ch["M2"].append(r["M2"][key]); ch["M3"].append(r["M3"][key])
        groups = [g for g in J if g in ST[b]] + (["H"] if "H" in ST[b] else [])
        ha = np.array([np.mean([np.mean(q[a] == LAB["H"][a]) for q in ST[b][s]]) for s in groups]); hb = np.array([np.mean([np.mean(q[c] == LAB["H"][c]) for q in ST[b][s]]) for s in groups])
        ch["ceiling"].append(float(spearmanr(ha, hb)[0]))
    e["cross_half"] = {k: float(np.mean(v)) for k, v in ch.items()}; e["cross_half_key"] = "rho_all" if "H" in ST[b] else "rho_judges"
    bs = {"M2_rho_all": [], "M0_rho_all": [], "diff_all": [], "M2_rho_judges": [], "M0_rho_judges": [], "diff_judges": [], "M2_rank_H": []}
    for _ in range(1000):
        ix = rng.integers(0, N, N); r = run(b, ix)
        for k in ("rho_all", "rho_judges"):
            if k == "rho_all" and "H" not in ST[b]: continue
            bs[f"M2_{k}"].append(r["M2"][k]); bs[f"M0_{k}"].append(r["M0_mean"][k]); bs[f"diff_{k.split('_')[1]}"].append(r["M2"][k] - r["M0_mean"][k])
        if "H" in ST[b]: bs["M2_rank_H"].append(r["M2"]["rank_H"])
    e["ci"] = {k: [float(np.quantile(v, 0.025)), float(np.quantile(v, 0.975))] for k, v in bs.items() if v and k != "M2_rank_H"}
    if bs["M2_rank_H"]: e["M2_rank_H_first_share"] = float(np.mean(np.array(bs["M2_rank_H"]) == 1))
    OUT[b] = e
    print(b, "M0 mean", {k: round(v, 3) for k, v in e["M0_mean"].items()}, "M0 max", {k: round(v, 3) for k, v in e["M0_max"].items()})
    for m in ("M1", "M2", "M3"): print("  ", m, e[m])
    print("   cross-half", {k: round(v, 3) for k, v in e["cross_half"].items()}, "ci", {k: [round(x, 3) for x in v] for k, v in e["ci"].items()}, "H first share", e.get("M2_rank_H_first_share"))
json.dump(OUT, open((_R + "/work/more/v12/v12_recuse.json"), "w"), indent=1)
