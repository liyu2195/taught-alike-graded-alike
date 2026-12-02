"""(2026-11-24) Version 6.1 of the paper: the variance-components model of m3_vc_ph.py (same code, same weights) with every student, the 8B students included,
and the spread of the correlations and a cell-mean baseline next to it.
Units: the twelve judges and every student trained on a real judge's labels on the bases T (SmolLM2-1.7B, three seeds), S (SmolLM2-360M),
O (OLMo-2-1B) and L8 (Llama-3.1-8B, six judges). Every error correlation between two units is modelled as a sum of products of loadings:
  two judges j, c:                        Lam_j . Lam_c  +  p_j p_c            (three factors of the judges' tendencies; a component only judges share)
  student of j on base b and judge c:     h_b g_j (Lam_j . Lam_c)  +  [c = j] h_b g_j omega tau_j^2  +  c_b
  students of j on a and of c on b:       h_a h_b g_j g_c (Lam_j . Lam_c + [c = j] omega^2 tau_j^2)  +  [a = b] beta_b^2  +  [a = b, c = j] gamma^2
Least squares on all judge-judge, student-judge and student-student correlations (each kind of moment weighted equally). In-sample fit.
usage: python3 -I v6_vc.py   (writes an/v61_vc.json)"""
import os as _os
_R = _os.path.dirname(_os.path.abspath(__file__))
while not _os.path.exists(_os.path.join(_R, ".repo_root")) and _os.path.dirname(_R) != _R: _R = _os.path.dirname(_R)
import json, glob, os, itertools, numpy as np
from scipy.optimize import least_squares
D2 = (_R + "/work/mark2"); D1 = (_R + "/work/mark")
rows = [json.loads(l) for l in open(f"{D1}/data/pairs.jsonl")]; test = [r for r in rows if r["split"] == "test"]; tid = [r["id"] for r in test]; hum = np.array([r["human"] == "A" for r in test])
J = ["C", "CS", "MF", "ML", "OM", "ON", "Q7", "Q3", "P5", "P3", "G8", "G2"]; API = {"C", "CS", "MF", "ML", "OM", "ON"}
SER = {"C": 0, "CS": 0, "MF": 1, "ML": 1, "OM": 2, "ON": 2, "Q7": 3, "Q3": 3, "P5": 4, "P3": 4, "G8": 5, "G2": 5}
def rdl(f):
    o = {}
    for l in open(f): x = json.loads(l); o[x["id"]] = x["label"] == "A"
    return np.array([o.get(i, np.nan) for i in tid], float)
LAB = {t: rdl(f"{D2}/labels2/{t}_0of1.jsonl") for t in J + ["L"]}; V = np.all([np.isfinite(LAB[t]) for t in LAB], 0); cols = np.flatnonzero(V)
U = [("J", t, None, (LAB[t][cols] != hum[cols]).astype(float)) for t in J]
for f in sorted(glob.glob(f"{D2}/out2/*.json")):
    nm = os.path.basename(f)[:-5]
    if nm.startswith("timing"): continue
    b, l, s = nm.rsplit("_", 2)
    if l not in J: continue
    x = json.load(open(f)); sc = np.array([x["test"][i] for i in tid]); U.append(("S", l, b, ((sc[:, 0] > sc[:, 1]) != hum)[cols].astype(float)))
E = np.array([u[3] for u in U]); R = np.corrcoef(E); n = len(U); bases = sorted(set(u[2] for u in U if u[0] == "S")); nb = len(bases)
print(f"{n} units ({sum(u[0] == 'S' for u in U)} students on bases {bases}); {len(cols)} test pairs")
iu = [(a, c) for a in range(n) for c in range(a + 1, n)]
kind_of = lambda a, c: ("JJ" if U[a][0] == U[c][0] == "J" else "SS" if U[a][0] == U[c][0] == "S" else "SJ")
groups = {k: [p for p in iu if kind_of(*p) == k] for k in ("JJ", "SJ", "SS")}
M_ = 3                                                                    # judge factors (the first carries the root shared by all judges)
def unpack(th):
    k = 0; Lam = th[k:k + 12 * M_].reshape(12, M_); k += 12 * M_; tau = th[k:k + 12]; k += 12; h = th[k:k + nb]; k += nb; be = th[k:k + nb]; k += nb
    om, ga = th[k], th[k + 1]; cS = th[k + 2:k + 2 + nb]; pj = th[k + 2 + nb:k + 2 + nb + 12]; hj = th[k + 2 + nb + 12:k + 2 + nb + 24]; return Lam, tau, h, be, om, ga, cS, pj, hj
def pred(th, a, c):
    Lam, tau, h, be, om, ga, cS, pj, hj = unpack(th); ua, uc = U[a], U[c]; ja, jc = J.index(ua[1]), J.index(uc[1]); sj = ja == jc; LL = float(Lam[ja] @ Lam[jc])
    if ua[0] == uc[0] == "J": return LL + pj[ja] * pj[jc]
    if ua[0] == "J": ua, uc = uc, ua; ja, jc = jc, ja
    if uc[0] == "J": bi = bases.index(ua[2]); return h[bi] * hj[ja] * LL + (h[bi] * hj[ja] * om * tau[ja] ** 2 if sj else 0.0) + cS[bi]
    ba, bc = bases.index(ua[2]), bases.index(uc[2]); same_b = ba == bc
    return h[ba] * h[bc] * hj[ja] * hj[jc] * (LL + (om ** 2 * tau[ja] ** 2 if sj else 0.0)) + (be[ba] ** 2 if same_b else 0.0) + (ga ** 2 if (same_b and sj) else 0.0) + cS[ba] * cS[bc] * 0
def resid(th):
    out = []
    for k, P in groups.items():
        w = 1 / np.sqrt(len(P)); out += [w * (pred(th, a, c) - R[a, c]) for a, c in P]
    return np.array(out)
RJ = R[:12, :12].copy(); np.fill_diagonal(RJ, 1.0); ev, evec = np.linalg.eigh(RJ); Lam0 = evec[:, ::-1][:, :M_] * np.sqrt(np.maximum(ev[::-1][:M_], 1e-6))
Lam0 = Lam0 * np.sign(Lam0[:, :1].sum())
th0 = np.r_[Lam0.ravel() * 0.8, np.full(12, 0.5), np.full(nb, 0.8), np.full(nb, 0.3), 0.6, 0.3, np.full(nb, 0.0), np.full(12, 0.1), np.full(12, 1.0)]
lo = np.r_[np.full(12 * M_, -2), np.zeros(12), np.zeros(nb), np.zeros(nb), 0, 0, np.full(nb, -1), np.full(12, -1), np.full(12, 0.2)]; hi = np.r_[np.full(12 * M_, 2), np.full(12, 2), np.full(nb, 3), np.full(nb, 2), 3, 2, np.full(nb, 1), np.full(12, 1), np.full(12, 3)]
fit = least_squares(resid, th0, bounds=(lo, hi)); th = fit.x
rep = {}
for k, P in groups.items():
    r_ = np.array([pred(th, a, c) - R[a, c] for a, c in P]); rep[k] = dict(n=len(P), mean_abs=float(np.abs(r_).mean()), max_abs=float(np.abs(r_).max()), rmse=float(np.sqrt((r_ ** 2).mean())))
Lam, tau, h, be, om, ga, cS, pj, hj = unpack(th)
par = dict(omega=om, gamma=ga, tau=dict(zip(J, tau)), h=dict(zip(bases, h)), beta=dict(zip(bases, be)), c=dict(zip(bases, cS)), hj=dict(zip(J, hj)), presentation=dict(zip(J, pj)), n_params=len(th))
json.dump(dict(n_units=n, n_students=int(sum(u[0] == "S" for u in U)), bases=bases, n_moments=len(iu), fit=rep, params={k: (float(v) if np.isscalar(v) else {a_: float(b2) for a_, b2 in v.items()}) for k, v in par.items()}, factors=M_), open((_R + "/work/more/an/v61_vc.json"), "w"), indent=1)
for k, v in rep.items(): print(f"  {k}: {v['n']} moments, mean |residual| {v['mean_abs']:.3f}, largest {v['max_abs']:.3f}, rmse {v['rmse']:.3f}")
print(f"  {len(th)} parameters ({M_} judge factors); omega {om:.2f} gamma {ga:.2f}; h by base {dict(zip(bases, np.round(h, 2)))}; beta {dict(zip(bases, np.round(be, 2)))}; c {dict(zip(bases, np.round(cS, 2)))}")
print("  tau:", dict(zip(J, np.round(tau, 2))))

# how much there is to explain: spread of the correlations of each kind, and the residual of a model with one value per cell
# (cells: for two judges, same series / same kind / other kind; for a student and a judge, the same tie x the student's base;
#  for two students, the tie of their teachers (same teacher included) x whether they share a base)
KIND = {t: ("API" if t in API else "open") for t in J}
def tie(a, c):
    ja, jc = U[a][1], U[c][1]
    return "same" if ja == jc else "series" if SER[ja] == SER[jc] else "kind" if KIND[ja] == KIND[jc] else "other"
def cell(a, c):
    k = kind_of(a, c)
    if k == "JJ": return (k, tie(a, c))
    if k == "SJ": s_ = a if U[a][0] == "S" else c; return (k, tie(a, c), U[s_][2])
    return (k, tie(a, c), U[a][2] == U[c][2])
base = {}
for k, P_ in groups.items():
    v = np.array([R[a, c] for a, c in P_]); cm = {}
    for (a, c), x in zip(P_, v): cm.setdefault(cell(a, c), []).append(x)
    res = np.array([x - np.mean(cm[cell(a, c)]) for (a, c), x in zip(P_, v)])
    base[k] = dict(mean=float(v.mean()), sd=float(v.std()), min=float(v.min()), max=float(v.max()), mad_grand=float(np.abs(v - v.mean()).mean()), cells=len(cm), mad_cells=float(np.abs(res).mean()))
    print(f"  {k}: mean {v.mean():.3f}, sd {v.std():.3f}, range {v.min():.3f}..{v.max():.3f}; mean |dev| from the grand mean {base[k]['mad_grand']:.3f}; from {len(cm)} cell means {base[k]['mad_cells']:.3f}")
d_ = json.load(open((_R + "/work/more/an/v61_vc.json"))); d_["spread"] = base; json.dump(d_, open((_R + "/work/more/an/v61_vc.json"), "w"), indent=1)
