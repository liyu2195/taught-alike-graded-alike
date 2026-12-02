"""(2026-11-24) M2: two teachers, the labels and the base. For students trained on the twelve real judges' labels:
SS = same labels, same base (base T, different seeds); DS = different labels, same base (within T, within S, within O);
SD = same labels, different bases; DD = different labels, different bases (for each pair of bases).
Label effect within a base = SS - DS(T); across bases = SD - DD; base effect = SS - SD (same labels), DS - DD (other labels).
Interaction (T-anchored) = (SS - DS(T)) - (SD(T,b) - DD(T,b)). Intervals: judges resampled (cluster bootstrap, 2,000), and test pairs (500).
usage: python3 -I m2_an.py   (writes an/m2_an.json)"""
import os as _os
_R = _os.path.dirname(_os.path.abspath(__file__))
while not _os.path.exists(_os.path.join(_R, ".repo_root")) and _os.path.dirname(_R) != _R: _R = _os.path.dirname(_R)
import json, glob, os, itertools, numpy as np
D2 = (_R + "/work/mark2"); D1 = (_R + "/work/mark")
rows = [json.loads(l) for l in open(f"{D1}/data/pairs.jsonl")]; test = [r for r in rows if r["split"] == "test"]; tid = [r["id"] for r in test]; hum = np.array([r["human"] == "A" for r in test])
J = ["C", "CS", "MF", "ML", "OM", "ON", "Q7", "Q3", "P5", "P3", "G8", "G2"]
def rdl(f):
    o = {}
    for l in open(f): x = json.loads(l); o[x["id"]] = x["label"] == "A"
    return np.array([o.get(i, np.nan) for i in tid], float)
V = np.all([np.isfinite(rdl(f"{D2}/labels2/{t}_0of1.jsonl")) for t in J + ["L"]], 0); cols = np.flatnonzero(V)
ST = []
for f in sorted(glob.glob(f"{D2}/out2/*.json")):
    nm = os.path.basename(f)[:-5]
    if nm.startswith("timing"): continue
    b, l, s = nm.rsplit("_", 2)
    if l not in J: continue
    x = json.load(open(f)); sc = np.array([x["test"][i] for i in tid]); ST.append((b, l, int(s[1:]), ((sc[:, 0] > sc[:, 1]) != hum)[cols].astype(float)))
bases = sorted(set(b for b, _, _, _ in ST)); print("students on real judges:", {b: sum(1 for x in ST if x[0] == b) for b in bases})
E = np.array([x[3] for x in ST]); Z = (E - E.mean(1, keepdims=True)) / E.std(1, keepdims=True)
def phimat(ix): Zs = Z[:, ix]; Zs = (Zs - Zs.mean(1, keepdims=True)) / Zs.std(1, keepdims=True); return Zs @ Zs.T / len(ix)
B_ = np.array([x[0] for x in ST]); L_ = np.array([x[1] for x in ST])
def cells(R, jw):
    """R: student correlation matrix; jw: weight of each judge (bootstrap counts). Returns the cell means."""
    w = np.array([jw[J.index(l)] for l in L_], float); o = {}
    def cm(mask):
        W = np.outer(w, w) * mask; return float((R * W).sum() / W.sum()) if W.sum() > 0 else np.nan
    same_l = L_[:, None] == L_[None, :]; iu = np.triu(np.ones_like(R, bool), 1)
    for b in bases:
        mb = (B_[:, None] == b) & (B_[None, :] == b) & iu
        o[f"SS|{b}"] = cm(mb & same_l); o[f"DS|{b}"] = cm(mb & ~same_l)
    for b1, b2 in itertools.combinations(bases, 2):
        m = ((B_[:, None] == b1) & (B_[None, :] == b2)) | ((B_[:, None] == b2) & (B_[None, :] == b1))
        o[f"SD|{b1}-{b2}"] = cm(m & same_l); o[f"DD|{b1}-{b2}"] = cm(m & ~same_l)
    for b2 in bases:
        if b2 == "T": continue
        k = "-".join(sorted(["T", b2])); o[f"label within T"] = o["SS|T"] - o["DS|T"]; o[f"label across T,{b2}"] = o[f"SD|{k}"] - o[f"DD|{k}"]
        o[f"base effect same labels T,{b2}"] = o["SS|T"] - o[f"SD|{k}"]; o[f"base effect other labels T,{b2}"] = o["DS|T"] - o[f"DD|{k}"]
        o[f"interaction T,{b2}"] = o["label within T"] - o[f"label across T,{b2}"]
    return o
R0 = phimat(np.arange(len(cols))); est = cells(R0, np.ones(len(J)))
rng = np.random.default_rng(1); BJ = [cells(R0, np.bincount(rng.integers(0, len(J), len(J)), minlength=len(J))) for _ in range(2000)]
BP = [cells(phimat(rng.integers(0, len(cols), len(cols))), np.ones(len(J))) for _ in range(300)]
ci = lambda bs, k: [float(np.nanquantile([b[k] for b in bs], 0.025)), float(np.nanquantile([b[k] for b in bs], 0.975))]
out = {k: dict(est=v, judges=ci(BJ, k), pairs=ci(BP, k)) for k, v in est.items()}
json.dump(out, open((_R + "/work/more/an/m2_an.json"), "w"), indent=1)
for k, v in out.items(): print(f"  {k:34s} {v['est']:.3f}  judges {v['judges'][0]:.3f}..{v['judges'][1]:.3f}  pairs {v['pairs'][0]:.3f}..{v['pairs'][1]:.3f}")
