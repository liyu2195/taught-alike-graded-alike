"""(2026-11-23) The root across eight labs: 17 models on 14 benchmarks that were cleaned by hand (platinum benchmarks).
m = wrong against the ORIGINAL target; e = wrong against the cleaned target (an item rejected as ambiguous or ill-posed is void, e = 0).
For every pair of models the change in error covariance, Cov(m) - Cov(e), is split EXACTLY by the law of total covariance over the
flaw indicator F (item revised or rejected):
   between = eta (1 - eta) [D_j D_l - d_j d_l]         D = E[m | F] - E[m | not F], d = E[e | F] - E[e | not F]   (single-model rates only)
   within  = eta [Cov(m_j, m_l | F) - Cov(e_j, e_l | F)]                                          (flawed items differ from each other)
Shares are ratios of sums over pairs; intervals from 1,000 bootstrap resamples of items within each benchmark.
Caveat stated in the output: flaws were searched only among items that at least one model got wrong, so flaws that every model
reproduces are not in the data (they would hide shared error, not inflate it).
usage: python3 -I plat_root2.py   (writes plat_root2.json)"""
import os as _os
_R = _os.path.dirname(_os.path.abspath(__file__))
while not _os.path.exists(_os.path.join(_R, ".repo_root")) and _os.path.dirname(_R) != _R: _R = _os.path.dirname(_R)
import json, itertools, numpy as np
D = json.load(open((_R + "/work/fix/plat_matrix.json"))); D = {b: v for b, v in D.items() if v["models"]}
LAB = lambda m: ("OpenAI" if "gpt" in m else "Anthropic" if "claude" in m else "Google" if "gemini" in m else "Meta" if "llama" in m.lower() else "Mistral" if "mistral" in m else "Alibaba" if "Qwen" in m else "DeepSeek" if "deepseek" in m else "xAI")
models = sorted(next(iter(D.values()))["models"]); J = len(models); labs = [LAB(m) for m in models]; iu = np.triu_indices(J, 1); xl = np.array([labs[a] != labs[b] for a, b in zip(*iu)])
GROUP = {"singleop": "arithmetic", "singleq": "arithmetic", "multiarith": "arithmetic", "svamp": "arithmetic", "gsm8k": "arithmetic", "mmlu_math": "logic and tables",
         "bbh_logical_deduction_three_objects": "logic and tables", "bbh_object_counting": "logic and tables", "bbh_navigate": "logic and tables", "tab_fact": "logic and tables", "winograd_wsc": "logic and tables",
         "hotpotqa": "reading (answer strings)", "squad": "reading (answer strings)", "drop": "reading (answer strings)"}
def mats(b):
    st = np.array(D[b]["status"]); M = np.array([[x is not True for x in D[b]["models"][m]["orig"]] for m in models], float)
    E = np.array([[(x is False) for x in D[b]["models"][m]["plat"]] for m in models], float); return M, E, (st == "revised") | (st == "rejected")
DATA = {b: mats(b) for b in D}
def cv(X): return X @ X.T / X.shape[1] - np.outer(X.mean(1), X.mean(1))
def parts(M, E, F):
    eta = F.mean(); cm, ce = cv(M), cv(E)
    if eta in (0, 1): z = np.zeros((J, J)); return cm, ce, z, z
    Dm = M[:, F].mean(1) - M[:, ~F].mean(1); de = E[:, F].mean(1) - E[:, ~F].mean(1); bet = eta * (1 - eta) * (np.outer(Dm, Dm) - np.outer(de, de)); wit = eta * (cv(M[:, F]) - cv(E[:, F]))
    return cm, ce, bet, wit
SETS = {"arithmetic": [b for b in D if GROUP[b] == "arithmetic"], "logic and tables": [b for b in D if GROUP[b] == "logic and tables"], "reading (answer strings)": [b for b in D if GROUP[b].startswith("reading")],
        "11 sets with one answer": [b for b in D if not GROUP[b].startswith("reading")], "all 14": list(D)}
def summary(cols=None):
    o = {}; P = {}
    for b, (M, E, F) in DATA.items():
        c = cols[b] if cols else slice(None); P[b] = parts(M[:, c], E[:, c], F[c])
    for g, bs in SETS.items():
        cm = sum(P[b][0][iu] for b in bs); ce = sum(P[b][1][iu] for b in bs); bet = sum(P[b][2][iu] for b in bs); wit = sum(P[b][3][iu] for b in bs)
        o[g] = dict(share=1 - ce.sum() / cm.sum(), share_cross_lab=1 - ce[xl].sum() / cm[xl].sum(), between=bet.sum() / cm.sum(), within=wit.sum() / cm.sum(), check=float(np.abs(cm - ce - bet - wit).max()))
        # one pooled test set for the correlation
        Mp = np.concatenate([DATA[b][0][:, cols[b]] if cols else DATA[b][0] for b in bs], 1); Ep = np.concatenate([DATA[b][1][:, cols[b]] if cols else DATA[b][1] for b in bs], 1)
        with np.errstate(all="ignore"): o[g]["phi_m"] = float(np.nanmean(np.corrcoef(Mp)[iu])); o[g]["phi_e"] = float(np.nanmean(np.corrcoef(Ep)[iu]))
        o[g]["err_m"] = float(Mp.mean()); o[g]["err_e"] = float(Ep.mean())
    return o
pt = summary(); rng = np.random.default_rng(5); B = []
for t in range(1000): B.append(summary({b: rng.integers(0, DATA[b][0].shape[1], DATA[b][0].shape[1]) for b in DATA}))
OUT = {"models": models, "labs": labs, "pairs": int(len(iu[0])), "cross_lab_pairs": int(xl.sum()), "groups": {}}
print(f"17 models from {len(set(labs))} labs; {len(iu[0])} pairs ({int(xl.sum())} cross-lab)")
for g, bs in SETS.items():
    n = sum(DATA[b][0].shape[1] for b in bs); fl = sum(int(DATA[b][2].sum()) for b in bs); ci = lambda k: [float(np.nanquantile([x[g][k] for x in B], q)) for q in (0.025, 0.975)]
    OUT["groups"][g] = dict(sets=len(bs), items=n, flawed=fl, **{k: [float(pt[g][k])] + ci(k) for k in ("share", "share_cross_lab", "between", "within", "phi_m", "phi_e", "err_m", "err_e")})
    print(f"{g:26s} {len(bs):2d} sets, {n:4d} items, {fl:3d} flawed ({100 * fl / n:4.1f}%) | error {100 * pt[g]['err_m']:4.1f}% -> {100 * pt[g]['err_e']:4.1f}% | key's share of error covariance {100 * pt[g]['share']:5.1f}% [{100 * ci('share')[0]:.1f}, {100 * ci('share')[1]:.1f}]"
          f" (cross-lab {100 * pt[g]['share_cross_lab']:.1f}%) = between {100 * pt[g]['between']:.1f}% + within {100 * pt[g]['within']:.1f}% | mean error correlation {pt[g]['phi_m']:.3f} [{ci('phi_m')[0]:.3f}, {ci('phi_m')[1]:.3f}] -> {pt[g]['phi_e']:.3f} [{ci('phi_e')[0]:.3f}, {ci('phi_e')[1]:.3f}]; exactness {pt[g]['check']:.1e}")
# n_eff of the 17 models as test-takers, before and after cleaning
for g in ("11 sets with one answer", "all 14"):
    k = J; OUT["groups"][g]["neff_m"] = k / (1 + (k - 1) * pt[g]["phi_m"]); OUT["groups"][g]["neff_e"] = k / (1 + (k - 1) * pt[g]["phi_e"])
    print(f"   {g}: the 17 models count as {OUT['groups'][g]['neff_m']:.2f} independent test-takers against the original key and {OUT['groups'][g]['neff_e']:.2f} after cleaning")
# wrong keys alone: rejected (ill-posed) questions removed from the item set under both targets
def variant(drop, cols=None):
    o = {}
    for g, bs in SETS.items():
        cm = ce = 0; nf = 0; nn = 0
        for b in bs:
            st = np.array(D[b]["status"]); M_, E_, F_ = DATA[b]
            if cols is not None: st = st[cols[b]]; M_ = M_[:, cols[b]]; E_ = E_[:, cols[b]]; F_ = F_[cols[b]]
            keep = st != drop; nf += int((F_ & keep).sum()); nn += int(keep.sum())
            if keep.sum() == 0: continue
            cm = cm + cv(M_[:, keep])[iu] * keep.sum(); ce = ce + cv(E_[:, keep])[iu] * keep.sum()
        o[g] = dict(items=nn, flawed=nf, share=float(1 - ce.sum() / cm.sum()))
    return o
OUT["revised keys only (rejected questions removed)"] = variant("rejected")
vb = [variant("rejected", {b: rng.integers(0, DATA[b][0].shape[1], DATA[b][0].shape[1]) for b in DATA}) for _ in range(500)]
for g in SETS: OUT["revised keys only (rejected questions removed)"][g]["ci"] = [float(np.nanquantile([x[g]["share"] for x in vb], q)) for q in (0.025, 0.975)]
print("revised keys only, 95% intervals: " + "; ".join(f"{g}: [{100 * v['ci'][0]:.1f}, {100 * v['ci'][1]:.1f}]" for g, v in OUT["revised keys only (rejected questions removed)"].items())); OUT["rejected questions only (revised keys removed)"] = variant("revised")
for nm in ("revised keys only (rejected questions removed)", "rejected questions only (revised keys removed)"):
    print(nm + ": " + "; ".join(f"{g}: {v['flawed']} flawed of {v['items']}, share {100 * v['share']:.1f}%" for g, v in OUT[nm].items()))
json.dump(OUT, open((_R + "/work/fix/plat_root2.json"), "w"), indent=1)
