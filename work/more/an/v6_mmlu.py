"""(2026-11-24) Version 6 of the paper: MMLU numbers with the source-settled keys (more/s1/s1_verdicts.json) next to MMLU-Redux and the blind crowd check.
5,406 questions; 79 HELM models and twelve frontier models at their lowest reasoning setting (data loading as in fix/mmlu_consensus.py).
  counts     questions on which all twelve give one answer that is not the key: re-keyed by MMLU-Redux, source verdicts, crowd verdicts, cross-table
  whose      questions two models both miss by the original key (an answer without a letter is a miss, as in more/reason/x6_an12.py):
             share whose key is wrong by MMLU-Redux, and with the source-settled keys, by accuracy of the pair
  phi        mean error correlation of the frontier pairs by the original key, by MMLU-Redux's key, and with the source-settled keys as well
             (the one question whose key is wrong and that has no fully right option is void under the last)
  covshare   share of the measured error covariance (sum over pairs) that disappears when the keys are corrected
  forced     the correlation that wrong keys alone force on models that err independently given whether the key is wrong (Eq. forced)
  unan       at least k of twelve give one answer that is not the key: share whose key is known to be wrong (the six open questions left out)
  allmiss    questions that all twelve miss by the fully corrected key, and their share of the error covariance of frontier pairs
Intervals: 1,000 resamples of the questions.   usage: python3 -I v6_mmlu.py [NB]   (writes an/v6_mmlu.json)"""
import os as _os
_R = _os.path.dirname(_os.path.abspath(__file__))
while not _os.path.exists(_os.path.join(_R, ".repo_root")) and _os.path.dirname(_R) != _R: _R = _os.path.dirname(_R)
import sys, json, re, numpy as np
NB = int(sys.argv[1]) if len(sys.argv) > 1 else 1000; rng = np.random.default_rng(20261124)
F = (_R + "/work/fix"); src = open(f"{F}/mmlu_consensus.py").read(); exec(src[src.index("D = (_R + \"/work/story\")"):src.index("def stats(cols):")])
CHH = Hn["choice"]; ALL = np.vstack([CHH, CH]); nH = CHH.shape[0]; M = ALL.shape[0]; isF = np.arange(M) >= nH
cons = np.array([np.bincount(CH[:, i][CH[:, i] >= 0], minlength=4).argmax() for i in range(N)]); ncons = np.array([np.sum(CH[:, i] == cons[i]) for i in range(N)])
u12 = (ncons == 12) & (cons != key); disp = u12 & ~rekeyed; byn = {r["n"]: k for k, r in enumerate(ROWS)}
s1 = json.load(open((_R + "/work/more/s1/s1_verdicts.json"))); srcwrong = np.zeros(N, bool); srcmodels = np.zeros(N, bool); srcflawed = np.zeros(N, bool); srcopen = np.zeros(N, bool)
for r in s1["rows"]:
    k = byn[r["n"]]; assert disp[k], r["n"]
    if r["verdict"] == "models": srcwrong[k] = srcmodels[k] = True
    elif r["verdict"] == "flawed": srcwrong[k] = srcflawed[k] = True
    elif r["verdict"] == "open": srcopen[k] = True
    else: raise SystemExit("unexpected verdict " + r["verdict"])
r6 = json.load(open(f"{F}/qa_mmlu_r6.json")); ov = np.zeros(N, bool); up = np.zeros(N, bool)
for q in r6["readings"]["all labels"]["overturned_list"]: ov[byn[q]] = True
for q in r6["readings"]["all labels"]["upheld_list"]: up[byn[q]] = True
und = disp & ~ov & ~up; wrongS = rekeyed | srcwrong; cor3 = cor.copy(); cor3[srcmodels] = cons[srcmodels]; live3 = ~srcflawed
OUT = {"counts": dict(questions=int(N), rekeyed=int(rekeyed.sum()), unanimous=int(u12.sum()), unanimous_rekeyed=int((u12 & rekeyed).sum()), unanimous_rekeyed_to_models=int((u12 & rekeyed & (cons == cor)).sum()),
                      disputed=int(disp.sum()), src_wrong=int(srcwrong.sum()), src_models_right=int(srcmodels.sum()), src_no_right_option=int(srcflawed.sum()), src_upheld=int(s1.get("key_upheld", 0)), src_open=int(srcopen.sum()),
                      src_by_basis=s1["basis"], crowd_overturned=int(ov.sum()), crowd_upheld=int(up.sum()), crowd_undecided=int(und.sum()),
                      crowd_overturned_src_wrong=int((ov & srcwrong).sum()), crowd_overturned_src_open=int((ov & srcopen).sum()), crowd_upheld_src_wrong=int((up & srcwrong).sum()), crowd_undecided_src_wrong=int((und & srcwrong).sum()), crowd_undecided_src_open=int((und & srcopen).sum()),
                      unanimous_settled=int((u12 & (rekeyed | srcwrong)).sum()) + int(s1.get("key_upheld", 0)), unanimous_wrong=int((u12 & wrongS).sum()), unanimous_models_right=int((u12 & rekeyed & (cons == cor)).sum() + srcmodels.sum()),
                      known_wrong=int(wrongS.sum()), known_wrong_found_by_unanimity=int((u12 & wrongS).sum()), helm_n=int(nH))}
print(OUT["counts"])
acc0 = (ALL == cor[None]).mean(1); ia, ib = np.triu_indices(M, 1); ff = isF[ia] & isF[ib]; hh = (~isF[ia]) & (~isF[ib])
G_ = {"frontier": ff, "helm80": hh & (acc0[ia] >= .8) & (acc0[ib] >= .8), "helm7080": hh & (acc0[ia] >= .7) & (acc0[ib] >= .7) & (acc0[ia] < .8) & (acc0[ib] < .8), "helm70": hh & (acc0[ia] < .7) & (acc0[ib] < .7)}
nag = np.array([max(np.sum(CH[:, i] == o) if o != key[i] else 0 for o in range(4)) for i in range(N)])
Mo = (ALL != key[None]).astype(float); Ec = (ALL != cor[None]).astype(float); Ec3 = (ALL != cor3[None]).astype(float); nwrong3 = Ec3[isF].sum(0)
def covm(E, wf):
    W = wf.sum(); mu = (E * wf).sum(1) / W; X = E - mu[:, None]; return (X * wf) @ X.T / W
def phis(C): s = np.sqrt(np.clip(np.diag(C), 1e-12, None)); return C / np.outer(s, s)
def mm(w):
    o = {}; wf = w.astype(float); W = wf.sum(); Co = covm(Mo, wf); Cc = covm(Ec, wf); w3 = wf * live3; C3 = covm(Ec3, w3)
    for nm, C in (("orig", Co), ("redux", Cc), ("sources", C3)):
        R = phis(C)
        for g, m in G_.items(): o[f"phi_{nm}|{g}"] = float(R[ia, ib][m].mean())
        o["phi_" + nm] = float(R[ia, ib][ff].mean()); o["phi_" + nm + "_helm80"] = float(R[ia, ib][G_["helm80"]].mean())
    for g, m in G_.items():
        a = ia[m]; b = ib[m]; both = Mo[a] * Mo[b]; nb = both @ wf; same = both * (ALL[a] == ALL[b]) * (ALL[a] >= 0)
        o[f"both|{g}"] = float(nb.mean() * N / W); o[f"same_share|{g}"] = float(((same @ wf) / nb).mean())
        o[f"keywrong_redux|{g}"] = float(((both * rekeyed) @ wf / nb).mean()); o[f"keywrong_sources|{g}"] = float(((both * wrongS) @ wf / nb).mean()); o[f"keywrong_crowd|{g}"] = float(((both * (rekeyed | ov)) @ wf / nb).mean())
        o[f"keywrong_upper|{g}"] = float(((both * (wrongS | srcopen)) @ wf / nb).mean())
        o[f"covshare_redux|{g}"] = float(1 - Cc[ia, ib][m].sum() / Co[ia, ib][m].sum()); o[f"covshare_sources|{g}"] = float(1 - C3[ia, ib][m].sum() / Co[ia, ib][m].sum())
    for nm, wrong in (("redux", rekeyed), ("sources", wrongS)):
        eta = (wrong * wf).sum() / W; mF = (Mo * (wrong * wf)).sum(1) / (wrong * wf).sum(); m0 = (Mo * ((~wrong) * wf)).sum(1) / ((~wrong) * wf).sum(); mb = (Mo * wf).sum(1) / W; d = mF - m0
        Fc = eta * (1 - eta) * np.outer(d, d) / np.outer(np.sqrt(mb * (1 - mb)), np.sqrt(mb * (1 - mb)))
        for g, m in G_.items(): o[f"forced_{nm}|{g}"] = float(Fc[ia, ib][m].mean())
        o[f"forced_{nm}"] = float(Fc[ia, ib][ff].mean()); o[f"forced_{nm}_helm80"] = float(Fc[ia, ib][G_["helm80"]].mean()); o[f"forced_{nm}_helm70"] = float(Fc[ia, ib][G_["helm70"]].mean()); o[f"eta_{nm}"] = 100 * float(eta)
        o[f"errflawed_{nm}"] = 100 * float(mF[isF].mean()); o[f"errsound_{nm}"] = 100 * float(m0[isF].mean()); o[f"forced_share_{nm}"] = o[f"forced_{nm}"] / o["phi_orig"]
        o[f"errflawed_{nm}_helm80"] = 100 * float(mF[~isF][acc0[~isF] >= .8].mean()); o[f"errsound_{nm}_helm80"] = 100 * float(m0[~isF][acc0[~isF] >= .8].mean())
    wk = wf * (~srcopen)
    for k in (2, 4, 6, 8, 10, 12): mk = nag >= k; o[f"unan{k}_n"] = float((mk * wk).sum() * N / W); o[f"unan{k}"] = float((wrongS * mk * wk).sum() / max((mk * wk).sum(), 1e-9))
    # questions all twelve miss by the fully corrected key: share of the frontier's error covariance (centred cross-products on those questions)
    Ef = Ec3[isF]; mu = (Ef * w3).sum(1) / w3.sum(); Z = Ef - mu[:, None]; i2, j2 = np.triu_indices(Ef.shape[0], 1); tot = ((Z * w3) @ Z.T)[i2, j2].sum()
    for m_ in (12, 9):
        sel = (nwrong3 >= m_) & live3; o[f"allmiss{m_}_n"] = float((sel * wf).sum() * N / W); o[f"allmiss{m_}_covshare"] = float(((Z * (w3 * sel)) @ Z.T)[i2, j2].sum() / tot)
    return o
M0 = mm(np.ones(N, int)); MB = [mm(np.bincount(rng.integers(0, N, N), minlength=N)) for _ in range(NB)]
OUT["est"] = M0; OUT["ci"] = {k: [float(np.nanquantile([b[k] for b in MB], 0.025)), float(np.nanquantile([b[k] for b in MB], 0.975))] for k in M0}
OUT["pairs"] = {g: int(m.sum()) for g, m in G_.items()}; OUT["frontier_acc_orig"] = [100 * float((ALL == key[None])[isF].mean(1).min()), 100 * float((ALL == key[None])[isF].mean(1).max())]
OUT["frontier_acc_sources"] = [100 * float(1 - Ec3[isF][:, live3].mean(1).max()), 100 * float(1 - Ec3[isF][:, live3].mean(1).min())]
# the 35 disputed questions one by one: crowd verdict and source verdict
OUT["disputed"] = [dict(n=int(ROWS[k]["n"]), subject=ROWS[k]["subject"], crowd=("overturned" if ov[k] else "upheld" if up[k] else "undecided"), source=("wrong" if srcwrong[k] else "open")) for k in np.flatnonzero(disp)]
x12 = json.load(open((_R + "/work/more/reason/x6_an12_low.json")))["low"]
print("check against x6_an12_low.json (twelve models, low): keywrong_redux", round(M0["keywrong_redux|frontier"], 4), round(x12["keywrong_redux"][0], 4), "| keywrong_sources", round(M0["keywrong_sources|frontier"], 4), round(x12["keywrong_sources"][0], 4), "| joint", round(M0["both|frontier"], 2), round(x12["joint"][0], 2))
json.dump(OUT, open((_R + "/work/more/an/v6_mmlu.json"), "w"), indent=1)
for k, v in M0.items(): print(f"   {k:34s} {v:.4f}  [{OUT['ci'][k][0]:.4f}, {OUT['ci'][k][1]:.4f}]")
print(OUT["pairs"], OUT["frontier_acc_orig"], OUT["frontier_acc_sources"])
