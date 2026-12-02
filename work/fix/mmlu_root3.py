"""(2026-11-23) The root on MMLU with frontier models of three labs. 79 HELM models plus twelve current models (four
each from Anthropic, Google and OpenAI; lowest reasoning setting each API accepts) on 5,406 MMLU-Redux items (85 re-keyed).
m = error against the original key, e = error against the corrected key. For groups of pairs: the share of measured error covariance
that disappears when the keys are fixed, observed and by the single-rate formula, with item-bootstrap intervals. New here: same-lab
against cross-lab frontier pairs (share and error correlation), the formula on pairs that include a Gemini or GPT model, the trend
with the pair's error rate, and who repeats the old key.
usage: python3 -I mmlu_root3.py   (writes mmlu_root3.json)"""
import os as _os
_R = _os.path.dirname(_os.path.abspath(__file__))
while not _os.path.exists(_os.path.join(_R, ".repo_root")) and _os.path.dirname(_R) != _R: _R = _os.path.dirname(_R)
import json, re, numpy as np
from scipy.stats import spearmanr
D = (_R + "/work/story"); ROWS = [json.loads(l) for l in open(f"{D}/mmlu_items_S.jsonl")]; pos = {f"m{r['n']}": k for k, r in enumerate(ROWS)}
key = np.array([r["key"] for r in ROWS]); cor = np.array([r["corrected"] for r in ROWS]); fix0 = key != cor; N = len(ROWS)
def letter(t):
    t = (t or "").strip()
    if len(t) == 1 and t in "ABCD": return t
    m = re.findall(r"\b([ABCD])\b", t); return m[-1] if m else None
FR = [("haiku", "Claude Haiku 5.5", "Anthropic"), ("sonnet", "Claude Sonnet 5.5", "Anthropic"), ("opus", "Claude Opus 5.5", "Anthropic"), ("fable", "Claude Fable 5.2", "Anthropic"),
      ("g_carbon", "Gemini 4 Carbon", "Google"), ("g_argon", "Gemini 4 Argon", "Google"), ("g_hydrogen", "Gemini 4 Hydrogen", "Google"), ("g_flash38", "Gemini 3.8 Flash", "Google"),
      ("o_astra", "GPT-6.2 Astra", "OpenAI"), ("o_sol", "GPT-6.2 Sol", "OpenAI"), ("o_terra", "GPT-6.1 Terra", "OpenAI"), ("o_luna", "GPT-6 Luna", "OpenAI")]
CH = []; keepf = []
for lab, nm, org in FR:
    try: ans = {o["custom_id"]: o for o in map(json.loads, open(f"{D}/frontier/{lab}.jsonl"))}
    except FileNotFoundError: print("missing", lab); continue
    try: ans.update({o["custom_id"]: o for o in map(json.loads, open(f"{D}/frontier/{lab}_r.jsonl")) if letter(o.get("text"))})
    except FileNotFoundError: pass
    c = np.full(N, -1)
    for cid, o in ans.items():
        L = letter(o.get("text")); c[pos[cid]] = -1 if L is None else "ABCD".index(L)
    if (c >= 0).mean() < 0.99: print(f"incomplete: {lab} ({(c >= 0).sum()} of {N} answers) - left out"); continue
    CH.append(c); keepf.append((lab, nm, org))
CH = np.array(CH); FRN = [x[1] for x in keepf]; ORG = np.array([x[2] for x in keepf]); nF = len(keepf)
H = np.load(f"{D}/mmlu_errors_S.npz"); hm = [str(x) for x in H["models"]]; Eo0 = np.vstack([H["E_o"], CH != key]).astype(float); Ec0 = np.vstack([H["E_c"], CH != cor]).astype(float)
models = hm + FRN; nH = len(hm); J = len(models); acc0 = 1 - Ec0.mean(1); top = np.array([k for k in range(nH) if acc0[k] >= 0.80]); fr = np.arange(nH, J); iu = np.triu_indices(J, 1); a_, b_ = iu
lab_of = np.array([""] * nH + list(ORG)); isf = lambda x: x >= nH; new = np.array([False] * nH + [o != "Anthropic" for o in ORG])
GM = {"HELM, both at least 80% right": np.isin(a_, top) & np.isin(b_, top), "frontier x HELM top": (np.isin(a_, top) & isf(b_)), "frontier x frontier": isf(a_) & isf(b_),
      "frontier, same lab": isf(a_) & isf(b_) & (lab_of[a_] == lab_of[b_]), "frontier, different labs": isf(a_) & isf(b_) & (lab_of[a_] != lab_of[b_]),
      "frontier pairs with a Gemini or GPT model": isf(a_) & isf(b_) & (new[a_] | new[b_]), "Gemini or GPT x HELM top": np.isin(a_, top) & new[b_], "all pairs": np.ones(len(a_), bool)}
for o in sorted(set(ORG)): GM[f"{o} pairs"] = isf(a_) & isf(b_) & (lab_of[a_] == o) & (lab_of[b_] == o)
def analyse(Eo, Ec, fix):
    n = Eo.shape[1]; eta = fix.mean(); mo, mc = Eo.mean(1), Ec.mean(1); Co = Eo @ Eo.T / n - np.outer(mo, mo); Cc = Ec @ Ec.T / n - np.outer(mc, mc)
    k = 1 - Eo[:, fix].mean(1); q = Ec[:, fix].mean(1); pred = eta * (np.outer(1 - k, 1 - k) - np.outer(q, q)) - (np.outer(mo, mo) - np.outer(mc, mc)); d = (Co - Cc)[iu]; o = {}
    binp = eta * (1 - eta) * np.outer(1 - 2 * mc, 1 - 2 * mc)
    for g, m in GM.items(): o[g] = (d[m].sum() / Co[iu][m].sum(), pred[iu][m].sum() / Co[iu][m].sum(), binp[iu][m].sum() / Co[iu][m].sum()) if m.any() else (np.nan, np.nan, np.nan)
    o["r two-class"] = np.corrcoef(binp[iu], d)[0, 1]
    o["share diff labs - same"] = o["frontier, different labs"][0] - o["frontier, same lab"][0]
    sd = np.sqrt(np.clip(np.diag(Cc), 1e-12, None)); R = Cc / np.outer(sd, sd); r = R[iu]; sdo = np.sqrt(np.clip(np.diag(Co), 1e-12, None)); Ro = (Co / np.outer(sdo, sdo))[iu]
    o["phi same lab"] = r[GM["frontier, same lab"]].mean(); o["phi different labs"] = r[GM["frontier, different labs"]].mean(); o["phi same - different"] = o["phi same lab"] - o["phi different labs"]
    o["phi orig same lab"] = Ro[GM["frontier, same lab"]].mean(); o["phi orig different labs"] = Ro[GM["frontier, different labs"]].mean()
    o["phi frontier x HELM top"] = r[GM["frontier x HELM top"]].mean(); o["phi HELM top"] = r[GM["HELM, both at least 80% right"]].mean()
    for lab in sorted(set(ORG)): o[f"phi {lab}"] = r[GM[f"{lab} pairs"]].mean()
    ff = GM["frontier x frontier"]; sh = d[ff] / Co[iu][ff]; gm = np.sqrt(mc[a_[ff]] * mc[b_[ff]]); o["spearman share vs error"] = spearmanr(gm, sh).correlation
    o["r"] = np.corrcoef(pred[iu], d)[0, 1]; nw = new[a_] | new[b_]; o["r new"] = np.corrcoef(pred[iu][nw], d[nw])[0, 1]
    return o, dict(Co=Co, Cc=Cc, pred=pred, k=k, q=q, mo=mo, mc=mc, eta=eta, R=R)
pt, X = analyse(Eo0, Ec0, fix0); rng = np.random.default_rng(3); B = []
for b in range(1000):
    c = rng.integers(0, N, N); B.append(analyse(Eo0[:, c], Ec0[:, c], fix0[c])[0])
ci = lambda f_: [float(np.nanquantile([f_(b) for b in B], x)) for x in (0.025, 0.975)]
OUT = {"items": N, "rekeyed": int(fix0.sum()), "eta": float(fix0.mean()), "frontier": FRN, "labs": list(ORG), "groups": {}, "scalars": {}}
print(f"{N} items, {int(fix0.sum())} re-keyed; {nF} frontier models: {FRN}")
for g in GM:
    OUT["groups"][g] = dict(pairs=int(GM[g].sum()), observed=[float(pt[g][0])] + ci(lambda b: b[g][0]), predicted=[float(pt[g][1])] + ci(lambda b: b[g][1]), two_class=float(pt[g][2]))
    print(f"   {g:44s} pairs {int(GM[g].sum()):4d}: observed {100 * pt[g][0]:5.1f}% [{100 * OUT['groups'][g]['observed'][1]:.1f}, {100 * OUT['groups'][g]['observed'][2]:.1f}]; formula {100 * pt[g][1]:5.1f}%")
OUT["top_n"] = int(len(top)); OUT["helm_n"] = int(nH)
for k in [x for x in pt if x not in GM]:
    OUT["scalars"][k] = [float(pt[k])] + ci(lambda b: b[k]); print(f"   {k:44s} {pt[k]:+.3f} [{OUT['scalars'][k][1]:+.3f}, {OUT['scalars'][k][2]:+.3f}]")
OUT["scalars"]["P(share diff labs > same lab)"] = float(np.mean([b["share diff labs - same"] > 0 for b in B])); OUT["scalars"]["P(phi same > different)"] = float(np.mean([b["phi same - different"] > 0 for b in B]))
rep = X["k"] / np.clip(X["q"], 1e-9, None)
OUT["models"] = {models[j]: dict(lab=str(lab_of[j]), acc_original=float(1 - Eo0[j].mean()), acc_corrected=float(acc0[j]), k=float(X["k"][j]), q=float(X["q"][j]), repeats_old_key=float(rep[j]), n_unparsed=int((CH[j - nH] < 0).sum())) for j in range(nH, J)}
OUT["helm_median_repeat"] = float(np.median(rep[:nH])); OUT["helm_top_median_repeat"] = float(np.median(rep[top]))
print("   models (accuracy on the original / corrected key; share of errors on re-keyed questions that equal the old key; unparsed):")
for j in range(nH, J): print(f"      {models[j]:20s} {lab_of[j]:10s} {100 * (1 - Eo0[j].mean()):.1f} / {100 * acc0[j]:.1f}   {rep[j]:.2f}   {int((CH[j - nH] < 0).sum())}")
print(f"   HELM median share that repeats the old key {np.median(rep[:nH]):.2f}; new models above it: {int(sum(rep[j] > np.median(rep[:nH]) for j in range(nH, J) if new[j]))} of {int(new.sum())}")
# frontier error correlation matrix (corrected keys) and the per-pair shares
f0 = nH; OUT["phi_matrix"] = [[float(X["R"][f0 + i, f0 + j]) for j in range(nF)] for i in range(nF)]
ff = GM["frontier x frontier"]; d = (X["Co"] - X["Cc"])[iu]; OUT["pairs"] = [dict(a=models[i], b=models[j], same_lab=bool(lab_of[i] == lab_of[j]), share=float(d_ / c_), predicted=float(p_ / c_), phi=float(X["R"][i, j]), gm_err=float(np.sqrt(X["mc"][i] * X["mc"][j])))
                                                                              for i, j, d_, c_, p_ in zip(a_[ff], b_[ff], d[ff], X["Co"][iu][ff], X["pred"][iu][ff])]
# out of sample, as in mmlu_root2: rates from one half of the re-keyed questions, effect of the other half
fi_ = np.where(fix0)[0]; unfl = ~fix0; c0 = Ec0[:, unfl].mean(1); rs_all = []; grp = {g: [] for g in GM}
for b in range(200):
    p_ = rng.permutation(len(fi_)); FA, FB = fi_[p_[: len(fi_) // 2]], fi_[p_[len(fi_) // 2:]]
    kA = 1 - Eo0[:, FA].mean(1); qA = Ec0[:, FA].mean(1); keep = unfl.copy(); keep[FB] = True; nB = keep.sum(); etaB = len(FB) / nB
    mo = Eo0[:, keep].mean(1); mc = Ec0[:, keep].mean(1); Co = Eo0[:, keep] @ Eo0[:, keep].T / nB - np.outer(mo, mo); Cc = Ec0[:, keep] @ Ec0[:, keep].T / nB - np.outer(mc, mc)
    mp = (1 - etaB) * c0 + etaB * (1 - kA); ep = (1 - etaB) * c0 + etaB * qA; pred = etaB * (np.outer(1 - kA, 1 - kA) - np.outer(qA, qA)) - (np.outer(mp, mp) - np.outer(ep, ep))
    rs_all.append(np.corrcoef(pred[iu], (Co - Cc)[iu])[0, 1])
    for g, m in GM.items(): grp[g].append(((Co - Cc)[iu][m].sum() / Co[iu][m].sum(), pred[iu][m].sum() / Co[iu][m].sum()))
OUT["out_of_sample"] = dict(r=[float(np.mean(rs_all)), float(np.quantile(rs_all, 0.025)), float(np.quantile(rs_all, 0.975))], groups={g: dict(observed=float(np.mean([x[0] for x in v])), predicted=float(np.mean([x[1] for x in v]))) for g, v in grp.items()})
print(f"   out of sample (200 splits of the re-keyed questions): r = {np.mean(rs_all):.3f} [{np.quantile(rs_all, 0.025):.3f}, {np.quantile(rs_all, 0.975):.3f}]; " + "; ".join(f"{g}: {100 * v['observed']:.1f}% vs {100 * v['predicted']:.1f}%" for g, v in OUT["out_of_sample"]["groups"].items() if g.startswith("frontier")))
# contested corrections dropped (as in mmlu_root2)
t20 = np.argsort(-acc0[:nH])[:20]; fi = np.where(fix0)[0]; old = (Eo0[t20][:, fi] == 0).sum(0); nw_ = (Ec0[t20][:, fi] == 0).sum(0); cont = fi[old > nw_]; keep = np.ones(N, bool); keep[cont] = False; ad, _ = analyse(Eo0[:, keep], Ec0[:, keep], fix0[keep])
Ec_b = Ec0.copy(); Ec_b[:, cont] = Eo0[:, cont]; fb = fix0.copy(); fb[cont] = False; bd_, _ = analyse(Eo0, Ec_b, fb); OUT["contested_old_key_right"] = {g: float(bd_[g][0]) for g in GM}; OUT["contested_n"] = int(len(cont))
OUT["contested_dropped"] = {g: float(ad[g][0]) for g in GM}; print(f"   contested corrections dropped ({len(cont)}): frontier x frontier {100 * ad['frontier x frontier'][0]:.1f}%, same lab {100 * ad['frontier, same lab'][0]:.1f}%, different labs {100 * ad['frontier, different labs'][0]:.1f}%")
# the trend with the pair's error rate over all pairs (the bins of Figure 4a) and the fitted slope, as in mmlu_root2
p_ = X["mc"]; gm = np.sqrt(p_[iu[0]] * p_[iu[1]]); dd = (X["Co"] - X["Cc"])[iu]; pr = X["pred"][iu]; share = dd / X["Co"][iu]; okp = (share > 0) & (share < 1) & (X["Co"][iu] > 0)
xx = np.log(gm[okp] / X["eta"]); yy = np.log(share[okp] / (1 - share[okp])); sl, ic = np.polyfit(xx, yy, 1); ms = []
for b in range(500):
    w = np.bincount(rng.integers(0, J, J), minlength=J).astype(float); ww = (w[iu[0]] * w[iu[1]])[okp]
    if ww.sum() > 0: ms.append(np.polyfit(xx, yy, 1, w=np.sqrt(ww))[0])
bins = np.quantile(gm / X["eta"], np.linspace(0, 1, 9)); OUT["phase"] = dict(pairs=int(okp.sum()), of=int(len(share)), slope=float(sl), intercept=float(ic), ci_models=[float(np.quantile(ms, 0.025)), float(np.quantile(ms, 0.975))], r=float(np.corrcoef(xx, yy)[0, 1]), bins=[])
for a, b in zip(bins[:-1], bins[1:]):
    m = (gm / X["eta"] >= a) & (gm / X["eta"] <= b); OUT["phase"]["bins"].append([float(np.median(gm[m] / X["eta"])), float(dd[m].sum() / X["Co"][iu][m].sum()), float(pr[m].sum() / X["Co"][iu][m].sum()), int(m.sum())])
OUT["group_x"] = {g: float(np.median(gm[m] / X["eta"])) for g, m in GM.items() if m.any()}; OUT["n_models"] = int(J); OUT["n_pairs"] = int(len(iu[0]))
dsign = dd < 0; OUT["sign"] = dict(pairs=int(len(dd)), key_hides=int(dsign.sum()), sign_predicted=float(np.mean((pr < 0) == dsign)), base_rate=float(1 - dsign.mean()), single_min=float(100 * (X["mo"] - X["mc"]).min()), single_max=float(100 * (X["mo"] - X["mc"]).max()))
OUT["attractor_r"] = float(np.corrcoef(acc0, rep)[0, 1]); io, ifb = models.index("Claude Opus 5.5"), models.index("Claude Fable 5.2"); so_ = np.sqrt(np.diag(X["Co"])); OUT["opus_fable"] = dict(original=float(X["Co"][io, ifb] / (so_[io] * so_[ifb])), corrected=float(X["R"][io, ifb]))
best2 = np.argsort(-acc0)[:2]; OUT["best_pair"] = dict(models=[models[i] for i in best2], original=float(X["Co"][best2[0], best2[1]] / (so_[best2[0]] * so_[best2[1]])), corrected=float(X["R"][best2[0], best2[1]]))
close = np.abs(acc0[iu[0]] - acc0[iu[1]]) < 0.01; ao = 1 - Eo0.mean(1); flip_ = close & (np.sign(ao[iu[0]] - ao[iu[1]]) != np.sign(acc0[iu[0]] - acc0[iu[1]])); OUT["reorder"] = dict(close_pairs=int(close.sum()), reordered=int(flip_.sum()))
print(f"   sign: re-keying raises the covariance for {int(dsign.sum())} of {len(dd)} pairs; formula right for {100 * OUT['sign']['sign_predicted']:.1f}%, always-fall rule {100 * OUT['sign']['base_rate']:.1f}%; k/q against accuracy r = {OUT['attractor_r']:.2f}; Opus-Fable {OUT['opus_fable']}; best pair {OUT['best_pair']}; reorder {OUT['reorder']}; two-class r = {pt['r two-class']:.2f}")
print(f"   phase: logit(share) = {ic:.2f} {sl:+.2f} log(p/eta) over {int(okp.sum())} of {len(share)} pairs, slope interval (models resampled) [{OUT['phase']['ci_models'][0]:.2f}, {OUT['phase']['ci_models'][1]:.2f}]; group positions {dict((g, round(v, 1)) for g, v in OUT['group_x'].items() if g.startswith(('frontier', 'HELM')))}")
json.dump(OUT, open((_R + "/work/fix/mmlu_root3.json"), "w"), indent=1)
