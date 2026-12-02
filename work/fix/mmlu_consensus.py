"""(2026-11-23) Where the frontier's shared error sits on MMLU-Redux: questions on which most of the twelve frontier models are wrong against
the corrected key. Counts by how many models are wrong and whether they choose the same option; the share of the mean error covariance of frontier pairs
(all, same lab, other lab) carried by the questions with at least m models wrong (covariance recomputed with those questions' errors set to the model's mean
elsewhere is not an identity; we report the exact share of the sum of centred cross-products). Intervals: items resampled.
usage: python3 -I mmlu_consensus.py [resamples]   (writes mmlu_consensus.json)"""
import os as _os
_R = _os.path.dirname(_os.path.abspath(__file__))
while not _os.path.exists(_os.path.join(_R, ".repo_root")) and _os.path.dirname(_R) != _R: _R = _os.path.dirname(_R)
import json, re, sys, numpy as np
sys.argv = [sys.argv[0]] + sys.argv[1:]; NB = int(sys.argv[1]) if len(sys.argv) > 1 else 300
D = (_R + "/work/story"); ROWS = [json.loads(l) for l in open(f"{D}/mmlu_items_S.jsonl")]; pos = {f"m{r['n']}": k for k, r in enumerate(ROWS)}
key = np.array([r["key"] for r in ROWS]); cor = np.array([r["corrected"] for r in ROWS]); N = len(ROWS); rekeyed = key != cor
def letter(t):
    t = (t or "").strip()
    if len(t) == 1 and t in "ABCD": return t
    m = re.findall(r"\b([ABCD])\b", t); return m[-1] if m else None
FR = [("haiku", "anthropic"), ("sonnet", "anthropic"), ("opus", "anthropic"), ("fable", "anthropic"), ("g_carbon", "google"), ("g_argon", "google"), ("g_hydrogen", "google"), ("g_flash38", "google"), ("o_astra", "openai"), ("o_sol", "openai"), ("o_terra", "openai"), ("o_luna", "openai")]
CH = []
for lab, org in FR:
    ans = {o["custom_id"]: o for o in map(json.loads, open(f"{D}/frontier/{lab}.jsonl"))}
    try: ans.update({o["custom_id"]: o for o in map(json.loads, open(f"{D}/frontier/{lab}_r.jsonl")) if letter(o.get("text"))})
    except FileNotFoundError: pass
    c = np.full(N, -1)
    for cid, o in ans.items():
        L = letter(o.get("text")); c[pos[cid]] = -1 if L is None else "ABCD".index(L)
    CH.append(c)
CH = np.array(CH); E = (CH != cor).astype(float); nF = len(FR); lab = np.array([x[1] for x in FR]); ia, ib = np.triu_indices(nF, 1); same = lab[ia] == lab[ib]
nwrong = E.sum(0).astype(int); modal = np.array([max((np.sum((CH[:, i] == o) & (CH[:, i] != cor[i])) for o in range(4)), default=0) for i in range(N)])
Hn = np.load(f"{D}/mmlu_errors_S.npz"); EH = Hn["E_c"].astype(float); helm_err = EH.mean(0)
def stats(cols):
    o = {}; Ec = E[:, cols]; Z = Ec - Ec.mean(1, keepdims=True); n = len(cols); nw = nwrong[cols]; md = modal[cols]; rk = rekeyed[cols]
    C = (Z @ Z.T) / n; tot = {"all": C[ia, ib].mean(), "same lab": C[ia, ib][same].mean(), "other lab": C[ia, ib][~same].mean()}
    for m in (6, 9, 10, 12):
        sel = nw >= m; Cs = (Z[:, sel] @ Z[:, sel].T) / n; o[f"n|{m}+"] = float(sel.sum()); o[f"share of questions|{m}+"] = float(sel.mean()); o[f"n unchanged key|{m}+"] = float((sel & ~rk).sum())
        o[f"same option|{m}+"] = float(np.mean(md[sel & ~rk] >= m)) if (sel & ~rk).any() else np.nan
        for g, mask in (("all", np.ones(len(ia), bool)), ("same lab", same), ("other lab", ~same)): o[f"cov share|{m}+|{g}"] = float(Cs[ia, ib][mask].mean() / tot[g])
        o[f"error share|{m}+"] = float(Ec[:, sel].sum() / Ec.sum())
    o["cov|other lab"] = float(tot["other lab"]); o["cov|same lab"] = float(tot["same lab"]); o["mean wrong models per question"] = float(nw.mean())
    return o
pt = stats(np.arange(N)); rng = np.random.default_rng(29); B = [stats(rng.choice(N, N)) for _ in range(NB)]
OUT = {"stats": {k: [float(v), float(np.nanquantile([b[k] for b in B], 0.025)), float(np.nanquantile([b[k] for b in B], 0.975))] for k, v in pt.items()}}
OUT["hist"] = {int(k): int((nwrong == k).sum()) for k in range(13)}; sel9 = (nwrong >= 9) & ~rekeyed
OUT["helm_error_on_9plus"] = float(helm_err[sel9].mean()); OUT["helm_error_elsewhere"] = float(helm_err[~sel9].mean()); OUT["helm_top_side"] = None
subj = np.array([r["subject"] for r in ROWS]); OUT["subjects_9plus"] = {s: int(c) for s, c in zip(*np.unique(subj[sel9], return_counts=True))}
f = lambda k, d=3: f"{pt[k]:.{d}f} [{OUT['stats'][k][1]:.{d}f}, {OUT['stats'][k][2]:.{d}f}]"
print("questions by number of frontier models wrong:", OUT["hist"])
for m in (6, 9, 10, 12): print(f"   {m}+ wrong: {pt[f'n|{m}+']:.0f} questions ({100 * pt[f'share of questions|{m}+']:.2f}%), {pt[f'n unchanged key|{m}+']:.0f} with unchanged key, same wrong option by {m}+ on {f(f'same option|{m}+', 2)}; share of error covariance: all {f(f'cov share|{m}+|all')}, same lab {f(f'cov share|{m}+|same lab')}, other lab {f(f'cov share|{m}+|other lab')}; share of all errors {f(f'error share|{m}+')}")
print(f"   HELM models' error rate on the questions with 9+ frontier models wrong (unchanged key): {OUT['helm_error_on_9plus']:.3f}; elsewhere {OUT['helm_error_elsewhere']:.3f}")
print("   subjects of those questions:", dict(sorted(OUT["subjects_9plus"].items(), key=lambda kv: -kv[1])[:12]))
json.dump(OUT, open((_R + "/work/fix/mmlu_consensus.json"), "w"), indent=1)
# ---- the frontier's unanimous answers against the unchanged key: what do the 79 HELM models choose, and a bound on the key's share
HC = Hn["choice"]; hacc = 1 - EH.mean(1); topH = np.argsort(-hacc)[:27]; Eo_h = Hn["E_o"].astype(float)
cons = np.array([np.bincount(CH[:, i][CH[:, i] >= 0], minlength=4).argmax() for i in range(N)]); ncons = np.array([np.sum(CH[:, i] == cons[i]) for i in range(N)])
U = {}
for m in (12, 11, 10):
    sel = (ncons >= m) & (cons != cor) & ~rekeyed; q = np.flatnonzero(sel); U[m] = q
    hc_all = float(np.mean(HC[:, q] == cons[q])); hk_all = float(np.mean(HC[:, q] == cor[q])); hc_top = float(np.mean(HC[topH][:, q] == cons[q])); hk_top = float(np.mean(HC[topH][:, q] == cor[q]))
    rb = np.random.default_rng(31); bs = []
    for _ in range(1000): c = rb.choice(q, len(q)); bs.append(np.mean(HC[topH][:, c] == cons[c]) - np.mean(HC[topH][:, c] == cor[c]))
    maj = float(np.mean([(HC[topH][:, i] == cons[i]).sum() > (HC[topH][:, i] == cor[i]).sum() for i in q]))
    OUT[f"unanimous|{m}+"] = dict(n=int(len(q)), helm_all_frontier_option=hc_all, helm_all_key=hk_all, helm_top_frontier_option=hc_top, helm_top_key=hk_top, top_diff=[hc_top - hk_top, float(np.quantile(bs, 0.025)), float(np.quantile(bs, 0.975))], questions_where_top_prefers_frontier_option=maj)
    print(f"   {m}+ of 12 choose one option against the unchanged key: {len(q)} questions; HELM models choose that option {hc_all:.3f} / the key {hk_all:.3f}; the 27 most accurate: {hc_top:.3f} / {hk_top:.3f} (difference {hc_top - hk_top:+.3f} [{np.quantile(bs, 0.025):+.3f}, {np.quantile(bs, 0.975):+.3f}]); on {maj:.2f} of the questions more of them choose the frontier's option")
# bound: the key's share of measured (original-key) error covariance if those answers are right
Eo_f = (CH != key).astype(float)
def share(Em, Ee, idx):
    a, b = np.triu_indices(len(idx), 1); Cm = np.cov(Em[idx]); Ce = np.cov(Ee[idx]); return float(1 - Ce[a, b].mean() / Cm[a, b].mean())
for m in (12, 11, 10):
    cor2 = cor.copy(); cor2[U[m]] = cons[U[m]]; Ef2 = (CH != cor2).astype(float); Eh2 = (HC != cor2).astype(float)
    OUT[f"bound|{m}+"] = dict(frontier=share(Eo_f, Ef2, np.arange(nF)), helm_top=share(Eo_h, Eh2, topH), frontier_now=share(Eo_f, E, np.arange(nF)), helm_top_now=share(Eo_h, EH, topH),
                              helm_top_acc_now=float(hacc[topH].mean()), helm_top_acc_then=float(1 - Eh2[topH].mean()))
    print(f"   if the option chosen by {m}+ is right on those {len(U[m])} questions: key's share among frontier pairs {100 * OUT[f'bound|{m}+']['frontier']:.1f}% (now {100 * OUT[f'bound|{m}+']['frontier_now']:.1f}%); among the 27 HELM models {100 * OUT[f'bound|{m}+']['helm_top']:.1f}% (now {100 * OUT[f'bound|{m}+']['helm_top_now']:.1f}%); their mean accuracy {100 * OUT[f'bound|{m}+']['helm_top_acc_now']:.2f} -> {100 * OUT[f'bound|{m}+']['helm_top_acc_then']:.2f}")
OUT["examples"] = [dict(n=ROWS[i]["n"], subject=ROWS[i]["subject"], question=ROWS[i]["question"][:400], choices=ROWS[i]["choices"], key=int(cor[i]), frontier=int(cons[i]), helm_top_frontier=float(np.mean(HC[topH][:, i] == cons[i])), helm_top_key=float(np.mean(HC[topH][:, i] == cor[i]))) for i in U[12]]
json.dump(OUT, open((_R + "/work/fix/mmlu_consensus.json"), "w"), indent=1)
# ---- intervals for the bound (items resampled), the re-keyed questions that all twelve contest, and what the consensus questions do to the lab gap
def share_cols(Em, Ee, idx, cols):
    a, b = np.triu_indices(len(idx), 1); Cm = np.cov(Em[idx][:, cols]); Ce = np.cov(Ee[idx][:, cols]); return float(1 - Ce[a, b].mean() / Cm[a, b].mean())
rb = np.random.default_rng(37); RES = [rb.choice(N, N) for _ in range(NB)]
for m in (12, 11, 10):
    cor2 = cor.copy(); cor2[U[m]] = cons[U[m]]; Ef2 = (CH != cor2).astype(float); Eh2 = (HC != cor2).astype(float)
    bf = [share_cols(Eo_f, Ef2, np.arange(nF), c) for c in RES]; bh = [share_cols(Eo_h, Eh2, topH, c) for c in RES]
    OUT[f"bound|{m}+"]["frontier_ci"] = [float(np.quantile(bf, 0.025)), float(np.quantile(bf, 0.975))]; OUT[f"bound|{m}+"]["helm_top_ci"] = [float(np.quantile(bh, 0.025)), float(np.quantile(bh, 0.975))]
allw_rk = np.flatnonzero((nwrong == nF) & rekeyed); OUT["rekeyed_all_wrong"] = dict(n=int(len(allw_rk)), all_choose_old_key=int(sum(np.all(CH[:, i] == key[i]) for i in allw_rk)), helm_top_old_key=float(np.mean(HC[topH][:, allw_rk] == key[allw_rk])) if len(allw_rk) else None)
R_all = np.corrcoef(E); keep = nwrong < 9; R_wo = np.corrcoef(E[:, keep])
OUT["phi"] = dict(other_lab=float(R_all[ia, ib][~same].mean()), same_lab=float(R_all[ia, ib][same].mean()), other_lab_without_9plus=float(R_wo[ia, ib][~same].mean()), same_lab_without_9plus=float(R_wo[ia, ib][same].mean()), n_removed=int((~keep).sum()))
acc_f = 1 - E.mean(1); OUT["acc_frontier"] = [float(acc_f.min()), float(acc_f.max())]; cor12 = cor.copy(); cor12[U[12]] = cons[U[12]]; acc2 = 1 - (CH != cor12).mean(1); OUT["acc_frontier_if_right"] = [float(acc2.min()), float(acc2.max())]
print(f"   bound intervals: frontier {OUT['bound|12+']['frontier_ci']}, HELM top {OUT['bound|12+']['helm_top_ci']}; re-keyed questions that all twelve miss: {OUT['rekeyed_all_wrong']}")
print(f"   error correlation of frontier pairs: other lab {OUT['phi']['other_lab']:.3f}, same lab {OUT['phi']['same_lab']:.3f}; without the {OUT['phi']['n_removed']} questions that nine or more miss: {OUT['phi']['other_lab_without_9plus']:.3f}, {OUT['phi']['same_lab_without_9plus']:.3f}")
json.dump(OUT, open((_R + "/work/fix/mmlu_consensus.json"), "w"), indent=1)
