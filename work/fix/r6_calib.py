"""(2026-11-23) A calibrated reading of Connect round 6 (the 35 MMLU-Redux questions with an unchanged key on which all twelve frontier models choose
the same other option). Written AFTER the label counts were seen (see the record); the verdict rule of qa_mmlu_r6.py is the one fixed before launch.
A single worker's label is noisy. The ten control questions measure how: the rates at which a correct and a wrong option are called Right / Wrong / Cannot tell.
Model: each disputed question is in one of four states - M (models' option right, key's wrong), K (key's right, models' wrong), B (both acceptable), N (neither).
A label on an option that is right in the question's state follows the "correct" rates, otherwise the "wrong" rates. The rates are drawn from their Dirichlet posteriors
on the controls ONLY (Jeffreys prior; the disputed questions do not feed back into them), then the state shares (Dirichlet prior) and each question's state are sampled.
Outputs: the share of the 35 on which the models' option is right (M + B) and on which the key's is right (K + B); a moment estimate as a check; what the fixed verdict rule
would return under the measured noise; and the key's share of the frontier's measured error covariance with the questions sampled as M or B moved to the models' option
(one resample of the questions per draw, so the interval carries the label noise, the control noise and the sample of questions).
usage: python3 -I r6_calib.py [draws]   (reads human/rounds/R6.jsonl, tasks_key_r6_private.csv; writes r6_calib.json)"""
import os as _os
_R = _os.path.dirname(_os.path.abspath(__file__))
while not _os.path.exists(_os.path.join(_R, ".repo_root")) and _os.path.dirname(_R) != _R: _R = _os.path.dirname(_R)
import sys, json, re, csv, collections, numpy as np
F = (_R + "/work/fix"); ND = int(sys.argv[1]) if len(sys.argv) > 1 else 4000
rows = [json.loads(l) for l in open((_R + "/work/human/rounds/R6.jsonl"))]; K = {r["item"]: r for r in csv.DictReader(open(f"{F}/tasks_key_r6_private.csv"))}
lab = collections.defaultdict(list)
for item, l, host, note, sec, status, appr, wk in rows: lab[item].append("RWU".index(l))
Q = collections.defaultdict(dict)
for item, k in K.items(): Q[int(k["n"])][k["role"]] = item
disp = sorted(n for n in Q if "models" in Q[n]); ctrl = sorted(n for n in Q if "control correct" in Q[n]); nq = len(disp)
ML = np.array([lab[Q[n]["models"]] for n in disp]); KL = np.array([lab[Q[n]["key"]][0] for n in disp])            # nq x 2 and nq, coded R 0, W 1, U 2
cc = np.bincount([x for n in ctrl for x in lab[Q[n]["control correct"]]], minlength=3); cw = np.bincount([x for n in ctrl for x in lab[Q[n]["control wrong"]]], minlength=3)
OUT = {"n_questions": nq, "controls": {"correct R-W-U": cc.tolist(), "wrong R-W-U": cw.tolist()}, "draws": ND}
print(f"{nq} disputed questions; controls: correct option R-W-U {cc.tolist()}, wrong option R-W-U {cw.tolist()}")
STATES = ("M", "K", "B", "N"); MR = np.array([1, 0, 1, 0]); KR = np.array([0, 1, 1, 0])                              # is the models' / the key's option right in each state
def like(tc, tw):                                                                                                    # nq x 4: likelihood of a question's three labels in each state
    L = np.ones((nq, 4))
    for s in range(4):
        tm = tc if MR[s] else tw; tk = tc if KR[s] else tw; L[:, s] = tm[ML[:, 0]] * tm[ML[:, 1]] * tk[KL]
    return L
def run(alpha, states=(0, 1, 2, 3), prior=0.5, seed=5, nd=ND, burn=40):
    rng = np.random.default_rng(seed); S = np.array(states); out = dict(pi=[], z=[], tc=[], tw=[])
    for d in range(nd):
        tc = rng.dirichlet(cc + prior); tw = rng.dirichlet(cw + prior); L = like(tc, tw)[:, S]; pi = np.full(len(S), 1 / len(S))
        for it in range(burn):
            P = L * pi; P /= P.sum(1, keepdims=True); z = (P.cumsum(1) < rng.random((nq, 1))).sum(1); pi = rng.dirichlet(alpha + np.bincount(z, minlength=len(S)))
        out["pi"].append(pi); out["z"].append(S[z]); out["tc"].append(tc); out["tw"].append(tw)
    return {k: np.array(v) for k, v in out.items()}
def summ(x): return [float(np.mean(x)), float(np.quantile(x, 0.025)), float(np.quantile(x, 0.975))]
def report(nm, G, states=(0, 1, 2, 3)):
    z = G["z"]; mr = MR[z].mean(1); kr = KR[z].mean(1); kw = (1 - KR[z]).mean(1); o = {"models_right": summ(mr), "key_right": summ(kr), "key_wrong": summ(kw), "P(models_right > 0.5)": float((mr > 0.5).mean()),
        "states": {STATES[s]: summ((z == s).mean(1)) for s in states}, "per_question_models_right": {int(n): float(MR[z[:, i]].mean()) for i, n in enumerate(disp)}, "per_question_key_right": {int(n): float(KR[z[:, i]].mean()) for i, n in enumerate(disp)}}
    print(f"{nm}: models' option right on {100 * o['models_right'][0]:.0f}% [{100 * o['models_right'][1]:.0f}, {100 * o['models_right'][2]:.0f}] of the {nq}; key's option right on {100 * o['key_right'][0]:.0f}% [{100 * o['key_right'][1]:.0f}, {100 * o['key_right'][2]:.0f}]; "
          f"key wrong on {100 * o['key_wrong'][0]:.0f}% [{100 * o['key_wrong'][1]:.0f}, {100 * o['key_wrong'][2]:.0f}] | states " + ", ".join(f"{STATES[s]} {100 * o['states'][STATES[s]][0]:.0f}%" for s in states))
    return o
G = run(np.ones(4)); OUT["four states, Dirichlet(1)"] = report("four states, prior Dirichlet(1,1,1,1)", G)
OUT["four states, Dirichlet(0.5)"] = report("four states, prior Dirichlet(0.5)", run(np.full(4, 0.5), seed=6))
OUT["two states (M, K)"] = report("two states (M or K), prior Dirichlet(1,1)", run(np.ones(2), states=(0, 1), seed=7), states=(0, 1))
OUT["three states (M, K, B)"] = report("three states (M, K, B), prior Dirichlet(1,1,1)", run(np.ones(3), states=(0, 1, 2), seed=8), states=(0, 1, 2))
# moment estimate: the Right rate on an arm is a mixture of the two control rates
rng = np.random.default_rng(11); pc, pw = cc[0] / cc.sum(), cw[0] / cw.sum(); rm = (ML == 0).mean(); rk = (KL == 0).mean(); fm = (rm - pw) / (pc - pw); fk = (rk - pw) / (pc - pw); B = []
for b in range(4000):
    i = rng.choice(nq, nq); c1 = rng.multinomial(cc.sum(), cc / cc.sum()); c2 = rng.multinomial(cw.sum(), cw / cw.sum()); a, w = c1[0] / c1.sum(), c2[0] / c2.sum()
    if a - w > 0.05: B.append(((np.mean(ML[i] == 0) - w) / (a - w), (np.mean(KL[i] == 0) - w) / (a - w)))
B = np.array(B); OUT["moment"] = {"rates": {"models_R": float(rm), "key_R": float(rk), "control_correct_R": float(pc), "control_wrong_R": float(pw)}, "models_right": [float(fm), float(np.quantile(B[:, 0], 0.025)), float(np.quantile(B[:, 0], 0.975))],
                 "key_right": [float(fk), float(np.quantile(B[:, 1], 0.025)), float(np.quantile(B[:, 1], 0.975))]}
print(f"moment estimate: Right rate {100 * rm:.1f}% on the models' option, {100 * rk:.1f}% on the key's; controls {100 * pc:.1f}% (correct) and {100 * pw:.1f}% (wrong) -> models' option right on {100 * fm:.0f}% "
      f"[{100 * np.quantile(B[:, 0], 0.025):.0f}, {100 * np.quantile(B[:, 0], 0.975):.0f}], key's on {100 * fk:.0f}% [{100 * np.quantile(B[:, 1], 0.025):.0f}, {100 * np.quantile(B[:, 1], 0.975):.0f}]")
# bounds that use no control question: if a label accepts an option with one probability when the option is right (p_c) and another when it is not (p_w <= p_c),
# the same for both arms, then r_m = a p_c + (1 - a) p_w and r_k = b p_c + (1 - b) p_w with a, b the shares of questions whose models' / key's option is right.
# b >= 0 gives p_w <= r_k, and p_c <= 1 gives a >= (r_m - p_w) / (1 - p_w) >= (r_m - r_k) / (1 - r_k); a <= 1 gives p_c >= r_m and so b <= r_k / r_m.
lo = lambda rm_, rk_: (rm_ - rk_) / (1 - rk_); hi = lambda rm_, rk_: rk_ / rm_; Bq = []
for b in range(4000):
    i = rng.choice(nq, nq); Bq.append((lo(np.mean(ML[i] == 0), np.mean(KL[i] == 0)), hi(np.mean(ML[i] == 0), np.mean(KL[i] == 0))))
Bq = np.array(Bq); OUT["bound"] = {"all labels": {"models_right_at_least": [float(lo(rm, rk)), float(np.quantile(Bq[:, 0], 0.025)), float(np.quantile(Bq[:, 0], 0.975))], "key_right_at_most": [float(hi(rm, rk)), float(np.quantile(Bq[:, 1], 0.025)), float(np.quantile(Bq[:, 1], 0.975))],
                                  "share_above_half": float(np.mean(Bq[:, 0] > 0.5))}}
try:
    R6 = json.load(open(f"{F}/qa_mmlu_r6.json"))["readings"]
    for nm in ("non-AI link", "reference link"):
        r_ = R6[nm]; nm_ = r_["models_R"] + r_["models_W"] + r_["models_U"]; nk_ = r_["key_R"] + r_["key_W"] + r_["key_U"]; a_ = r_["models_R"] / nm_; k_ = r_["key_R"] / nk_
        bb = np.array([(lo(x, y), hi(x, y)) for x, y in zip(rng.binomial(nm_, a_, 4000) / nm_, rng.binomial(nk_, k_, 4000) / nk_) if x > 0])
        OUT["bound"][nm] = {"models_right_at_least": [float(lo(a_, k_)), float(np.quantile(bb[:, 0], 0.025)), float(np.quantile(bb[:, 0], 0.975))], "key_right_at_most": [float(hi(a_, k_)), float(np.quantile(bb[:, 1], 0.025)), float(np.quantile(bb[:, 1], 0.975))], "rates": [a_, k_, nm_, nk_]}
except FileNotFoundError: pass
for nm, v in OUT["bound"].items(): print(f"no controls, {nm}: models' option right on at least {100 * v['models_right_at_least'][0]:.0f}% [{100 * v['models_right_at_least'][1]:.0f}, {100 * v['models_right_at_least'][2]:.0f}] of the questions; key's option right on at most {100 * v['key_right_at_most'][0]:.0f}% [{100 * v['key_right_at_most'][1]:.0f}, {100 * v['key_right_at_most'][2]:.0f}]" + (f"; bound above one half in {100 * v['share_above_half']:.1f}% of resamples" if "share_above_half" in v else ""))
# what the fixed rule returns under the measured noise: chance that a question is "overturned" / "upheld" in each state, and a predictive check
tc, tw = G["tc"], G["tw"]; pov = {"M": tc[:, 0] ** 2 * tw[:, 1], "K": tw[:, 0] ** 2 * tc[:, 1], "B": tc[:, 0] ** 2 * tc[:, 1], "N": tw[:, 0] ** 2 * tw[:, 1]}
pup = {"M": tw[:, 0] * (1 - tc[:, 0]) ** 2, "K": tc[:, 0] * (1 - tw[:, 0]) ** 2, "B": tc[:, 0] * (1 - tc[:, 0]) ** 2, "N": tw[:, 0] * (1 - tw[:, 0]) ** 2}
pc3, pw3 = (cc + 0.0) / cc.sum(), (cw + 0.0) / cw.sum(); OUT["rule"] = {"overturned_if_M_plugin": float(pc3[0] ** 2 * pw3[1]), "upheld_if_K_plugin": float(pc3[0] * (1 - pw3[0]) ** 2), "overturned_if_K_plugin": float(pw3[0] ** 2 * pc3[1]), "upheld_if_M_plugin": float(pw3[0] * (1 - pc3[0]) ** 2),
               "overturned": {s: summ(pov[s]) for s in STATES}, "upheld": {s: summ(pup[s]) for s in STATES}}
z = G["z"]; rg = np.random.default_rng(13); PP = []
for d in range(len(z)):
    tm = np.where(MR[z[d]][:, None] == 1, tc[d], tw[d]); tk = np.where(KR[z[d]][:, None] == 1, tc[d], tw[d]); u = rg.random((nq, 3))
    a = (tm.cumsum(1) < u[:, :1]).sum(1); b = (tm.cumsum(1) < u[:, 1:2]).sum(1); c = (tk.cumsum(1) < u[:, 2:3]).sum(1); ov = ((a == 0) & (b == 0) & (c == 1)).sum(); up = ((c == 0) & (a != 0) & (b != 0)).sum(); PP.append((ov, up, nq - ov - up))
PP = np.array(PP); obs_ov = int(((ML == 0).all(1) & (KL == 1)).sum()); obs_up = int(((KL == 0) & (ML != 0).all(1)).sum())
OUT["predictive"] = {"observed": [obs_ov, obs_up, nq - obs_ov - obs_up], "overturned": summ(PP[:, 0]), "upheld": summ(PP[:, 1]), "mixed": summ(PP[:, 2])}
print(f"fixed rule under the control rates: a question whose key is wrong and whose models' option is right is 'overturned' with chance {OUT['rule']['overturned_if_M_plugin']:.2f} (so {nq} such questions give {nq * OUT['rule']['overturned_if_M_plugin']:.1f}); "
      f"one whose key is right is 'upheld' with chance {OUT['rule']['upheld_if_K_plugin']:.2f} and 'overturned' with chance {OUT['rule']['overturned_if_K_plugin']:.3f}")
print(f"predictive check: observed overturned / upheld / mixed {obs_ov} / {obs_up} / {nq - obs_ov - obs_up}; the model expects {PP[:, 0].mean():.1f} [{np.quantile(PP[:, 0], 0.025):.0f}, {np.quantile(PP[:, 0], 0.975):.0f}] / {PP[:, 1].mean():.1f} [{np.quantile(PP[:, 1], 0.025):.0f}, {np.quantile(PP[:, 1], 0.975):.0f}] / {PP[:, 2].mean():.1f}")
# the key's share of the frontier's measured error covariance with the questions sampled as "models' option right" moved to the models' option
src = open(f"{F}/mmlu_consensus.py").read(); pre = src[src.index("D = (_R + \"/work/story\")"):src.index("def stats(cols):")]; lab_keep = lab; exec(pre)
Eo_f = (CH != key).astype(float); cons = np.array([np.bincount(CH[:, i][CH[:, i] >= 0], minlength=4).argmax() for i in range(N)]); rowof = {r["n"]: i for i, r in enumerate(ROWS)}; didx = np.array([rowof[n] for n in disp]); ia, ib = np.triu_indices(nF, 1)
def share(E2, cols=None):
    cols = np.arange(N) if cols is None else cols; Cm = np.cov(Eo_f[:, cols]); Ce = np.cov(E2[:, cols]); return float(1 - Ce[ia, ib].mean() / Cm[ia, ib].mean())
E0 = (CH != cor).astype(float); rb = np.random.default_rng(17); full, boot, nrk = [], [], []
for d in range(len(z)):
    cor2 = cor.copy(); m = MR[z[d]] == 1; cor2[didx[m]] = cons[didx[m]]; E2 = (CH != cor2).astype(float); full.append(share(E2)); boot.append(share(E2, rb.choice(N, N))); nrk.append(int(m.sum()))
base = share(E0); allq = cor.copy(); allq[didx] = cons[didx]; top = share((CH != allq).astype(float))
OUT["share"] = {"redux_only": base, "all_35": top, "calibrated": [float(np.mean(full)), float(np.quantile(boot, 0.025)), float(np.quantile(boot, 0.975))], "calibrated_label_noise_only": summ(full), "questions_rekeyed": summ(nrk)}
print(f"key's share of the frontier's measured error covariance: Redux corrections only {100 * base:.1f}%; calibrated {100 * np.mean(full):.1f}% [{100 * np.quantile(boot, 0.025):.1f}, {100 * np.quantile(boot, 0.975):.1f}] "
      f"(label and control noise only [{100 * np.quantile(full, 0.025):.1f}, {100 * np.quantile(full, 0.975):.1f}]; {np.mean(nrk):.1f} questions re-keyed on average); all 35 re-keyed {100 * top:.1f}%")
json.dump(OUT, open(f"{F}/r6_calib.json", "w"), indent=1); print("written r6_calib.json")
