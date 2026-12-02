"""(2026-11-23) The root on answer grading without the circular step. Pool: 6,513 audited answers with verdicts of
Opus 5.5 (O) and Fable 5.2 (F). Reference a = the audit (string key OR a Claude model reading the key). m = disagreement with the audit,
e = disagreement with the truth T. T is known only where two humans agree (ICML rounds R1-R3: settled items; ACL check: majority of
three; round R4: both of two labels). Everywhere else it is imputed by stratum from the humans' contradiction rate, with a Jeffreys
Beta draw per stratum (2,000 draws), so the uncertainty of every stratum, including those where nobody disagrees, is carried through.
Strata: frontier disagrees with the audit, split by who disagrees (both / Opus only / Fable only) and by the audit's value where at
least 5 human items exist; and the four cells where Opus, Fable and the audit all agree (jury dissents / string key dissents / one or
two other graders dissent / unanimous).
Outputs (mean and 95% range over draws):
  eta = P(audit wrong); inflating mass = P(audit wrong, O and F both right); hidden mass = P(audit wrong, O and F both wrong);
  E[m_O m_F] - E[e_O e_F] = inflating - hidden (exact identity for two classes); the audit's share of the measured error covariance.
Three readings: 'circular' (the audit is right wherever O and F agree with it: the old analysis), 'all human contradictions at face
value', and 'R4 only for the agreeing cells' (the round designed for them: two fresh labels per item, 50 items).
usage: python3 -I qa_root_r4.py   (writes qa_root_r4.json)"""
import os as _os
_R = _os.path.dirname(_os.path.abspath(__file__))
while not _os.path.exists(_os.path.join(_R, ".repo_root")) and _os.path.dirname(_R) != _R: _R = _os.path.dirname(_R)
import json, numpy as np, pandas as pd
P = pd.read_parquet((_R + "/work/fix/pool_all.parquet")); R4 = pd.read_csv((_R + "/work/fix/r4_items.csv")); K4 = pd.read_csv((_R + "/work/fix/tasks_key_r4_private.csv")).set_index("item")
r4 = {}
for r in R4.itertuples():
    if r.a == r.b and r.a in ("R", "W"): r4[(K4.loc[r.item, "dsn"], K4.loc[r.item, "st"], int(K4.loc[r.item, "idx"]))] = r.a
P["r4"] = [r4.get((d, s, int(i))) for d, s, i in zip(P.dsn, P.st, P.idx)]
N = len(P); a = P.audit.values.astype(bool); O = (P.opus > 0.5).values; F = (P.fable > 0.5).values; mO, mF = O != a, F != a
def hv(cols):                      # human verdict (True = the answer is right) from the first available source
    h = np.full(N, np.nan)
    for c in cols:
        v = P[c].values; m = np.isnan(h) & np.array([x in ("R", "W") for x in v]); h[m] = np.array([x == "R" for x in v[m]], float)
    return h
pat = np.where(mO & mF, "0 both disagree", np.where(mO, "0 Opus only", np.where(mF, "0 Fable only", P.cell.str[:1].map({"1": "1 jury dissents", "2": "2 string key dissents", "3": "3 other graders dissent", "4": "4 unanimous"}).values)))
# the human audit over-sampled one corner of the jury-dissent cell (stratum E: the student is sure, the audit says wrong, the jury accepts:
# 40 of 91), so that corner gets its own rate; the rest of the cell was sampled at random (stratum J)
Etype = (P.vote.values >= 31 / 32) & ~a & (P.jury.values == 1)
pat = np.where((pat == "1 jury dissents") & Etype, "1 jury dissents, sure student (oversampled)", np.where(pat == "1 jury dissents", "1 jury dissents, rest", pat))
def strata(h):
    s = pat.astype(object).copy()
    for p_ in ("0 both disagree", "0 Opus only", "0 Fable only"):
        for av in (True, False):
            m = (pat == p_) & (a == av)
            if (m & np.isfinite(h)).sum() >= 5 and ((pat == p_) & (a != av) & np.isfinite(h)).sum() >= 5: s[m] = f"{p_}, audit says {'right' if av else 'wrong'}"
    return s
cov = lambda x, y: np.mean(x * y) - x.mean() * y.mean()
def run(h, zero_agree=False, label="", zero_cells=()):
    s = strata(h); tab = {}; rng = np.random.default_rng(20261123); rows = []
    for g in sorted(set(s)):
        m = s == g; lab = m & np.isfinite(h); x = int(((h == 1) != a)[lab].sum()); tab[g] = dict(pool=int(m.sum()), human_items=int(lab.sum()), humans_against_audit=x)
    for b in range(2000):
        T = a.copy()
        for g, d in tab.items():
            m = (s == g) & ~np.isfinite(h)
            if zero_agree and g[0] != "0": continue
            if g[0] in zero_cells: continue
            k = rng.beta(d["humans_against_audit"] + 0.5, d["human_items"] - d["humans_against_audit"] + 0.5); fl = rng.random(m.sum()) < k; idx = np.flatnonzero(m); T[idx[fl]] = ~T[idx[fl]]
        hm = np.isfinite(h)
        if zero_agree: hm = hm & (np.char.startswith(pat.astype(str), "0"))
        if zero_cells: hm = hm & ~np.isin(np.array([p[0] for p in pat]), list(zero_cells))
        T[hm] = h[hm] == 1
        f = a != T; eO, eF = (O != T).astype(float), (F != T).astype(float); cm, ce = cov(mO.astype(float), mF.astype(float)), cov(eO, eF)
        dis = mO | mF
        rows.append(dict(audit_wrong_given_disagree=f[dis].mean(), hidden_rate_jury_cell=f[np.char.startswith(pat.astype(str), '1')].mean(), eta=f.mean(), p_opus=eO.mean(), p_fable=eF.mean(), q_opus=eO[f].mean(), q_fable=eF[f].mean(), inflating=np.mean(f & (eO == 0) & (eF == 0)), hidden=np.mean(f & (eO == 1) & (eF == 1)),
                         co_measured=np.mean(mO & mF), co_true=np.mean(eO * eF), cov_measured=cm, cov_true=ce, share=(cm - ce) / cm, phi_measured=cm / np.sqrt(mO.var() * mF.var()), phi_true=ce / np.sqrt(eO.var() * eF.var()),
                         err_measured_opus=mO.mean(), err_measured_fable=mF.mean()))
    D = pd.DataFrame(rows); o = {c: [float(D[c].mean()), float(D[c].quantile(0.025)), float(D[c].quantile(0.975))] for c in D}; o["P(share > 0)"] = float((D.share > 0).mean()); o["P(share > 0.5)"] = float((D.share > 0.5).mean())
    print(f"--- {label}"); [print(f"   {g:40s} pool {d['pool']:5d}  human items {d['human_items']:3d}  against the audit {d['humans_against_audit']:3d}") for g, d in tab.items()]
    f1 = lambda k, pc=True: (f"{100 * o[k][0]:.2f}% [{100 * o[k][1]:.2f}, {100 * o[k][2]:.2f}]" if pc else f"{o[k][0]:.3f} [{o[k][1]:.3f}, {o[k][2]:.3f}]")
    print(f"   audit wrong on {f1('eta')}; Opus errs on {f1('p_opus')} (measured {100 * o['err_measured_opus'][0]:.2f}%), Fable on {f1('p_fable')} (measured {100 * o['err_measured_fable'][0]:.2f}%)")
    print(f"   design-weighted: audit wrong on {f1('audit_wrong_given_disagree')} of the answers where the frontier disagrees with it; on {f1('hidden_rate_jury_cell')} of the jury-dissent cell")
    print(f"   inflating mass {f1('inflating')}; hidden mass {f1('hidden')}; both err: measured {f1('co_measured')}, true {f1('co_true')}")
    print(f"   error correlation Opus x Fable: measured {f1('phi_measured', False)}, true {f1('phi_true', False)}; the audit's share of measured error covariance {f1('share')}; P(share > 0) = {o['P(share > 0)']:.3f}, P(share > 50%) = {o['P(share > 0.5)']:.3f}")
    return dict(strata=tab, **o)
OUT = {"pool": N}
OUT["circular"] = run(hv(["icml", "acl"]), zero_agree=True, label="circular: the audit is right wherever Opus and Fable agree with it")
OUT["face value"] = run(hv(["r4", "icml", "acl"]), label="every settled human verdict at face value (ICML rounds R1-R3, ACL check, round R4)")
OUT["hidden only where the jury dissents"] = run(hv(["r4", "icml", "acl"]), zero_cells=("2", "3", "4"), label="hidden errors only in the cell where the five-lab jury dissents (cells where every grader and the audit agree set to zero)")
from scipy.stats import fisher_exact
t = OUT["face value"]["strata"]; x1 = sum(t[k]["humans_against_audit"] for k in t if k[0] == "1"); n1 = sum(t[k]["human_items"] for k in t if k[0] == "1"); x2 = sum(t[k]["humans_against_audit"] for k in t if k[0] in "234"); n2 = sum(t[k]["human_items"] for k in t if k[0] in "234")
p = fisher_exact([[x1, n1 - x1], [x2, n2 - x2]])[1]; OUT["jury_dissent_contrast"] = dict(jury_dissents=[x1, n1], others=[x2, n2], fisher_p=float(p)); print(f"humans contradict the audit, Opus and Fable together on {x1} of {n1} answers where the five-lab jury dissents and on {x2} of {n2} where it does not (Fisher p = {p:.3f})")
x0 = sum(t[k]["humans_against_audit"] for k in t if k[0] == "0"); n0 = sum(t[k]["human_items"] for k in t if k[0] == "0"); OUT["frontier_disagreements"] = [x0, n0]; print(f"frontier disagrees with the audit: humans side against the audit on {x0} of {n0}")
json.dump(OUT, open((_R + "/work/fix/qa_root_r4.json"), "w"), indent=1)
