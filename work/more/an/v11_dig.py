"""(2026-11-25) Version 11: two analyses of the stored swap students, CPU only.
A. Graders. Each of 13 sources of labels (twelve judges and the human vote) grades the 13 groups of students on a base (the students of each judge,
   all seeds, and the students trained on human votes) by agreement with its labels on the test pairs. Own group = the students of that source.
   Counts: graders that rank their own group first; distinct champions; the credit a grader gives its own group over the other graders' mean grade.
B. A learnable control matched on accuracy and taste for length: for judge A, the judge B of another series closest to A in accuracy against the
   human vote and in the share of pairs on which it prefers the longer response. Contrast A's error correlation (and plain agreement, which needs
   no reference) with its own students against that with B's students.
Data loading as in w3_an.py. Intervals: test pairs resampled (NB times); t-intervals across judges for contrasts.
usage: python3 -I v11_dig.py [NB]    (writes an/v11_dig.json)"""
import os as _os
_R = _os.path.dirname(_os.path.abspath(__file__))
while not _os.path.exists(_os.path.join(_R, ".repo_root")) and _os.path.dirname(_R) != _R: _R = _os.path.dirname(_R)
import sys, json, itertools, numpy as np
NBx = int(sys.argv[1]) if len(sys.argv) > 1 else 300
src = open((_R + "/work/more/an/w3_an.py")).read(); sys.argv = [sys.argv[0], "1"]; exec(src[src.index("import sys, json, glob"):src.index("def stats(ix):")], globals())
from scipy import stats as sst
G = J + ["H"]; LABH = {t: (LAB[t][cols] == 1) for t in J}; LABH["H"] = hum[cols]
acc_j = {t: float((LABH[t] == hum[cols]).mean()) for t in J}
lon = longer[cols]; tie = np.array([len(r["a"]) == len(r["b"]) for r in test])[cols]
longer_j = {t: float((LABH[t][~tie] == lon[~tie]).mean()) for t in J}
def grades(b, ix):
    """grade[g][s]: mean agreement of group s's students with source g's labels on test pairs ix."""
    out = {}
    for g in G:
        out[g] = {}
        for s in G:
            m = (BASE == b) & (LABS == s)
            if m.any(): out[g][s] = float((P[m][:, ix] == LABH[g][ix]).mean())
    return out
def graders(b, ix):
    gr = grades(b, ix); groups = [s for s in G if s in gr["H"]]; srcs = [g for g in G if g in groups]
    o = {"groups": len(groups)}; first = 0; champs = set(); rk = {}; credit = {}
    for g in srcs:
        order = sorted(groups, key=lambda s: -gr[g][s]); champs.add(order[0]); rk[g] = order.index(g) + 1; first += rk[g] == 1
        credit[g] = 100 * (gr[g][g] - np.mean([gr[h][g] for h in srcs if h != g]))
    o["first"] = first; o["sources"] = len(srcs); o["champions"] = len(champs); o["rank_own_mean"] = float(np.mean([rk[g] for g in srcs]))
    o["first_judges"] = sum(rk[g] == 1 for g in srcs if g != "H"); o["rank_H_under_H"] = rk["H"]
    o["credit_mean"] = float(np.mean([credit[g] for g in srcs])); o["credit_H"] = credit["H"]; o["credit_judges"] = float(np.mean([credit[g] for g in srcs if g != "H"]))
    o["rank_H_under_judges"] = float(np.mean([sorted(groups, key=lambda s: -gr[g][s]).index("H") + 1 for g in srcs if g != "H"]))
    R = np.array([[gr[g][s] for s in groups] for g in srcs]); rho = [sst.spearmanr(R[a], R[c]).correlation for a, c in itertools.combinations(range(len(srcs)), 2)]
    o["rank_corr_mean"] = float(np.mean(rho)); o["rank_corr_min"] = float(np.min(rho))
    sp = lambda a_, c_: sst.spearmanr(R[srcs.index(a_)], R[srcs.index(c_)]).correlation; Ap = [g for g in srcs if g in API]; Op = [g for g in srcs if g in J and g not in API]
    o["rho_api"] = float(np.mean([sp(a_, c_) for a_, c_ in itertools.combinations(Ap, 2)])) if len(Ap) > 1 else float("nan")
    o["rho_open"] = float(np.mean([sp(a_, c_) for a_, c_ in itertools.combinations(Op, 2)])) if len(Op) > 1 else float("nan")
    o["rho_cross"] = float(np.mean([sp(a_, c_) for a_ in Ap for c_ in Op])); o["rho_H_api"] = float(np.mean([sp("H", a_) for a_ in Ap])); o["rho_H_open"] = float(np.mean([sp("H", c_) for c_ in Op]))
    o["detail"] = {g: dict(rank_own=rk[g], credit=credit[g], champion=sorted(groups, key=lambda s: -gr[g][s])[0]) for g in srcs}
    o["rank_matrix"] = {g: {s: sorted(groups, key=lambda t: -gr[g][t]).index(s) + 1 for s in groups} for g in srcs}
    o["grade_matrix"] = {g: {s: 100 * gr[g][s] for s in groups} for g in srcs}
    return o
def matched(b, ix):
    o = {}; js = [x for x in J if ((BASE == b) & (LABS == x)).any()]; Eb = E[:, ix]
    for a in js:
        cand = [y for y in js if SER[y] != SER[a]]
        bm = min(cand, key=lambda y: np.hypot(100 * (acc_j[y] - acc_j[a]), 100 * (longer_j[y] - longer_j[a])))
        ma = (BASE == b) & (LABS == a); mb = (BASE == b) & (LABS == bm)
        o[a] = dict(match=bm, dist=float(np.hypot(100 * (acc_j[bm] - acc_j[a]), 100 * (longer_j[bm] - longer_j[a]))),
                    own=float(crow(Eb[ma], EJ[a][ix]).mean()), matched=float(crow(Eb[mb], EJ[a][ix]).mean()),
                    agree_own=float((P[ma][:, ix] == LABH[a][ix]).mean()), agree_matched=float((P[mb][:, ix] == LABH[a][ix]).mean()))
    return o
def summ(mt):
    g = np.array([v["own"] - v["matched"] for v in mt.values()]); ga = np.array([100 * (v["agree_own"] - v["agree_matched"]) for v in mt.values()])
    t = sst.t.ppf(0.975, len(g) - 1)
    return dict(n=len(g), gap=float(g.mean()), gap_t=[float(g.mean() - t * g.std(ddof=1) / np.sqrt(len(g))), float(g.mean() + t * g.std(ddof=1) / np.sqrt(len(g)))], n_pos=int((g > 0).sum()),
                gap_agree=float(ga.mean()), gap_agree_t=[float(ga.mean() - t * ga.std(ddof=1) / np.sqrt(len(ga))), float(ga.mean() + t * ga.std(ddof=1) / np.sqrt(len(ga)))], n_pos_agree=int((ga > 0).sum()),
                own=float(np.mean([v["own"] for v in mt.values()])), matched=float(np.mean([v["matched"] for v in mt.values()])),
                agree_own=float(np.mean([v["agree_own"] for v in mt.values()])), agree_matched=float(np.mean([v["agree_matched"] for v in mt.values()])))
full = np.arange(len(cols)); OUT = {"pairs": int(len(cols)), "NB": NBx}
for b in ("T", "O", "L8"):
    gr = graders(b, full); mt = matched(b, full); OUT[b] = dict(graders=gr, matched=mt, matched_summary=summ(mt))
rng = np.random.default_rng(20261125); BSk = {b: [] for b in ("T", "O", "L8")}
for _ in range(NBx):
    ix = rng.integers(0, len(cols), len(cols))
    for b in ("T", "O", "L8"):
        gr = graders(b, ix); ms = summ(matched(b, ix)); gr.pop("rank_matrix"); gr.pop("grade_matrix"); BSk[b].append(dict(first=gr["first"], champions=gr["champions"], credit_mean=gr["credit_mean"], credit_H=gr["credit_H"],
                                                                        rank_corr_mean=gr["rank_corr_mean"], rho_cross=gr["rho_cross"], gap=ms["gap"], gap_agree=ms["gap_agree"], n_pos=ms["n_pos"]))
for b in BSk:
    OUT[b]["ci"] = {k: [float(np.quantile([r[k] for r in BSk[b]], 0.025)), float(np.quantile([r[k] for r in BSk[b]], 0.975))] for k in BSk[b][0]}
json.dump(OUT, open((_R + "/work/more/an/v11_dig.json"), "w"), indent=1, default=float)
for b in ("T", "O", "L8"):
    g = OUT[b]["graders"]; s = OUT[b]["matched_summary"]; c = OUT[b]["ci"]
    print(f"== {b}: {g['sources']} graders x {g['groups']} groups; own first {g['first']} (judges {g['first_judges']}; H rank under H {g['rank_H_under_H']}) {c['first']}; champions {g['champions']} {c['champions']}; "
          f"credit mean {g['credit_mean']:.1f} {c['credit_mean']} (judges {g['credit_judges']:.1f}, H {g['credit_H']:.1f}); H rank under judges {g['rank_H_under_judges']:.1f}; rank corr {g['rank_corr_mean']:.2f} (min {g['rank_corr_min']:.2f})")
    print(f"   matched control: own {s['own']:.3f} vs matched {s['matched']:.3f}, gap {s['gap']:+.3f} t{[round(x, 3) for x in s['gap_t']]} boot{[round(x, 3) for x in c['gap']]}, positive {s['n_pos']}/{s['n']}; "
          f"agreement {100 * s['agree_own']:.1f} vs {100 * s['agree_matched']:.1f}, gap {s['gap_agree']:+.1f} t{[round(x, 1) for x in s['gap_agree_t']]}, positive {s['n_pos_agree']}/{s['n']}")
    print("   pairs:", {a: (v["match"], round(v["dist"], 1), round(v["own"] - v["matched"], 3)) for a, v in OUT[b]["matched"].items()})
    print("   detail:", {k: (v["rank_own"], round(v["credit"], 1), v["champion"]) for k, v in g["detail"].items()})
