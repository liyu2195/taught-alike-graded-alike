"""(2026-11-25) Version 11, MMLU: (1) the part of the measured error correlation that the experts' wrong keys add, by Lemma 1 (second line):
eta(1-eta)[Dm_j Dm_l - De_j De_l] / sd, with Dm = E[m|F=1] - E[e|F=0] and De = E[e|F=1] - E[e|F=0], F = the experts' 85 re-keyed questions,
mean over the pairs of a group; next to the between-F term of Eq. (2) at measured rates. (2) For each frontier model: the share of its misses by
the original key on keys known to be wrong (experts' 85 and the 29 settled by sources), and on the experts' 85. (3) The accuracy that the
original key allows a model that answers every question by the truth. Data loading as in v6_mmlu.py.
Intervals: questions resampled (1,000).   usage: python3 -I v11_mmlu.py   (writes an/v11_mmlu.json)"""
import os as _os
_R = _os.path.dirname(_os.path.abspath(__file__))
while not _os.path.exists(_os.path.join(_R, ".repo_root")) and _os.path.dirname(_R) != _R: _R = _os.path.dirname(_R)
import json, re, sys, itertools, numpy as np
src = open((_R + "/work/more/an/v6_mmlu.py")).read(); pre = src[src.index("NB = int("):src.index("def covm(")]
sys.argv = [sys.argv[0]]; exec(pre, globals())
acc = (ALL == cor[None]).mean(1); Fi = np.flatnonzero(isF); H = np.flatnonzero(~isF)
groups = {"helm70": [i for i in H if acc[i] < .7], "helm80": [i for i in H if acc[i] >= .8], "frontier": list(Fi)}
wrongS = rekeyed | srcwrong; Mo = (ALL != key[None]).astype(float); Mx = (ALL != cor[None]).astype(float)
NAMES = ["Claude Haiku 5.5", "Claude Sonnet 5.5", "Claude Opus 5.5", "Claude Fable 5.2", "Gemini 4 Carbon", "Gemini 4 Argon", "Gemini 4 Hydrogen", "Gemini 3.8 Flash",
         "GPT-6.2 Astra", "GPT-6.2 Sol", "GPT-6.1 Terra", "GPT-6 Luna"]
def stats(w):
    o = {}; wf = w.astype(float); W = wf.sum(); f = rekeyed
    eta = (wf * f).sum() / W
    def wm(x, m): return (x * wf * m).sum() / max((wf * m).sum(), 1e-12)
    for g, idx in groups.items():
        Dm = {}; De = {}; mb = {}
        for k in idx:
            x = wm(Mx[k], ~f); Dm[k] = wm(Mo[k], f) - x; De[k] = wm(Mx[k], f) - x; mb[k] = (Mo[k] * wf).sum() / W
        tot, key_, phi = [], [], []
        for a, c in itertools.combinations(idx, 2):
            sd = np.sqrt(mb[a] * (1 - mb[a]) * mb[c] * (1 - mb[c]))
            tot.append(eta * (1 - eta) * Dm[a] * Dm[c] / sd); key_.append(eta * (1 - eta) * (Dm[a] * Dm[c] - De[a] * De[c]) / sd)
        o[f"between|{g}"] = float(np.mean(tot)); o[f"keypart|{g}"] = float(np.mean(key_))
    for j, k in enumerate(Fi):
        miss = Mo[k] * wf; o[f"miss_known|{j}"] = float((miss * wrongS).sum() / miss.sum()); o[f"miss_redux|{j}"] = float((miss * rekeyed).sum() / miss.sum())
    o["ceiling"] = float(1 - (wf * (wrongS & ~srcflawed)).sum() / W)
    return o
E0 = stats(np.ones(N, int)); rng = np.random.default_rng(20261126); BS = [stats(np.bincount(rng.integers(0, N, N), minlength=N)) for _ in range(1000)]
CI = {k: [float(np.quantile([b[k] for b in BS], 0.025)), float(np.quantile([b[k] for b in BS], 0.975))] for k in E0}
best = int(np.argmax([1 - Mo[k].mean() for k in Fi]))
OUT = dict(est=E0, ci=CI, names=NAMES, best=best, best_acc_orig=float(1 - Mo[Fi[best]].mean()), best_misses=int(Mo[Fi[best]].sum()),
           best_misses_known=int((Mo[Fi[best]] * wrongS).sum()), best_misses_redux=int((Mo[Fi[best]] * rekeyed).sum()))
json.dump(OUT, open((_R + "/work/more/an/v11_mmlu.json"), "w"), indent=1)
for g in groups: print(g, "between-F %.3f %s, key's part %.3f %s" % (E0[f"between|{g}"], [round(x, 3) for x in CI[f"between|{g}"]], E0[f"keypart|{g}"], [round(x, 3) for x in CI[f"keypart|{g}"]]))
print("best", NAMES[best], "acc %.2f" % (100 * OUT["best_acc_orig"]), "misses", OUT["best_misses"], "on known-wrong keys", OUT["best_misses_known"], "%.1f%% %s" % (100 * E0[f"miss_known|{best}"], [round(100 * x, 1) for x in CI[f"miss_known|{best}"]]),
      "experts", OUT["best_misses_redux"], "%.1f%% %s" % (100 * E0[f"miss_redux|{best}"], [round(100 * x, 1) for x in CI[f"miss_redux|{best}"]]))
print("ceiling %.2f%% %s" % (100 * E0["ceiling"], [round(100 * x, 2) for x in CI["ceiling"]]))
for j in range(12): print(NAMES[j], "%.1f%% known, %.1f%% experts" % (100 * E0[f"miss_known|{j}"], 100 * E0[f"miss_redux|{j}"]))
