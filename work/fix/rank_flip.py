"""(2026-11-23) What the key's errors do to a leaderboard.
For a single evaluator the measured error is  mbar = p + eta (1 - k - q)  (two classes: eta (1 - 2q)), so a model that reproduces the
key's wrong answers is rewarded by up to eta. Counts, on MMLU-Redux (83 models) and on the cleaned benchmarks (17 models, 14 sets):
how many pairs of models change order when the key is fixed; how many 'adjacent' pairs (within one point of measured accuracy);
Spearman correlation of the two rankings; the largest gain and loss in rank.
usage: python3 -I rank_flip.py   (writes rank_flip.json)"""
import os as _os
_R = _os.path.dirname(_os.path.abspath(__file__))
while not _os.path.exists(_os.path.join(_R, ".repo_root")) and _os.path.dirname(_R) != _R: _R = _os.path.dirname(_R)
import json, itertools, numpy as np
from scipy.stats import spearmanr, rankdata
OUT = {}
def report(name, mo, mc, names):
    J = len(mo); iu = list(itertools.combinations(range(J), 2)); flip = [(a, b) for a, b in iu if (mo[a] - mo[b]) * (mc[a] - mc[b]) < 0]; near = [(a, b) for a, b in iu if abs(mo[a] - mo[b]) <= 0.01]
    nflip = [p for p in near if p in set(flip)]; ro, rc = rankdata(mo, method="min"), rankdata(mc, method="min"); d = ro - rc
    OUT[name] = dict(models=J, pairs=len(iu), flipped=len(flip), near_pairs=len(near), near_flipped=len(nflip), spearman=float(spearmanr(mo, mc)[0]), max_gain=int(d.max()), max_loss=int(-d.min()),
                     gainer=names[int(np.argmax(d))], loser=names[int(np.argmin(d))], mean_shift=float(np.mean(mo - mc)), max_shift=float(np.max(mo - mc)), min_shift=float(np.min(mo - mc)))
    o = OUT[name]; print(f"{name:44s} {J} models: {o['flipped']} of {o['pairs']} pairs change order ({o['near_flipped']} of the {o['near_pairs']} pairs within one point); Spearman {o['spearman']:.4f}; "
                         f"measured minus clean error: mean {100 * o['mean_shift']:+.2f} points, range {100 * o['min_shift']:+.2f} to {100 * o['max_shift']:+.2f}; best rank gain {o['max_gain']} ({o['gainer']}), worst loss {o['max_loss']} ({o['loser']})")
H = np.load((_R + "/work/story/mmlu_errors_S.npz")); hm = [str(x) for x in H["models"]]
X = json.load(open((_R + "/work/fix/mmlu_root2.json")))["reproduce"]
report("MMLU-Redux, 79 HELM models", H["E_o"].mean(1), H["E_c"].mean(1), hm)
D = json.load(open((_R + "/work/fix/plat_matrix.json"))); D = {b: v for b, v in D.items() if v["models"]}; pm = sorted(next(iter(D.values()))["models"])
READ = ("hotpotqa", "squad", "drop")
for nm, bs in (("cleaned benchmarks, 11 one-answer sets", [b for b in D if b not in READ]), ("cleaned benchmarks, all 14 sets", list(D))):
    Mo = np.concatenate([np.array([[x is not True for x in D[b]["models"][m]["orig"]] for m in pm], float) for b in bs], 1); Ep = np.concatenate([np.array([[(x is False) for x in D[b]["models"][m]["plat"]] for m in pm], float) for b in bs], 1)
    report(nm, Mo.mean(1), Ep.mean(1), pm)
per = []
for b in D:
    Mo = np.array([[x is not True for x in D[b]["models"][m]["orig"]] for m in pm], float); Ep = np.array([[(x is False) for x in D[b]["models"][m]["plat"]] for m in pm], float)
    iu = list(itertools.combinations(range(len(pm)), 2)); mo, mc = Mo.mean(1), Ep.mean(1); f = sum(1 for a, c in iu if (mo[a] - mo[c]) * (mc[a] - mc[c]) < 0); t = sum(1 for a, c in iu if mo[a] != mo[c] and mc[a] != mc[c]); per.append((b, f, t))
OUT["per_benchmark_flips"] = {b: [f, t] for b, f, t in per}; print("per benchmark (pairs that change order / pairs untied under both keys):", "; ".join(f"{b} {f}/{t}" for b, f, t in per))
json.dump(OUT, open((_R + "/work/fix/rank_flip.json"), "w"), indent=1)
