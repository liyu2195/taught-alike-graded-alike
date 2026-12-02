"""(2026-11-25) The crown in public verdicts: Arena-Hard-Auto v0.1, the four judges that graded the 19 core models (v13_ah.json). Each judge's
grades are ranked over the 19 models; a judge's credit to a model is the model's rank by that judge minus its mean rank by the other three
(positive = placed higher). Same maker: Claude-3-Opus with the four Claude models, GPT-4-1106 with the four GPT models, Gemini-1.5-Pro with
Gemini Pro, Llama-3-70B with Llama-2-70B. Intervals: the 500 prompts resampled (1,000; seed 37).
usage: python3 -I v13_ah_crown.py   (writes v13/v13_ah_crown.json)"""
import os as _os
_R = _os.path.dirname(_os.path.abspath(__file__))
while not _os.path.exists(_os.path.join(_R, ".repo_root")) and _os.path.dirname(_R) != _R: _R = _os.path.dirname(_R)
import json, glob, os, collections, numpy as np
from scipy.stats import rankdata
AH = json.load(open((_R + "/work/more/v13/v13_ah.json"))); J, M = AH["core_judges"], AH["core_models"]
P = (_R + "/work/more/v13/pub/ah_compact")
SC1 = {"B>>A": 1, "B>A": 1, "A=B": 0.5, "B=A": 0.5, "A>B": 0, "A>>B": 0}; SC2 = {"A>>B": 1, "A>B": 1, "A=B": 0.5, "B=A": 0.5, "B>A": 0, "B>>A": 0}
MK = lambda x: "OpenAI" if x.startswith("gpt") else "Anthropic" if x.startswith("claude") else "Google" if x.startswith("gemini") else "Meta" if x.startswith("llama") else "other"
QS = None; S = None
V = {}
for j in J:
    for m in M:
        V[(j, m)] = {qq: (SC1.get(a), SC2.get(b)) for qq, a, b in json.load(open(f"{P}/{j}__{m}.json")) if qq is not None}
QS = sorted({qq for v in V.values() for qq in v}); qi = {qq: i for i, qq in enumerate(QS)}
S = np.full((len(J), len(M), len(QS), 2), np.nan)
for (j, m), v in V.items():
    for qq, (a, b) in v.items():
        S[J.index(j), M.index(m), qi[qq], 0] = np.nan if a is None else a; S[J.index(j), M.index(m), qi[qq], 1] = np.nan if b is None else b
pres = ~np.isnan(S)
def crown(wq, mi=None):
    wt = wq[None, None, :, None] * pres; G = np.nansum(np.nan_to_num(S) * wt, (2, 3)) / wt.sum((2, 3))
    Mloc = M if mi is None else [M[i] for i in mi]
    if mi is not None: G = G[:, mi]
    R = np.array([rankdata(G[a]) for a in range(len(J))])          # higher grade = higher rank number
    cred = np.array([[R[a, k] - np.mean(np.delete(R[:, k], a)) for k in range(len(Mloc))] for a in range(len(J))])
    same = [cred[a, k] for a in range(len(J)) for k in range(len(Mloc)) if MK(J[a]) == MK(Mloc[k])]
    other = [cred[a, k] for a in range(len(J)) for k in range(len(Mloc)) if MK(J[a]) != MK(Mloc[k])]
    byj = {J[a]: (float(np.mean([cred[a, k] for k in range(len(Mloc)) if MK(J[a]) == MK(Mloc[k])])) if any(MK(J[a]) == MK(x) for x in Mloc) else np.nan) for a in range(len(J))}
    return float(np.mean(same)), float(np.mean(other)), byj
s0, o0, b0 = crown(np.ones(len(QS))); rng = np.random.default_rng(37); dr = [crown(np.bincount(rng.integers(0, len(QS), len(QS)), minlength=len(QS)).astype(float)) for _ in range(1000)]
qq = lambda v: [float(np.quantile(v, 0.025)), float(np.quantile(v, 0.975))]
OUT = dict(same=s0, other=o0, diff=s0 - o0, diff_ci=qq([d[0] - d[1] for d in dr]), same_ci=qq([d[0] for d in dr]),
           by_judge=b0, by_judge_ci={j: qq([d[2][j] for d in dr]) for j in J}, n_same=sum(MK(j) == MK(m) for j in J for m in M))
rng2 = np.random.default_rng(41); d2 = []
for _ in range(1000):
    mi = rng2.integers(0, len(M), len(M))
    if not any(MK(j) == MK(M[i]) for j in J for i in mi): continue
    s_, o_, _ = crown(np.bincount(rng2.integers(0, len(QS), len(QS)), minlength=len(QS)).astype(float), mi); d2.append(s_ - o_)
OUT["diff_ci_two_way"] = qq(d2); OUT["diff_two_way_positive"] = float(np.mean(np.array(d2) > 0)); OUT["n_two_way"] = len(d2)
nl = [j for j in J if not j.startswith("llama")]
OUT["same_without_llama"] = float(np.mean([v for j in nl for v in [b0[j]] * sum(MK(j) == MK(m) for m in M)]))
json.dump(OUT, open((_R + "/work/more/v13/v13_ah_crown.json"), "w"), indent=1)
print(json.dumps(OUT, indent=1))
