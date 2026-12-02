"""(2026-11-25) Macros and the public-verdicts table for paper v13.3: the public reward-model test of blind recusal (v13_pubrm.json).
Writes paper/nums_v133.tex and tab_recpub133.tex (tab_recpub13.tex with a fourth column); refuses macro clashes.
usage: python3 -I gen_v133.py"""
import os as _os
_R = _os.path.dirname(_os.path.abspath(__file__))
while not _os.path.exists(_os.path.join(_R, ".repo_root")) and _os.path.dirname(_R) != _R: _R = _os.path.dirname(_R)
import json, glob, re
from decimal import Decimal, ROUND_HALF_UP
V = (_R + "/work/more/v13"); S = (_R + "/paper")
def r(x, d=2):
    q = Decimal(repr(float(x))).quantize(Decimal(10) ** -d, rounding=ROUND_HALF_UP); s = f"{q:.{d}f}"
    if Decimal(s) == 0: s = s.lstrip("-")
    return s.replace("-", "$-$")
def ci(v, d=2): return f"[{r(v[0], d)}, {r(v[1], d)}]"
D = json.load(open(f"{V}/v13_pubrm.json")); pt, CI = D["point"], D["ci"]
NAME = {"C": "Claude Haiku 5.5", "CS": "Claude Sonnet 5.5", "MF": "Gemini 3.6 Flash", "ML": "Gemini 3.5 Flash-Lite", "OM": "GPT-5.4 mini",
        "ON": "GPT-5.4 nano", "Q7": "Qwen2.5-7B", "Q3": "Qwen2.5-3B", "P5": "Phi-3.5-mini", "P3": "Phi-3-mini", "G8": "Granite-3.1-8B", "G2": "Granite-3.1-2B"}
from scipy.stats import spearmanr
hv = [D["human_agreement"][m] for m in D["models"]]
one = {j: spearmanr([D["grades"][j][m] for m in D["models"]], hv)[0] for j in D["grades"]}
best = max(one, key=one.get); assert abs(one[best] - pt["best"]) < 1e-12
lo_one, hi_one = min(one.values()), max(one.values())
assert D["clusters"] == {"C": 2, "CS": 2, "MF": 2, "ML": 2, "OM": 2, "ON": 2, "Q7": 1, "Q3": 1, "P5": 1, "P3": 1, "G8": 1, "G2": 1}
M = dict(VrmN=str(len(D["models"])), VrmPairs=f"{D['pairs']:,}".replace(",", "{,}"), VrmOne=r(pt["one"]), VrmOneCi=ci(CI["one"]), VrmBest=r(pt["best"]), VrmBestJudge=NAME[best], VrmOneLo=r(lo_one), VrmOneHi=r(hi_one),
         VrmAll=r(pt["all"]), VrmAllCi=ci(CI["all"]), VrmRec=r(pt["recuse"]), VrmAda=r(pt["adaptive"]), VrmAdaCi=ci(CI["adaptive"]),
         VrmPolar=r(pt["polar"]), VrmPolarCi=ci(CI["polar"]), VrmW=r(pt["w"]),
         VrmGainOne=r(D["adaptive-one"]["point"]), VrmGainOneCi=ci(D["adaptive-one"]["ci"]),
         VrmGainAll=r(D["adaptive-all"]["point"]), VrmGainAllCi=ci(D["adaptive-all"]["ci"]),
         VrmGainBest=r(D["adaptive-best"]["point"]), VrmGainBestCi=ci(D["adaptive-best"]["ci"]),
         VrmKinQwen=r(pt["kin_qwen"]), VrmKinQwenCi=ci(CI["kin_qwen"]), VrmKinGemini=r(pt["kin_gemini"]), VrmKinGeminiCi=ci(CI["kin_gemini"]),
         VrmKinGpt=r(pt["kin_gpt"]), VrmKinGptCi=ci(CI["kin_gpt"]))
# the table: tab_recpub13.tex plus a column for the public reward models
T = open(f"{S}/tab_recpub13.tex").read().splitlines()
col = {"Chatbots": M["VrmN"], "One judge (mean over judges)": f"{M['VrmOne']} {M['VrmOneCi']}", "Best single judge (picked with labels)": f"{M['VrmBest']} {ci(CI['best'])}",
       "All judges": f"{M['VrmAll']} {M['VrmAllCi']}", "Recusal found from agreement": f"{M['VrmRec']} {ci(CI['recuse'])}",
       "\\quad mixed with all judges": f"{M['VrmAda']} {M['VrmAdaCi']}", "Rank correlation of the two groups ($\\rho$)": M["VrmPolar"],
       "Weight of recusal ($w$)": M["VrmW"], "Mixed minus one judge": f"{M['VrmGainOne']} {M['VrmGainOneCi']}",
       "Mixed minus all judges": f"{r(D['adaptive-all']['point'], 3)} {ci(D['adaptive-all']['ci'], 3)}"}
out = []
for l in T:
    if l.startswith("\\begin{tabular}"): l = "\\begin{tabular}{@{}lcccc@{}}"
    elif l.startswith(" & Arena-Hard"): l = l.replace("\\\\", "& Public reward models, our judges \\\\")
    else:
        key = l.split(" & ")[0]
        if key in col: l = l.replace(" \\\\", f" & {col[key]} \\\\"); col.pop(key)
        if key == "Chatbots": l = l.replace("Chatbots", "Models", 1)
    out.append(l)
assert not col, col
open(f"{S}/tab_recpub133.tex", "w").write("\n".join(out) + "\n")
old = set()
for f in glob.glob(f"{S}/nums*.tex"):
    if f.endswith("nums_v133.tex"): continue
    old |= set(re.findall(r"\\newcommand\{\\(\w+)\}", open(f).read()))
clash = sorted(set(M) & old); assert not clash, clash
open(f"{S}/nums_v133.tex", "w").write("".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in M.items()))
for k, v in M.items(): print(k, "=", v)
print("\n".join(out))
