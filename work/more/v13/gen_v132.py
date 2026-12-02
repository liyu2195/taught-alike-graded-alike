"""(2026-11-25) Macros and the rank-flip table for paper v13.2, from stored outputs only:
v13_aha_checks.json, v13_amplify.json (cross-base intervals), v13_flip.json, v13_recuse_free.json.
Writes paper/nums_v132.tex and tab_flip132.tex; refuses to overwrite a macro that an earlier nums file defines.
usage: python3 -I gen_v132.py"""
import os as _os
_R = _os.path.dirname(_os.path.abspath(__file__))
while not _os.path.exists(_os.path.join(_R, ".repo_root")) and _os.path.dirname(_R) != _R: _R = _os.path.dirname(_R)
import json, glob, re
from decimal import Decimal, ROUND_HALF_UP
V = (_R + "/work/more/v13"); S = (_R + "/paper")
def r(x, d=2, tex=True):
    q = Decimal(repr(float(x))).quantize(Decimal(10) ** -d, rounding=ROUND_HALF_UP); s = f"{q:.{d}f}"
    if Decimal(s) == 0: s = s.lstrip("-")
    return s.replace("-", "$-$") if tex else s
WORD = {1: "first", 2: "second", 3: "third", 4: "fourth", 5: "fifth", 6: "sixth", 7: "seventh", 8: "eighth"}
A = json.load(open(f"{V}/v13_aha_checks.json")); AMP = json.load(open(f"{V}/v13_amplify.json"))
F = json.load(open(f"{V}/v13_flip.json")); RF = json.load(open(f"{V}/v13_recuse_free.json"))
M = {}
# (a) teachers: agreement across bases
to, tl = A["a"]["T_O"], A["a"]["T_L8"]
assert abs(to["cross_base"] - AMP["T_O"]["cross_base"]) < 1e-9 and abs(tl["cross_base"] - AMP["T_L8"]["cross_base"]) < 1e-9
M["VampCrossTO"] = r(to["cross_base"], 1); M["VampCrossGapTO"] = r(-to["gain_cross"], 1)
lo, hi = AMP["T_O"]["ci"]["gain_cross"]; M["VampCrossGapTOCi"] = f"[{r(-hi, 1)}, {r(-lo, 1)}]"
M["VampCrossGapTL"] = r(-tl["gain_cross"], 1); lo, hi = AMP["T_L8"]["ci"]["gain_cross"]; M["VampCrossGapTLCi"] = f"[{r(-hi, 1)}, {r(-lo, 1)}]"
M["VampCrossAboveTO"] = str(to["n_cross_above"]); M["VampCrossAboveTL"] = str(tl["n_cross_above"]); M["VampPairsTL"] = str(tl["pairs"])
M["VampSameTeachTO"] = r(to["same_teacher_cross_base"], 1); M["VampSameTeachTL"] = r(tl["same_teacher_cross_base"], 1)
M["VinhSlopeCross"] = r(to["slope_cross"]); M["VinhRCross"] = r(to["r_cross"]); M["VinhSlopeCrossL"] = r(tl["slope_cross"]); M["VinhRCrossL"] = r(tl["r_cross"])
# (b) more accurate judges pass on less
# (c) the rank flip
bestT = min(F["T"]["H_rank_judges"]); bestO = min(F["O"]["H_rank_judges"]); bestL = min(F["L8"]["H_rank_judges"])
assert bestT == bestO == 5, (bestT, bestO)
M["VflipHBest"] = WORD[bestT]; M["VflipHBestL"] = WORD[bestL]
assert all(F[b]["graders"]["adaptive"]["rank"]["H"] == 1 and F[b]["graders"]["recuse"]["rank"]["H"] == 1 for b in F)
gT = F["T"]["graders"]; M["VflipHAllT"] = WORD[gT["all"]["rank"]["H"]]
NAME = {"C": "Claude Haiku 5.5", "CS": "Claude Sonnet 5.5", "MF": "Gemini 3.6 Flash", "ML": "Gemini 3.5 Flash-Lite", "OM": "GPT-5.4 mini",
        "ON": "GPT-5.4 nano", "Q7": "Qwen2.5-7B", "Q3": "Qwen2.5-3B", "P5": "Phi-3.5-mini", "P3": "Phi-3-mini", "G8": "Granite-3.1-8B",
        "G2": "Granite-3.1-2B"}
M["VflipAllChampT"] = NAME[gT["all"]["champion"]]; M["VflipAdaptRhoT"] = r(gT["adaptive"]["rho"]); M["VflipAllRhoT"] = r(gT["all"]["rho"])
M["VflipOwnFirstT"] = str(F["T"]["own_first"])
assert F["T"]["humans_last"] == "ON" and gT["ON"]["champion"] == "ON"
rows = [("Human vote", "people"), ("GPT-5.4 nano", "ON"), ("Claude Sonnet 5.5", "CS"), ("Qwen2.5-7B", "Q7"),
        ("Mean of all judges", "all"), ("Blind recusal", "adaptive")]
body = ["\\begin{tabular}{@{}lccll@{}}", "\\toprule", " & \\multicolumn{2}{c}{Rank of the students of} & & \\\\", "\\cmidrule(lr){2-3}",
        "Grader & people & GPT-5.4 nano & Champion & $\\rho$ \\\\", "\\midrule"]
for lab, k in rows:
    o = gT[k]; ch = o["champion"]
    champ = "its own" if ch == k else ("people's" if ch == "H" else NAME[ch] + "'s")
    if k == "people": champ = "its own"
    rho = "" if k == "people" else r(o["rho"])
    if k == "adaptive": body.append("\\addlinespace[1pt]")
    body.append(f"{lab} & {o['rank']['H']} & {o['rank']['ON']} & {champ} & {rho} \\\\")
body += ["\\bottomrule", "\\end{tabular}"]
open(f"{S}/tab_flip132.tex", "w").write("\n".join(body) + "\n")
# (d) recused grade: raw agreement against judge-centred grades (blind procedure, steps 1-3)
for b, s in (("T", "T"), ("O", "O"), ("L8", "L")):
    M[f"VrfRaw{s}"] = r(RF[b]["rho_free_raw"]); M[f"VrfCen{s}"] = r(RF[b]["rho_free_centred"])
    assert RF[b]["H_assigned_to"] in (1, 2)
# write, refusing clashes with earlier macro files
old = set()
for f in glob.glob(f"{S}/nums*.tex"):
    if f.endswith("nums_v132.tex"): continue
    old |= set(re.findall(r"\\newcommand\{\\(\w+)\}", open(f).read()))
clash = sorted(set(M) & old); assert not clash, clash
open(f"{S}/nums_v132.tex", "w").write("".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in M.items()))
for k, v in M.items(): print(k, "=", v)
print(open(f"{S}/tab_flip132.tex").read())
