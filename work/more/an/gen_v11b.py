"""(2026-11-25) Version 11, second part: macros (nums_v11b.tex) and an appendix table (tab_public11.tex) for the results restored from
version 4, recomputed where they read RewardBench 2 with the corrected loader (rb/rb_common.py keys rows by subset and id):
  fix/rb_evlevel.json   error correlation of two reward models of AllenAI's sweep by what differs between their recipes
  fix/rb_extra.json     effective number of the 142 public reward models (equal votes; one vote per developer; common difficulty removed)
  fix/rb_price2.json    accuracy of held-out ensembles predicted from recipes (Proposition, Appendix) against one shared correlation and
                        independent errors
  fix/mmlu_family.json  HELM: partial error correlation of two models of one series, of one lab and another series, and of two labs
  fix/ceiling.json      fourteen cleaned benchmarks: effective number of the 17 models by the original and the cleaned targets
  an/v11_amp.json       agreement of two judges against the agreement of their students (no reference)
usage: python3 -I gen_v11b.py [paper source folder]"""
import os as _os
_R = _os.path.dirname(_os.path.abspath(__file__))
while not _os.path.exists(_os.path.join(_R, ".repo_root")) and _os.path.dirname(_R) != _R: _R = _os.path.dirname(_R)
import sys, json, re
SRC = sys.argv[1] if len(sys.argv) > 1 else (_R + "/paper"); F = (_R + "/work/fix"); A = (_R + "/work/more/an")
mac = {}
for fn in ("nums", "nums_m", "nums_r", "nums_v6", "nums_v8", "nums_v9", "nums_v10", "nums_v10a", "nums_v11"):
    for name, val in re.findall(r"\\newcommand\{\\([A-Za-z]+)\}\{(.*)\}\s*$", open(f"{SRC}/{fn}.tex").read(), re.M): mac[name] = val
new = {}
def put(k, v):
    assert re.fullmatch(r"[A-Za-z]+", k), k; assert k not in new and k not in mac, ("macro exists", k); new[k] = str(v)
def f(x, d): return f"{x:.{d}f}"
def ci(c, d): return "[" + ", ".join(f(v, d) for v in c) + "]"
LAD = json.load(open(f"{F}/rb_evlevel.json"))["A"]["ladder"]
for k, nm in (("phi|seed", "Seed"), ("phi|hp", "Hp"), ("phi|data", "Data"), ("phi|base other pretrain", "Base"), ("phi|base+data", "BaseData"), ("phi|other family", "Dev")):
    put(f"Vlad{nm}", f(LAD[k][0], 2)); put(f"Vlad{nm}Ci", ci(LAD[k][1:3], 2))
NE = json.load(open(f"{F}/rb_extra.json"))["neff"]
put("VpoolEq", f(NE["142 reward models|phi|equal"][0], 1)); put("VpoolEqCi", ci(NE["142 reward models|phi|equal"][1:3], 1))
put("VpoolDev", f(NE["142 reward models|phi|one per developer"][0], 1)); put("VpoolDevCi", ci(NE["142 reward models|phi|one per developer"][1:3], 1))
put("VpoolRoot", f(NE["142 reward models|partial|equal"][0], 1)); put("VpoolRootCi", ci(NE["142 reward models|partial|equal"][1:3], 1))
put("VpoolAllen", f(NE["102 AllenAI runs|phi|equal"][0], 1)); put("VpoolOther", f(NE["40 models of 16 other developers|phi|equal"][0], 1))
P2 = json.load(open(f"{F}/rb_price2.json"))
for kind, nm in (("random", ""), ("one branch", "Branch")):
    put(f"Vprice{nm}Mae", f(100 * P2[kind]["lineage"]["mae"], 1)); put(f"Vprice{nm}Shared", f(100 * P2[kind]["one shared value"]["mae"], 1))
    put(f"Vprice{nm}Indep", f(100 * P2[kind]["errors average out"]["mae"], 1)); put(f"Vprice{nm}N", f"{P2[kind]['n']:,}".replace(",", "{,}"))
    put(f"Vprice{nm}Wins", P2[kind]["lineage beats one shared value in splits"])
MF = json.load(open(f"{F}/mmlu_family.json"))["stats"]
put("VgenSeries", f(MF["partial|same series"][0], 2)); put("VgenSeriesCi", ci(MF["partial|same series"][1:3], 2)); put("VgenLab", f(MF["partial|same lab, other series"][0], 2))
put("VgenOther", f(MF["partial|other lab"][0], 2)); put("VgenGap", "$+" + f(MF["partial|same series - other lab"][0], 2) + "$"); put("VgenGapCi", ci(MF["partial|same series - other lab"][1:3], 2))
put("VgenEqCap", f(MF["partial|at equal capability: same series"][0], 2))
CE = json.load(open(f"{F}/ceiling.json"))
assert f(CE["14 cleaned benchmarks: 17 models, original keys"]["equal"], 1) == mac["cNeffOrig"] and f(CE["14 cleaned benchmarks: 17 models, cleaned keys"]["equal"], 1) == mac["cNeffClean"]
PR = json.load(open(f"{F}/plat_root2.json"))                     # Platinum: share removed on the eleven sets with one answer, and by the wrong labels alone
s11 = PR["groups"]["11 sets with one answer"]["share"]; assert f(100 * s11[0], 1) == mac["cShare"]; put("VplatShareCi", ci([100 * v for v in s11[1:3]], 1))
rv = PR["revised keys only (rejected questions removed)"]["11 sets with one answer"]; assert f"{100 * rv['share']:.0f}" == mac["cLabels"]
put("VplatLabelsCi", ci([100 * v for v in rv["ci"]], 0))
DG = json.load(open(f"{A}/v11_dig.json"))                       # the rank each grader gives its own students, on all three bases
own = [DG[b]["graders"]["rank_matrix"][g][g] for b in ("T", "O", "L8") for g in DG[b]["graders"]["rank_matrix"]]
assert str(sum(r == 1 for r in own)) == mac["VgrFirstAll"] and str(len(own)) == mac["VgrSourcesAll"]; put("VgrWorstAll", {2: "second", 3: "third", 4: "fourth", 5: "fifth"}[max(own)])
AM = json.load(open(f"{A}/v11_amp.json"))
for b, s in (("T", "T"), ("O", "O"), ("L8", "L")):
    e = AM[b]; put(f"VampTeach{s}", f(100 * e["teachers"], 1)); put(f"VampStud{s}", f(100 * e["students"], 1)); put(f"VampDiff{s}", "$+" + f(100 * e["diff"], 1) + "$")
    put(f"VampDiff{s}Ci", ci([100 * v for v in e["diff_ci"]], 1)); put(f"VampAbove{s}", e["above"]); put(f"VampPairs{s}", e["pairs"])
open(f"{SRC}/nums_v11b.tex", "w").write("% generated by gen_v11b.py from the stored analysis files\n" + "".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in new.items()))
m = {**mac, **new}
L = ["\\begin{tabular}{@{}lcc@{}}", "\\toprule", "What differs between two reward models of the sweep & Error correlation & 95\\% interval \\\\", "\\midrule",
     f"Only the seed & {m['VladSeed']} & {m['VladSeedCi']} \\\\", f"The learning rate or the number of epochs & {m['VladHp']} & {m['VladHpCi']} \\\\",
     f"The preference data & {m['VladData']} & {m['VladDataCi']} \\\\", f"The base, from another pretrained model & {m['VladBase']} & {m['VladBaseCi']} \\\\",
     f"The base and the data & {m['VladBaseData']} & {m['VladBaseDataCi']} \\\\", f"The developer (a sweep model and another developer's) & {m['VladDev']} & {m['VladDevCi']} \\\\",
     "\\addlinespace[2pt]", "\\multicolumn{3}{@{}l}{\\emph{Effective number of independent reward models}}\\\\",
     f"142 public reward models of 17 developers, equal votes & {m['VpoolEq']} & {m['VpoolEqCi']} \\\\", f"\\quad one vote per developer & {m['VpoolDev']} & {m['VpoolDevCi']} \\\\",
     f"\\quad with the difficulty common to all developers removed & {m['VpoolRoot']} & {m['VpoolRootCi']} \\\\",
     "\\addlinespace[2pt]", "\\multicolumn{3}{@{}l}{\\emph{Accuracy of held-out ensembles: mean absolute error of the prediction (points)}}\\\\",
     f"{m['VpriceN']} random ensembles: from recipes; one shared correlation; independent errors & \\multicolumn{{2}}{{c}}{{{m['VpriceMae']}; {m['VpriceShared']}; {m['VpriceIndep']}}} \\\\",
     f"{m['VpriceBranchN']} ensembles inside one branch: the same three & \\multicolumn{{2}}{{c}}{{{m['VpriceBranchMae']}; {m['VpriceBranchShared']}; {m['VpriceBranchIndep']}}} \\\\",
     "\\bottomrule", "\\end{tabular}"]
open(f"{SRC}/tab_public11.tex", "w").write("\n".join(L) + "\n")
print(len(new), "macros; wrote nums_v11b.tex, tab_public11.tex")
for k, v in new.items(): print(f"  {k} = {v}")
