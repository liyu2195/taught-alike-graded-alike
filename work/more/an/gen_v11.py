"""(2026-11-25) Version 11 of the paper: macros for the numbers new in version 11 (nums_v11.tex), the two halves of the main-text table of
headline numbers (tab_head11_keys.tex, tab_head11_teach.tex) and two appendix tables (tab_graders11.tex: the rank that each of thirteen graders
gives each of thirteen groups of students on SmolLM2-1.7B; tab_matched11.tex: each judge against the real judge most like it).
Reads the macros already generated (nums*.tex in the paper source) and the analysis files:
  an/v11_dig.json   graders as references (twelve judges and the human vote) and the control matched on accuracy and taste for length
  an/v11_mmlu.json  the part of the correlation that wrong keys add (Lemma 1); the best model's misses on wrong keys; the key's ceiling
usage: python3 -I gen_v11.py [paper source folder]"""
import os as _os
_R = _os.path.dirname(_os.path.abspath(__file__))
while not _os.path.exists(_os.path.join(_R, ".repo_root")) and _os.path.dirname(_R) != _R: _R = _os.path.dirname(_R)
import sys, json, re
SRC = sys.argv[1] if len(sys.argv) > 1 else (_R + "/paper"); A = (_R + "/work/more/an")
mac = {}
for fn in ("nums", "nums_m", "nums_r", "nums_v6", "nums_v8", "nums_v9", "nums_v10", "nums_v10a"):
    for name, val in re.findall(r"\\newcommand\{\\([A-Za-z]+)\}\{(.*)\}\s*$", open(f"{SRC}/{fn}.tex").read(), re.M): mac[name] = val
WORD = {0: "none", 1: "one", 2: "two", 3: "three", 4: "four", 5: "five", 6: "six", 7: "seven", 8: "eight", 9: "nine", 10: "ten", 11: "eleven", 12: "twelve", 13: "thirteen"}
def fd(x, d):
    s = f"{x:.{d}f}"
    return s.lstrip("-") if float(s) == 0 else s
def num(x, d=2):
    s = fd(x, d); return "$-$" + s[1:] if s.startswith("-") else s
def sg(x, d=2):
    s = fd(x, d)
    if float(s) == 0: return s
    return "$-$" + s[1:] if s.startswith("-") else "$+$" + s
def ci(c, d=2, k=1): return "[" + ", ".join(num(k * v, d) for v in c) + "]"
new = {}
def put(k, v):
    assert re.fullmatch(r"[A-Za-z]+", k), k; assert k not in new and k not in mac, ("macro exists", k); new[k] = str(v)
D = json.load(open(f"{A}/v11_dig.json")); assert D["NB"] == 1000
MU = json.load(open(f"{A}/v11_mmlu.json")); me, mc = MU["est"], MU["ci"]
NAME = json.load(open(f"{A}/v6_swap.json"))["names"]; NAME["H"] = "human vote"
# ---- graders: twelve judges and the human vote, each grading thirteen groups of students
for b, s in (("T", "T"), ("O", "O"), ("L8", "L")):
    g = D[b]["graders"]; c = D[b]["ci"]
    put(f"VgrFirst{s}", WORD[g["first"]]); put(f"VgrFirst{s}N", g["first"]); put(f"VgrFirst{s}Ci", f"[{c['first'][0]:.0f}, {c['first'][1]:.0f}]")
    put(f"VgrSources{s}", WORD[g["sources"]]); put(f"VgrSources{s}N", g["sources"]); put(f"VgrChamp{s}", WORD[g["champions"]]); put(f"VgrChamp{s}N", g["champions"]); put(f"VgrChamp{s}Ci", f"[{c['champions'][0]:.0f}, {c['champions'][1]:.0f}]")
    put(f"VgrRho{s}", num(g["rank_corr_mean"])); put(f"VgrRho{s}Ci", ci(c["rank_corr_mean"])); put(f"VgrRhoMin{s}", num(g["rank_corr_min"]))
    put(f"VgrFirstJudges{s}", WORD[g["first_judges"]]); put(f"VgrHRankJudges{s}", fd(g["rank_H_under_judges"], 1)); assert g["rank_H_under_H"] == 1
    put(f"VgrFirst{s}Cap", WORD[g["first"]].capitalize()); put(f"VgrRhoApi{s}", num(g["rho_api"])); put(f"VgrRhoOpen{s}", num(g["rho_open"])); put(f"VgrRhoCross{s}", num(g["rho_cross"]))
    put(f"VgrRhoCross{s}Ci", ci(c["rho_cross"])); put(f"VgrRhoHApi{s}", num(g["rho_H_api"])); put(f"VgrRhoHOpen{s}", num(g["rho_H_open"]))
assert D["L8"]["graders"]["first"] == D["L8"]["graders"]["sources"]           # at 8B every grader crowns its own students
put("VgrFirstAll", sum(D[b]["graders"]["first"] for b in ("T", "O", "L8"))); put("VgrSourcesAll", sum(D[b]["graders"]["sources"] for b in ("T", "O", "L8")))
# ---- the control matched on accuracy and taste for length: the real judge of another series most like the teacher
for b, s in (("T", "T"), ("O", "O"), ("L8", "L")):
    m = D[b]["matched_summary"]
    put(f"VmcOwn{s}", num(m["own"])); put(f"VmcMatch{s}", num(m["matched"])); put(f"VmcGap{s}", sg(m["gap"])); put(f"VmcGap{s}Ci", ci(m["gap_t"]))
    put(f"VmcPos{s}", WORD[m["n_pos"]]); put(f"VmcN{s}", WORD[m["n"]]); put(f"VmcAgOwn{s}", fd(100 * m["agree_own"], 1)); put(f"VmcAgMatch{s}", fd(100 * m["agree_matched"], 1))
    put(f"VmcAgGap{s}", sg(m["gap_agree"], 1)); put(f"VmcAgGap{s}Ci", ci(m["gap_agree_t"], 1)); put(f"VmcAgPos{s}", WORD[m["n_pos_agree"]])
put("VmcPosAll", sum(D[b]["matched_summary"]["n_pos"] for b in ("T", "O", "L8"))); put("VmcNAll", sum(D[b]["matched_summary"]["n"] for b in ("T", "O", "L8")))
assert mac["VagOwnTD"] == fd(100 * D["T"]["matched_summary"]["agree_own"], 1)   # the same students and pairs as version 10's agreement
dist = [v["dist"] for b in ("T", "O", "L8") for v in D[b]["matched"].values()]; put("VmcDistMax", fd(max(dist), 0))
# ---- MMLU: the best model's misses, the key's ceiling, the part of the correlation that wrong keys add
bi = MU["best"]; put("VbestName", MU["names"][bi]); put("VbestAcc", fd(100 * MU["best_acc_orig"], 1)); put("VbestMiss", MU["best_misses"]); put("VbestMissKnown", MU["best_misses_known"])
put("VbestMissRedux", MU["best_misses_redux"]); put("VbestShareKnown", fd(100 * me[f"miss_known|{bi}"], 0)); put("VbestShareKnownCi", ci(mc[f"miss_known|{bi}"], 0, 100))
put("VbestShareRedux", fd(100 * me[f"miss_redux|{bi}"], 0)); put("VbestShareReduxCi", ci(mc[f"miss_redux|{bi}"], 0, 100)); put("Vceiling", fd(100 * me["ceiling"], 1))
lo = min(range(12), key=lambda j: me[f"miss_known|{j}"]); put("VworstName", MU["names"][lo]); put("VworstShareKnown", fd(100 * me[f"miss_known|{lo}"], 0))
for g, s in (("helm70", "HelmLow"), ("helm80", "HelmTop"), ("frontier", "Front")):
    put(f"VkeyPart{s}", num(me[f"keypart|{g}"])); put(f"VkeyPart{s}Ci", ci(mc[f"keypart|{g}"])); put(f"Vbetween{s}", num(me[f"between|{g}"]))
assert mac["VforcRFront"] == num(me["between|frontier"]), (mac["VforcRFront"], me["between|frontier"])
for k in new: assert k not in mac
open(f"{SRC}/nums_v11.tex", "w").write("% generated by gen_v11.py from the stored analysis files\n" + "".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in new.items()))
m = {**mac, **new}
# ---- the main-text table of headline numbers
L = ["\\begin{tabular}{@{}l@{\\hskip 4pt}c@{\\hskip 5pt}c@{}}", "\\toprule", " & Estimate & 95\\% interval \\\\", "\\midrule",
     "\\multicolumn{3}{@{}l}{\\emph{All twelve frontier models give one answer against the key}}\\\\",
     f"Questions: experts' keys; wrong by a source & {m['VunanAll']}: {m['VunanRedux']}; {m['VsrcWrong']} & \\\\",
     f"\\quad open; key upheld & {m['VsrcOpenN']}; {m['VsrcUpheldN']} & \\\\",
     f"\\quad share of the error covariance (\\%) & {m['VcovUnan']} & {m['VcovUnanCi']} \\\\",
     f"Experts' keys when $\\ge$2 / $\\ge$8 / 12 agree (\\%) & \\multicolumn{{2}}{{c}}{{{m['VunanRTwo']} / {m['VunanREight']} / {m['VunanRTwelve']}}} \\\\",
     "\\addlinespace[2pt]", "\\multicolumn{3}{@{}l}{\\emph{Wrong keys among the misses of frontier models (\\%)}}\\\\",
     f"Joint misses: experts' keys; all known wrong & {m['VkeyFrontRedux']}; {m['VkeyFront']} & {m['VkeyFrontCi']} \\\\",
     f"Best model's misses: experts'; all known & {m['VbestShareRedux']}; {m['VbestShareKnown']} & {m['VbestShareKnownCi']} \\\\",
     "\\addlinespace[2pt]", "\\multicolumn{3}{@{}l}{\\emph{Covariance removed by the experts' keys (\\%)}}\\\\",
     f"Earlier models below 70\\% & {m['VremHelmLowD']} & {m['VremHelmLowDCi']}$^{{\\ast}}$ \\\\",
     f"\\quad 70--80\\%; 80\\% or more & {m['VremHelmMidD']}; {m['VremHelmTopD']} & \\\\",
     f"\\quad frontier models & {m['VremFrontD']} & {m['VremFrontDCi']}$^{{\\ast}}$ \\\\",
     f"\\quad frontier minus earlier, 80\\% or more & {m['VremdD']} & {m['VremdDCi']}$^{{\\ast}}$ \\\\",
     f"Frontier, all {m['VnWrongAll']} known wrong keys & {m['VcovSrc']} & {m['VcovSrcCi']} \\\\",
     "\\addlinespace[2pt]", "\\multicolumn{3}{@{}l}{\\emph{Questions two models both miss, per pair}}\\\\",
     f"Experts' keys: below 70\\%; frontier & {m['VcntRHelmLow']}; {m['VcntRFront']} & \\\\",
     f"Other questions: below 70\\%; frontier & {m['VcntOHelmLow']}; {m['VcntOFront']} & \\\\",
     "\\addlinespace[2pt]", "\\multicolumn{3}{@{}l}{\\emph{Error correlation of two frontier models}}\\\\",
     f"Original; experts' key; all known corrected & \\multicolumn{{2}}{{c}}{{{m['VphiOFront']}; {m['VphiRFront']}; {m['VphiSrc']}}} \\\\",
     f"Added by the experts' wrong keys (\\cref{{thm:root}}) & {m['VkeyPartFront']} & {m['VkeyPartFrontCi']} \\\\",
     # (2026-11-25) Platinum Benchmarks, macros from nums_m.tex (cShare, cLabels, cNeffOrig, cNeffClean) and nums_v11b.tex (intervals)
     "\\addlinespace[2pt]", "\\multicolumn{3}{@{}l}{\\emph{Fourteen benchmarks cleaned by hand, 17 models}}\\\\",
     "Covariance removed, one-answer sets (\\%) & \\cShare & \\VplatShareCi \\\\",
     "\\quad by the wrong labels alone & \\cLabels & \\VplatLabelsCi \\\\",
     "Independent models: original; cleaned & \\cNeffOrig; \\cNeffClean & \\\\",
     "\\bottomrule", "\\end{tabular}"]
R = ["\\begin{tabular}{@{}l@{\\hskip 4pt}c@{\\hskip 5pt}c@{}}", "\\toprule", " & Estimate & 95\\% interval \\\\", "\\midrule",
     "\\multicolumn{3}{@{}l}{\\emph{A student's error correlation with a judge (SmolLM2-1.7B)}}\\\\",
     f"Its teacher; the teacher's series partner & {m['VownT']}; {m['VkinPartT']} & \\\\",
     f"\\quad another of its group; the other group & {m['VkinKindT']}; {m['VkinOtherT']} & \\\\",
     f"Teacher minus placebo & {m['VgapT']} & {m['VgapTJ']}$^{{\\ddagger}}$ \\\\",
     f"\\quad OLMo-2-1B; Llama-3.1-8B & {m['VgapO']}; {m['VgapL']} & \\\\",
     f"Teacher minus the judge most like it & {m['VmcGapT']} & {m['VmcGapTCi']}$^{{\\ddagger}}$ \\\\",
     f"\\quad OLMo-2-1B; Llama-3.1-8B & {m['VmcGapO']}; {m['VmcGapL']} & \\\\",
     f"Own minus human-vote student, $\\phi/\\phi_{{\\max}}$ & {m['VmhNT']} & \\\\",
     f"\\quad OLMo-2-1B; Llama-3.1-8B & {m['VmhNO']}; {m['VmhNL']} & \\\\",
     # (2026-11-25) agreement without a reference; the students of two judges (macros from nums_v11b.tex)
     "\\addlinespace[2pt]", "\\multicolumn{3}{@{}l}{\\emph{Agreement without a reference (\\%, SmolLM2-1.7B)}}\\\\",
     f"Judge with own; placebo's; like judge's & \\multicolumn{{2}}{{c}}{{{m['VagOwnTD']}; {m['VagPlacTD']}; {m['VmcAgMatchT']}}} \\\\",
     "Students of two judges; the two judges & \\VampStudT; \\VampTeachT & \\\\",
     "\\quad difference & \\VampDiffT & \\VampDiffTCi \\\\",
     "\\addlinespace[2pt]", "\\multicolumn{3}{@{}l}{\\emph{Thirteen graders, thirteen student groups (SmolLM2-1.7B)}}\\\\",
     f"Graders that rank their own students first & {m['VgrFirstTN']} of 13 & {m['VgrFirstTCi']} \\\\",
     f"Distinct champions & {m['VgrChampTN']} & {m['VgrChampTCi']} \\\\",
     f"Rank correlation of two graders' orders & {m['VgrRhoT']} & {m['VgrRhoTCi']} \\\\",
     f"\\quad within API; within open; across & \\multicolumn{{2}}{{c}}{{{m['VgrRhoApiT']}; {m['VgrRhoOpenT']}; {m['VgrRhoCrossT']}}} \\\\",
     f"Credit to own students (points) & {m['VgainT']} & {m['VgainTJ']}$^{{\\ddagger}}$ \\\\",
     f"\\quad partner's; same group; other group & \\multicolumn{{2}}{{c}}{{$+${m['VgainPartT']}; $+${m['VgainKindT']}; $-${m['VgainOtherKindT']}}} \\\\",
     f"Llama-3.1-8B: own students first & {m['VgrFirstLN']} of {m['VgrSourcesLN']} & \\\\",
     # (2026-11-25) public reward models (RewardBench 2), macros from nums_v11b.tex; intervals resample recipes and prompts
     "\\addlinespace[2pt]", "\\multicolumn{3}{@{}l}{\\emph{Public reward models (RewardBench~2)}}\\\\",
     "Error correlation: seed; another developer & \\VladSeed; \\VladDev & \\\\",
     "142 public models count as & \\VpoolEq & \\VpoolEqCi$^{\\S}$ \\\\",
     "Pricing held-out ensembles, error (points) & \\VpriceMae & \\\\",
     "\\quad one shared correlation; independence & \\VpriceShared; \\VpriceIndep & \\\\",
     "\\bottomrule", "\\end{tabular}"]
open(f"{SRC}/tab_head11_keys.tex", "w").write("\n".join(L) + "\n"); open(f"{SRC}/tab_head11_teach.tex", "w").write("\n".join(R) + "\n")
# ---- appendix: the rank matrix of thirteen graders and thirteen groups (SmolLM2-1.7B), and the matched judges
ORD = ["C", "CS", "MF", "ML", "OM", "ON", "Q7", "Q3", "P5", "P3", "G8", "G2", "H"]
SH = {"C": "Hk", "CS": "Sn", "MF": "Fl", "ML": "FL", "OM": "mi", "ON": "na", "Q7": "Q7", "Q3": "Q3", "P5": "P3.5", "P3": "P3", "G8": "G8", "G2": "G2", "H": "H"}
RM = D["T"]["graders"]["rank_matrix"]
Lg = ["\\begin{tabular}{@{}l" + "c" * 13 + "@{}}", "\\toprule", "Grader $\\downarrow$ \\; group $\\rightarrow$ & " + " & ".join(SH[s] for s in ORD) + " \\\\", "\\midrule"]
for g in ORD:
    cells = []
    for s in ORD:
        r = RM[g][s]; t = f"{r}"
        if r == 1: t = f"\\textbf{{{r}}}"
        if g == s: t = f"\\underline{{{t}}}"
        cells.append(t)
    Lg.append(f"{NAME[g]} & " + " & ".join(cells) + " \\\\")
Lg += ["\\bottomrule", "\\end{tabular}"]; open(f"{SRC}/tab_graders11.tex", "w").write("\n".join(Lg) + "\n")
Lm = ["\\begin{tabular}{@{}llcccccc@{}}", "\\toprule", " & & & \\multicolumn{2}{c}{Error correlation with the teacher} & \\multicolumn{2}{c}{Agreement with the teacher (\\%)} \\\\",
      "\\cmidrule(lr){4-5}\\cmidrule(l){6-7}", "Teacher & The judge most like it & Distance & own student & its student & own student & its student \\\\", "\\midrule"]
for x, v in D["T"]["matched"].items():
    Lm.append(f"{NAME[x]} & {NAME[v['match']]} & {v['dist']:.1f} & {v['own']:.2f} & {v['matched']:.2f} & {100 * v['agree_own']:.1f} & {100 * v['agree_matched']:.1f} \\\\")
Lm += ["\\bottomrule", "\\end{tabular}"]; open(f"{SRC}/tab_matched11.tex", "w").write("\n".join(Lm) + "\n")
print(len(new), "macros; wrote nums_v11.tex, tab_head11_keys.tex, tab_head11_teach.tex, tab_graders11.tex, tab_matched11.tex")
for k, v in new.items(): print(f"  {k} = {v}")
