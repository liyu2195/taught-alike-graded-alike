"""(2026-11-24) Version 9 of the paper: macros for the numbers that are new in the main text (nums_v9.tex) and the two halves of the main-text
table of headline numbers (tab_head9_keys.tex, tab_head9_teach.tex). Reads the macros already generated (nums.tex, nums_m.tex, nums_r.tex,
nums_v6.tex, nums_v8.tex in the paper source) and the analysis files:
  an/v9_unan_cov.json     questions on which at least k frontier models agree against the key: counts, covariance carried, experts' corrections
  an/v9_nag_bins.json     covariance by the number of frontier models that agree against the key, by what is known of the key (Figure 1a)
  an/v9_carry_tiers.json  covariance carried by the experts' 85 corrected keys, by group of models (models and questions resampled)
  an/v9_kin.json          a student's error correlation with each judge, by the tie of its teacher to that judge
  an/v8_modelboot.json    per-pair counts and shares with models and questions resampled
  an/v6_swap.json, an/v61_l8.json, an/w3_an.json   agreement and effective numbers
usage: python3 -I gen_v9.py [paper source folder]"""
import os as _os
_R = _os.path.dirname(_os.path.abspath(__file__))
while not _os.path.exists(_os.path.join(_R, ".repo_root")) and _os.path.dirname(_R) != _R: _R = _os.path.dirname(_R)
import sys, json, re
SRC = sys.argv[1] if len(sys.argv) > 1 else (_R + "/paper"); A = (_R + "/work/more/an")
mac = {}
for fn in ("nums", "nums_m", "nums_r", "nums_v6", "nums_v8"):
    for name, val in re.findall(r"\\newcommand\{\\([A-Za-z]+)\}\{(.*)\}\s*$", open(f"{SRC}/{fn}.tex").read(), re.M): mac[name] = val
def f2(x): return f"{x:.2f}"
def f1(x): return f"{x:.1f}"
def f0(x): return f"{x:.0f}"
def ci(c, f): return "[" + ", ".join(f(v) if f(v)[0] != "-" else "$-$" + f(v)[1:] for v in c) + "]"   # a negative bound takes a minus sign, not a hyphen
def sg(x, f): return f"$+{f(x)}$" if x >= 0 else f"$-{f(-x)}$"
def ci_s(c, f): return "[" + ", ".join(f"{f(v)}" if v >= 0 else f"$-${f(-v)}" for v in c) + "]"
WORD = {0: "none", 1: "one", 2: "two", 3: "three", 4: "four", 5: "five", 6: "six", 7: "seven", 8: "eight", 9: "nine", 10: "ten", 11: "eleven", 12: "twelve"}
new = {}
# ---- where the frontier models' shared error lies (MMLU, original key)
U = json.load(open(f"{A}/v9_unan_cov.json")); ue, uc = U["est"], U["ci"]; NQ = U["N"]; assert NQ == 5406 and U["n_u12"] == 69 and U["n_u12_wrong"] == 63 and U["n_wrong"] == 114 and U["n_redux"] == 85
new["VcovUnan"] = f0(100 * ue["cov_u12"]); new["VcovUnanCi"] = ci([100 * v for v in uc["cov_u12"]], f0)
new["VcovUnanWrong"] = f0(100 * ue["cov_u12_wrong"]); new["VcovUnanWrongCi"] = ci([100 * v for v in uc["cov_u12_wrong"]], f0)
new["VcovWrongAll"] = f0(100 * ue["cov_wrong_all"]); new["VcovWrongAllCi"] = ci([100 * v for v in uc["cov_wrong_all"]], f0)
new["VnWrongAll"] = str(U["n_wrong"]); new["VpctWrongAll"] = f1(100 * U["n_wrong"] / NQ); new["VpctUnan"] = f1(100 * 69 / NQ)
for k, nm in ((2, "Two"), (8, "Eight")):
    new[f"VnAg{nm}"] = f0(ue[f"n{k}"]); new[f"VcovAg{nm}"] = f0(100 * ue[f"cov{k}"]); new[f"VcovAg{nm}Ci"] = ci([100 * v for v in uc[f"cov{k}"]], f0)
    new[f"VredAg{nm}N"] = f0(ue[f"nredux{k}"]); new[f"VpctAg{nm}"] = f0(100 * ue[f"n{k}"] / NQ)
assert f0(ue["n12"]) == "69" and f0(ue["nredux12"]) == mac["VunanRedux"]
# ---- the experts' 85 corrected keys: covariance carried, by group of models (models and questions resampled)
CT = json.load(open(f"{A}/v9_carry_tiers.json")); ce, cc = CT["est"], CT["ci"]
for g, nm in (("helm70", "HelmLow"), ("helm7080", "HelmMid"), ("helm80", "HelmTop"), ("frontier", "Front")):
    new[f"Vcarry{nm}"] = f0(100 * ce[f"carryR|{g}"]); new[f"Vcarry{nm}Ci"] = ci([100 * v for v in cc[f"carryR|{g}"]], f0)
    new[f"Vcarry{nm}D"] = f1(100 * ce[f"carryR|{g}"]); new[f"Vcarry{nm}DCi"] = ci([100 * v for v in cc[f"carryR|{g}"]], f1)
new["Vcarryd"] = sg(100 * ce["carryR|F-H80"], f0); new["VcarrydCi"] = ci([100 * v for v in cc["carryR|F-H80"]], f0)
# ---- a student's error correlation with each judge, by the tie of its teacher to that judge
K = json.load(open(f"{A}/v9_kin.json")); ke, kc = K["est"], K["ci"]
for b, bl in (("T", "T"), ("O", "O"), ("L8", "L")):
    for c, cn in (("own", "Own"), ("partner", "Part"), ("kind", "Kind"), ("otherkind", "Other")):
        new[f"Vkin{cn}{bl}"] = f2(ke[f"{b}|judge|{c}"]); new[f"VkinZ{cn}{bl}"] = f2(ke[f"{b}|placebo|{c}"])
    new[f"VdOwnPart{bl}"] = sg(ke[f"{b}|d|own-partner"], f2); new[f"VdOwnPart{bl}Ci"] = ci(kc[f"{b}|d|own-partner"], f2)
    new[f"VnOwnPart{bl}"] = WORD[ke[f"{b}|d|own-partner|npos"]]
assert new["VkinOwnT"] == mac["VownT"] and new["VkinZOwnT"] == mac["VplacT"] and ke["T|d|own-partner|n"] == 12 and ke["L8|d|own-partner|n"] == 6
# ---- agreement with one decimal, effective numbers
SE = json.load(open(f"{A}/v6_swap.json"))["est"]; LE = json.load(open(f"{A}/v61_l8.json"))["est"]
new["VagOwnLD"] = f1(LE["agree_own"]); new["VagPlacLD"] = f1(LE["agree_placebo"]); assert mac["VagOwnOD"] == f1(SE["O|agree_own"]) and mac["VagPlacOD"] == f1(SE["O|agree_placebo"])
assert f1(SE["T|agree_own"]) == mac["VagOwnTD"] and f1(SE["T|agree_placebo"]) == mac["VagPlacTD"]
assert mac["VneffSO"] == f1(SE["O|neff_students"])
NO_ = json.load(open(f"{A}/v8_norm.json"))["est"]
for b, bl in (("T", "T"), ("O", "O"), ("L8", "L")): new[f"VmzN{bl}"] = f2(NO_[f"mz_n|{b}|six"])   # own minus placebo's student, normalized, six judges
new["VgainTRound"] = f0(float(mac["VgainTPlain"]))   # the abstract rounds the teacher's credit to whole points
for k in new: assert k not in mac, ("macro exists", k)
for k in new: assert re.fullmatch(r"[A-Za-z]+", k), ("macro name must be letters only", k)
open(f"{SRC}/nums_v9.tex", "w").write("% generated by gen_v9.py from the stored analysis files\n" + "".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in new.items()))
m = {**mac, **new}
# ---- the main-text table of headline numbers
L = ["\\begin{tabular}{@{}l@{\\hskip 4pt}c@{\\hskip 5pt}c@{}}", "\\toprule", " & Estimate & 95\\% interval \\\\", "\\midrule",
     "\\multicolumn{3}{@{}l}{\\emph{All twelve frontier models give one answer against the key}}\\\\",
     f"Questions & {m['VunanAll']} & \\\\",
     f"\\quad key corrected by MMLU-Redux's experts & {m['VunanRedux']} & \\\\",
     f"\\quad key wrong by a published source & {m['VsrcWrong']} & \\\\",
     f"\\quad open; key upheld & {m['VsrcOpenN']}; {m['VsrcUpheldN']} & \\\\",
     f"\\quad their share of the error covariance (\\%) & {m['VcovUnan']} & {m['VcovUnanCi']} \\\\",
     f"Blind crowd check of the other {m['VunanLeft']} keys & \\multicolumn{{2}}{{c}}{{{m['VcrowdOv']} overturned, {m['VcrowdUpN']} upheld}} \\\\",
     "\\addlinespace[2pt]", "\\multicolumn{3}{@{}l}{\\emph{At least $k$ of the twelve agree on one answer against the key}}\\\\",
     f"$k\\ge2$: questions; experts corrected the key (\\%) & {m['VnAgTwo']}; {m['VunanRTwo']} & {m['VunanRTwoCi']} \\\\",
     f"$k\\ge8$ & {m['VnAgEight']}; {m['VunanREight']} & {m['VunanREightCi']} \\\\",
     f"$k=12$ & {m['VunanAll']}; {m['VunanRTwelve']} & {m['VunanRTwelveCi']} \\\\",
     "\\addlinespace[2pt]", "\\multicolumn{3}{@{}l}{\\emph{Share of the error covariance on questions with a wrong key (\\%)}}\\\\",
     f"Frontier, all {m['VnWrongAll']} known wrong keys & {m['VcovWrongAll']} & {m['VcovWrongAllCi']} \\\\",
     f"Experts' {m['mWrongN']} corrections: HELM below 70\\% & {m['VcarryHelmLowD']} & {m['VcarryHelmLowDCi']}$^{{\\ast}}$ \\\\",
     f"\\quad HELM above 80\\% & {m['VcarryHelmTopD']} & {m['VcarryHelmTopDCi']}$^{{\\ast}}$ \\\\",
     f"\\quad frontier & {m['VcarryFrontD']} & {m['VcarryFrontDCi']}$^{{\\ast}}$ \\\\",
     "\\addlinespace[2pt]", "\\multicolumn{3}{@{}l}{\\emph{Questions two models both miss, per pair}}\\\\",
     f"Key corrected by experts: HELM below 70\\% & {m['VcntRHelmLow']} & {m['VcntRHelmLowCi']}$^{{\\ast}}$ \\\\",
     f"\\quad frontier & {m['VcntRFront']} & {m['VcntRFrontCi']}$^{{\\ast}}$ \\\\",
     f"Other questions: HELM below 70\\%; frontier & {m['VcntOHelmLow']}; {m['VcntOFront']} & \\\\",
     f"Share with a corrected key (\\%): HELM below 70\\% & {m['VkeyRHelmLow']} & {m['VkeyRmHelmLowCi']}$^{{\\ast}}$ \\\\",
     f"\\quad frontier & {m['VkeyRFront']} & {m['VkeyRmFrontCi']}$^{{\\ast}}$ \\\\",
     f"\\quad eleven frontier models: lowest setting / reasoning on & \\multicolumn{{2}}{{c}}{{{m['VrReduxLo']} / {m['VrReduxHi']}}} \\\\",
     "\\addlinespace[2pt]", "\\multicolumn{3}{@{}l}{\\emph{Error correlation of two frontier models}}\\\\",
     f"Original key; experts' key & {m['VphiOFront']}; {m['VphiRFront']} & \\\\",
     f"Forced by the corrected keys alone (\\cref{{prop:monotone}}) & {m['VforcRFront']} & {m['VforcRFrontCi']} \\\\",
     "\\bottomrule", "\\end{tabular}"]
R = ["\\begin{tabular}{@{}l@{\\hskip 4pt}c@{\\hskip 5pt}c@{}}", "\\toprule", " & Estimate & 95\\% interval \\\\", "\\midrule",
     "\\multicolumn{3}{@{}l}{\\emph{Error correlation of a student with a judge (SmolLM2-1.7B)}}\\\\",
     f"The student's teacher & {m['VownT']} & {m['VownTCi']} \\\\",
     f"\\quad the teacher's series partner & {m['VkinPartT']} & \\\\",
     f"\\quad another judge of the teacher's group & {m['VkinKindT']} & \\\\",
     f"\\quad a judge of the other group & {m['VkinOtherT']} & \\\\",
     f"The placebo's student with the teacher & {m['VplacT']} & {m['VplacTCi']} \\\\",
     f"Teacher minus placebo: SmolLM2-1.7B & {m['VgapT']} & {m['VgapTJ']}$^{{\\ddagger}}$ \\\\",
     f"\\quad OLMo-2-1B & {m['VgapO']} & {m['VgapOJ']}$^{{\\ddagger}}$ \\\\",
     f"\\quad Llama-3.1-8B (six judges) & {m['VgapL']} & {m['VgapLJ']}$^{{\\ddagger}}$ \\\\",
     f"Teacher minus series partner: SmolLM2-1.7B & {m['VdOwnPartT']} & {m['VdOwnPartTCi']}$^{{\\ddagger}}$ \\\\",
     f"\\quad Llama-3.1-8B (six judges) & {m['VdOwnPartL']} & {m['VdOwnPartLCi']}$^{{\\ddagger}}$ \\\\",
     f"Agreement with the teacher (\\%): own / placebo's student & \\multicolumn{{2}}{{c}}{{{m['VagOwnTD']} / {m['VagPlacTD']}}} \\\\",
     f"\\quad Llama-3.1-8B (six judges) & \\multicolumn{{2}}{{c}}{{{m['VagOwnLD']} / {m['VagPlacLD']}}} \\\\",
     "\\addlinespace[2pt]", "\\multicolumn{3}{@{}l}{\\emph{Six judges, three bases: own minus human-vote student, $\\phi/\\phi_{\\max}$}}\\\\",
     f"SmolLM2-1.7B & {m['VmhNT']} & {m['VmhNTCi']} \\\\",
     f"\\quad OLMo-2-1B & {m['VmhNO']} & {m['VmhNOCi']} \\\\",
     f"\\quad Llama-3.1-8B & {m['VmhNL']} & {m['VmhNLCi']} \\\\",
     f"\\quad 8B minus 1.7B & {m['VdmhN']} & {m['VdmhNCi']} \\\\",
     "\\addlinespace[2pt]", "\\multicolumn{3}{@{}l}{\\emph{Two teachers: error correlation of two students}}\\\\",
     f"Sharing nothing; the base; the labels; both & \\multicolumn{{2}}{{c}}{{{m['VttNoneTO']}; {m['VttBaseT']}; {m['VttLabTO']}; {m['VttBoth']}}} \\\\",
     f"Effective number: twelve judges; their students & \\multicolumn{{2}}{{c}}{{{m['VneffJ']}; {m['VneffST']}}} \\\\",
     "\\addlinespace[2pt]", "\\multicolumn{3}{@{}l}{\\emph{The teacher as grader (thirteen groups of students)}}\\\\",
     f"Judges ranking their own students first: 1.7B & {m['VfirstT']} of 12 & [{m['VfirstTLo']}, {m['VfirstTHi']}] \\\\",
     f"\\quad OLMo-2-1B; Llama-3.1-8B (of seven) & {m['VfirstO']} of 12; {m['VfirstL']} of 6 & \\\\",
     f"Human-vote students' rank by a judge, 1.7B & {m['VrankHT']} & {m['VrankHminT']}--{m['VrankHmaxT']}$^{{\\S}}$ \\\\",
     f"Teacher's grade minus the human vote's (points) & {m['VgainT']} & {m['VgainTCi']} \\\\",
     f"\\quad Llama-3.1-8B (six judges) & {m['VgainL']} & {m['VgainLCi']} \\\\",
     f"\\quad students of partner / group / other group & \\multicolumn{{2}}{{c}}{{$+${m['VgainPartT']} / $+${m['VgainKindT']} / $-${m['VgainOtherKindT']}}} \\\\",
     "\\bottomrule", "\\end{tabular}"]
# ---- normalized error correlations by base (six judges with students on all three LoRA bases), appendix table
NO = json.load(open(f"{A}/v8_norm.json")); ne, nc = NO["est"], NO["ci"]; B3 = (("T", "SmolLM2-1.7B"), ("O", "OLMo-2-1B"), ("L8", "Llama-3.1-8B"))
def cell(k): return f"{f2(ne[k])} {ci(nc[k], f2)}"
T = ["\\begin{tabular}{@{}lccc@{}}", "\\toprule", " & " + " & ".join(n for _, n in B3) + " \\\\", "\\midrule",
     "$\\phi/\\phi_{\\max}$ with the judge: the judge's own student & " + " & ".join(cell(f"own_n|{b}|six") for b, _ in B3) + " \\\\",
     "\\quad a student trained on human votes & " + " & ".join(cell(f"hum_n|{b}|six") for b, _ in B3) + " \\\\",
     "\\quad the placebo's student & " + " & ".join(cell(f"plac_n|{b}|six") for b, _ in B3) + " \\\\",
     "Own minus human-vote student & " + " & ".join(cell(f"mh_n|{b}|six") for b, _ in B3) + " \\\\",
     "Own minus placebo's student & " + " & ".join(cell(f"mz_n|{b}|six") for b, _ in B3) + " \\\\", "\\midrule"]
for k, nm in (("own_n", "the judge's own student"), ("hum_n", "a student trained on human votes"), ("plac_n", "the placebo's student"), ("mh_n", "own minus human-vote student"), ("mz_n", "own minus placebo's student")):
    T.append(f"Llama-3.1-8B minus SmolLM2-1.7B: {nm} & \\multicolumn{{3}}{{c}}{{{sg(ne[f'd_{k}|T>L8'], f2)} {ci(nc[f'd_{k}|T>L8'], f2)}, larger for {int(ne[f'n_{k}|T>L8'])} of 6 judges}} \\\\")
T += ["\\bottomrule", "\\end{tabular}"]
open(f"{SRC}/tab_norm9.tex", "w").write("\n".join(T) + "\n")
open(f"{SRC}/tab_head9_keys.tex", "w").write("\n".join(L) + "\n"); open(f"{SRC}/tab_head9_teach.tex", "w").write("\n".join(R) + "\n")
print(len(new), "macros; wrote nums_v9.tex, tab_head9_keys.tex, tab_head9_teach.tex")
for k, v in new.items(): print(f"  {k} = {v}")
