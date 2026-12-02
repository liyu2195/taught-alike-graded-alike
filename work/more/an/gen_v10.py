"""(2026-11-24) Version 10 of the paper: macros for the numbers that are new in the main text (nums_v10.tex) and the two halves of the main-text
table of headline numbers (tab_head10_keys.tex, tab_head10_teach.tex). Reads the macros already generated (nums.tex, nums_m.tex, nums_r.tex,
nums_v6.tex, nums_v8.tex, nums_v9.tex in the paper source) and the analysis files:
  an/v10_kim_removal.json  covariance removed by correcting the experts' keys, by group; same wrong answer when two models both miss, by key
  an/v10_rb_loop.json      RewardBench 2: runs trained on GPT-4o-judged preferences against runs trained on Skywork's, by subset
  mark2/kin2.json          the correction of a judge-graded leaderboard by d(2q-1), with q predicted from the tie of teacher and judge
usage: python3 -I gen_v10.py [paper source folder]"""
import os as _os
_R = _os.path.dirname(_os.path.abspath(__file__))
while not _os.path.exists(_os.path.join(_R, ".repo_root")) and _os.path.dirname(_R) != _R: _R = _os.path.dirname(_R)
import sys, json, re
SRC = sys.argv[1] if len(sys.argv) > 1 else (_R + "/paper"); A = (_R + "/work/more/an")
mac = {}
for fn in ("nums", "nums_m", "nums_r", "nums_v6", "nums_v8", "nums_v9"):
    for name, val in re.findall(r"\\newcommand\{\\([A-Za-z]+)\}\{(.*)\}\s*$", open(f"{SRC}/{fn}.tex").read(), re.M): mac[name] = val
def f1(x): return f"{x:.1f}"
def f0(x): return f"{x:.0f}"
def neg(s): return "$-$" + s[1:] if s.startswith("-") else s
def ci(c, f): return "[" + ", ".join(neg(f(v)) for v in c) + "]"
def sg(x, f): return f"$+{f(x)}$" if x >= 0 else f"$-{f(-x)}$"
WORD = {0: "none", 1: "one", 2: "two", 3: "three", 4: "four", 5: "five", 6: "six", 7: "seven", 8: "eight", 9: "nine", 10: "ten", 11: "eleven", 12: "twelve"}
new = {}
# ---- covariance removed by correcting the experts' 85 keys (models and questions resampled) and Kim et al.'s measure
K = json.load(open(f"{A}/v10_kim_removal.json")); ke, kc = K["est"], K["ci"]; assert K["NB"] == 1000
for g, nm in (("helm70", "HelmLow"), ("helm7080", "HelmMid"), ("helm80", "HelmTop"), ("frontier", "Front")):
    new[f"Vrem{nm}"] = f0(100 * ke[f"removed|{g}"]); new[f"Vrem{nm}Ci"] = ci([100 * v for v in kc[f"removed|{g}"]], f0)
    new[f"Vrem{nm}D"] = f1(100 * ke[f"removed|{g}"]); new[f"Vrem{nm}DCi"] = ci([100 * v for v in kc[f"removed|{g}"]], f1)
    for kn, kl in (("orig", "Orig"), ("full", "Full")):
        new[f"Vsame{kl}{nm}"] = f0(100 * ke[f"same|{kn}|{g}"]); new[f"Vsame{kl}{nm}Ci"] = ci([100 * v for v in kc[f"same|{kn}|{g}"]], f0)
assert new["VremFront"] == mac["VcovRedux"]   # the same quantity as before, now with models resampled too
new["Vremd"] = sg(100 * ke["removed|F-H80"], f0); new["VremdCi"] = ci([100 * v for v in kc["removed|F-H80"]], f0)
new["VremdD"] = sg(100 * ke["removed|F-H80"], f1); new["VremdDCi"] = ci([100 * v for v in kc["removed|F-H80"]], f1)
new["VsameDrop"] = f1(100 * ke["same|drop|frontier"]); new["VsameDropCi"] = ci([100 * v for v in kc["same|drop|frontier"]], f1)
for g, nm in (("helm70", "HelmLow"), ("frontier", "Front")):   # Kim et al.'s measure by the experts' key alone
    new[f"VsameRedux{nm}"] = f0(100 * ke[f"same|redux|{g}"]); new[f"VsameRedux{nm}Ci"] = ci([100 * v for v in kc[f"same|redux|{g}"]], f0)
# ---- the teacher's credit for the six judges with students on Llama-3.1-8B, at 1.7B and at 8B (v7_trend.py; test pairs resampled)
TR = json.load(open(f"{A}/v7_trend.json")); te, tc = TR["est"], TR["ci"]
new["VgainSixT"] = f1(te["gain|T|six"]); new["VgainSixL"] = f1(te["gain|L8|six"]); assert new["VgainSixL"] == mac["VgainLPlain"]
new["VdGainSix"] = sg(te["d_gain|T>L8"], f1); new["VdGainSixCi"] = ci(tc["d_gain|T>L8"], f1)
# ---- RewardBench 2: GPT-4o-judged training preferences against Skywork's, by subset
RB = json.load(open(f"{A}/v10_rb_loop.json")); re_, rc = RB["est"], RB["ci"]; assert len(RB["bases"]) == 4
for s_, nm in (("Factuality", "Fact"), ("Math", "Math"), ("Precise IF", "Pif"), ("Focus", "Focus"), ("Safety", "Safety")):
    new[f"Vrb{nm}Gap"] = sg(re_[f"gap|mean|{s_}"], f1); new[f"Vrb{nm}GapCi"] = ci(rc[f"gap|mean|{s_}"], f1)
new["VrbDid"] = sg(re_["did|mean"], f1); new["VrbDidCi"] = ci(rc["did|mean"], f1)
dids = [re_[f"did|{b}"] for b in RB["bases"]]; new["VrbDidLo"] = f1(min(dids)); new["VrbDidHi"] = f1(max(dids))
assert all(rc[f"did|{b}"][0] > 0 for b in RB["bases"])
new["VrbRuns"] = str(sum(RB["runs"].values())); new["VrbBases"] = WORD[len(RB["bases"])]
new["VrbFactGapRound"] = f0(re_["gap|mean|Factuality"]); new["VrbPrompts"] = f"{sum(RB['prompts'][s_] for s_ in ('Factuality', 'Math', 'Precise IF')):,}".replace(",", "{,}")
# ---- the correction of a judge-graded leaderboard (seeds 1 and 2 on SmolLM2-1.7B; kin2.py)
KN = json.load(open((_R + "/work/mark2/kin2.json")))["stats"]
new["VcorrOwnRaw"] = f1(100 * KN["bias|raw|own"][0]); new["VcorrOwnRawCi"] = ci([100 * v for v in KN["bias|raw|own"][1:]], f1)
new["VcorrOwnKin"] = f1(100 * KN["bias|kinship|own"][0]); new["VcorrOwnKinCi"] = ci([100 * v for v in KN["bias|kinship|own"][1:]], f1)
new["VcorrHRankRaw"] = f1(KN["H rank|raw"][0]); new["VcorrHRankKin"] = f1(KN["H rank|kinship"][0]); new["VcorrHRankKinCi"] = ci(KN["H rank|kinship"][1:], f1)
new["VcorrHTopKin"] = WORD[int(KN["H top|kinship"][0])]; assert KN["H top|raw"][0] == 0
new["VcorrMaeRaw"] = f1(100 * KN["mae|raw"][0]); new["VcorrMaeKin"] = f1(100 * KN["mae|kinship"][0]); new["VcorrNBetter"] = WORD[int(KN["n better mae"][0])]
for k in new: assert k not in mac, ("macro exists", k)
for k in new: assert re.fullmatch(r"[A-Za-z]+", k), ("macro name must be letters only", k)
open(f"{SRC}/nums_v10.tex", "w").write("% generated by gen_v10.py from the stored analysis files\n" + "".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in new.items()))
m = {**mac, **new}
# ---- the main-text table of headline numbers
L = ["\\begin{tabular}{@{}l@{\\hskip 4pt}c@{\\hskip 5pt}c@{}}", "\\toprule", " & Estimate & 95\\% interval \\\\", "\\midrule",
     "\\multicolumn{3}{@{}l}{\\emph{All twelve frontier models give one answer against the key}}\\\\",
     f"Questions: corrected by experts; wrong by a source & {m['VunanAll']}: {m['VunanRedux']}; {m['VsrcWrong']} & \\\\",
     f"\\quad open; key upheld & {m['VsrcOpenN']}; {m['VsrcUpheldN']} & \\\\",
     f"\\quad share of the error covariance on them (\\%) & {m['VcovUnan']} & {m['VcovUnanCi']} \\\\",
     f"Experts corrected the key when $\\ge$2 / $\\ge$8 / 12 agree (\\%) & \\multicolumn{{2}}{{c}}{{{m['VunanRTwo']} / {m['VunanREight']} / {m['VunanRTwelve']}}} \\\\",
     "\\addlinespace[2pt]", "\\multicolumn{3}{@{}l}{\\emph{Error covariance removed by correcting the experts' keys (\\%)}}\\\\",
     f"Earlier models below 70\\% & {m['VremHelmLowD']} & {m['VremHelmLowDCi']}$^{{\\ast}}$ \\\\",
     f"\\quad 70--80\\%; 80\\% or more & {m['VremHelmMidD']}; {m['VremHelmTopD']} & \\\\",
     f"\\quad frontier models & {m['VremFrontD']} & {m['VremFrontDCi']}$^{{\\ast}}$ \\\\",
     f"\\quad frontier minus earlier models, 80\\% or more & {m['VremdD']} & {m['VremdDCi']}$^{{\\ast}}$ \\\\",
     f"Frontier, all {m['VnWrongAll']} known wrong keys & {m['VcovSrc']} & {m['VcovSrcCi']} \\\\",
     "\\addlinespace[2pt]", "\\multicolumn{3}{@{}l}{\\emph{Questions two models both miss, per pair}}\\\\",
     f"Key corrected by experts: below 70\\%; frontier & {m['VcntRHelmLow']}; {m['VcntRFront']} & \\\\",
     f"Other questions: below 70\\%; frontier & {m['VcntOHelmLow']}; {m['VcntOFront']} & \\\\",
     f"Same wrong answer (\\%), experts' key: frontier & {m['VsameReduxFront']} & {m['VsameReduxFrontCi']}$^{{\\ast}}$ \\\\",
     f"\\quad earlier models below 70\\% & {m['VsameReduxHelmLow']} & {m['VsameReduxHelmLowCi']}$^{{\\ast}}$ \\\\",
     f"\\quad frontier, all known wrong keys corrected & {m['VsameFullFront']} & {m['VsameFullFrontCi']}$^{{\\ast}}$ \\\\",
     "\\addlinespace[2pt]", "\\multicolumn{3}{@{}l}{\\emph{Error correlation of two frontier models}}\\\\",
     f"Original key; experts' key; all known wrong keys corrected & \\multicolumn{{2}}{{c}}{{{m['VphiOFront']}; {m['VphiRFront']}; {m['VphiSrc']}}} \\\\",
     f"Forced by the experts' corrected keys alone (\\cref{{prop:monotone}}) & {m['VforcRFront']} & {m['VforcRFrontCi']} \\\\",
     "\\bottomrule", "\\end{tabular}"]
R = ["\\begin{tabular}{@{}l@{\\hskip 4pt}c@{\\hskip 5pt}c@{}}", "\\toprule", " & Estimate & 95\\% interval \\\\", "\\midrule",
     "\\multicolumn{3}{@{}l}{\\emph{A student's error correlation with a judge (SmolLM2-1.7B)}}\\\\",
     f"Its teacher; the teacher's series partner & {m['VownT']}; {m['VkinPartT']} & \\\\",
     f"\\quad another judge of its group; of the other group & {m['VkinKindT']}; {m['VkinOtherT']} & \\\\",
     f"The placebo's student with the teacher & {m['VplacT']} & {m['VplacTCi']} \\\\",
     f"Teacher minus placebo: SmolLM2-1.7B & {m['VgapT']} & {m['VgapTJ']}$^{{\\ddagger}}$ \\\\",
     f"\\quad OLMo-2-1B; Llama-3.1-8B (six judges) & {m['VgapO']}; {m['VgapL']} & \\\\",
     f"Teacher minus series partner: 1.7B; 8B & {m['VdOwnPartT']}; {m['VdOwnPartL']} & \\\\",
     f"Agreement with the teacher, own / placebo's student (\\%) & \\multicolumn{{2}}{{c}}{{{m['VagOwnTD']} / {m['VagPlacTD']}}} \\\\",
     f"Own minus human-vote student, $\\phi/\\phi_{{\\max}}$: 1.7B; 1B; 8B & \\multicolumn{{2}}{{c}}{{{m['VmhNT']}; {m['VmhNO']}; {m['VmhNL']}}} \\\\",
     "\\addlinespace[2pt]", "\\multicolumn{3}{@{}l}{\\emph{The teacher as grader (thirteen groups of students)}}\\\\",
     f"Judges ranking their own students first & {m['VfirstT']} of 12 & [{m['VfirstTLo']}, {m['VfirstTHi']}] \\\\",
     f"Teacher's grade minus the human vote's (points) & {m['VgainT']} & {m['VgainTJ']}$^{{\\ddagger}}$ \\\\",
     f"\\quad API judges; open-weight judges & $+${m['VgainApiT']}; $+${m['VgainOpenT']} & \\\\",
     f"After the correction $d(2\\hat q-1)$: own students' credit$^{{\\S}}$ & $+${m['VcorrOwnKin']} & {m['VcorrOwnKinCi']} \\\\",
     f"\\quad human-vote students' rank, before / after$^{{\\S}}$ & \\multicolumn{{2}}{{c}}{{{m['VcorrHRankRaw']} / {m['VcorrHRankKin']}}} \\\\",
     "\\addlinespace[2pt]", "\\multicolumn{3}{@{}l}{\\emph{RewardBench 2: trained on GPT-4o's judgments minus Skywork's}}\\\\",
     f"Factuality (references made with GPT-4o), points & {m['VrbFactGap']} & {m['VrbFactGapCi']} \\\\",
     f"\\quad Math; Precise IF (checkable answers) & {m['VrbMathGap']}; {m['VrbPifGap']} & \\\\",
     f"\\quad Factuality minus the two checkable subsets & {m['VrbDid']} & {m['VrbDidCi']} \\\\",
     "\\bottomrule", "\\end{tabular}"]
open(f"{SRC}/tab_head10_keys.tex", "w").write("\n".join(L) + "\n"); open(f"{SRC}/tab_head10_teach.tex", "w").write("\n".join(R) + "\n")
print(len(new), "macros; wrote nums_v10.tex, tab_head10_keys.tex, tab_head10_teach.tex")
for k, v in new.items(): print(f"  {k} = {v}")
