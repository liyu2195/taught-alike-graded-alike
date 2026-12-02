"""(2026-11-24) Version 8 of the paper: macros for the numbers that are new in the main text (nums_v8.tex) and the main-text Table 1 (tab_head8.tex).
Reads the macros already generated (nums.tex, nums_m.tex, nums_r.tex, nums_v6.tex in the paper source) and the analysis files:
  an/v6_mmlu.json  MMLU tiers by MMLU-Redux's key (keywrong_redux, phi_redux, forced_redux) and with the source-settled keys
  an/v7_trend.json error correlation of a student with its judge, of the human-trained student and of the placebo's student, by base (six judges)
  an/v8_extra.json agreement of a student with its judge (no reference), and the same for the human-trained and the placebo's students, by base
usage: python3 -I gen_v8.py [paper source folder]"""
import os as _os
_R = _os.path.dirname(_os.path.abspath(__file__))
while not _os.path.exists(_os.path.join(_R, ".repo_root")) and _os.path.dirname(_R) != _R: _R = _os.path.dirname(_R)
import sys, json, re
SRC = sys.argv[1] if len(sys.argv) > 1 else (_R + "/paper"); A = (_R + "/work/more/an")
mac = {}
for fn in ("nums", "nums_m", "nums_r", "nums_v6"):
    for name, val in re.findall(r"\\newcommand\{\\([A-Za-z]+)\}\{(.*)\}\s*$", open(f"{SRC}/{fn}.tex").read(), re.M): mac[name] = val
MM = json.load(open(f"{A}/v6_mmlu.json")); me, mc = MM["est"], MM["ci"]
TR = json.load(open(f"{A}/v7_trend.json")); te, tc = TR["est"], TR["ci"]
XE = json.load(open(f"{A}/v8_extra.json")); xe, xc = XE["est"], XE["ci"]
J = ["C", "CS", "MF", "ML", "OM", "ON", "Q7", "Q3", "P5", "P3", "G8", "G2"]
NUM = {"none": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10, "eleven": 11, "twelve": 12}
WORD = {0: "none", 1: "one", 2: "two", 3: "three", 4: "four", 5: "five", 6: "six", 7: "seven", 8: "eight", 9: "nine", 10: "ten", 11: "eleven", 12: "twelve"}
def f2(x): return f"{x:.2f}"
def f1(x): return f"{x:.1f}"
def f0(x): return f"{x:.0f}"
def ci(c, f): return "[" + ", ".join(f(v) if f(v)[0] != "-" else "$-$" + f(v)[1:] for v in c) + "]"   # a negative bound takes a minus sign, not a hyphen
def sg(x, f): return f"$+{f(x)}$" if x >= 0 else f"$-{f(-x)}$"
new = {}
# ---- MMLU by MMLU-Redux's key (the same audit for every group of models)
for g, nm in (("helm70", "HelmLow"), ("helm7080", "HelmMid"), ("helm80", "HelmTop"), ("frontier", "Front")):
    new[f"VkeyR{nm}"] = f1(100 * me[f"keywrong_redux|{g}"]); new[f"VkeyR{nm}Ci"] = ci([100 * v for v in mc[f"keywrong_redux|{g}"]], f1)
    new[f"VkeyR{nm}Pct"] = f0(100 * me[f"keywrong_redux|{g}"])
    new[f"VphiO{nm}"] = f2(me[f"phi_orig|{g}"]); new[f"VphiO{nm}Ci"] = ci(mc[f"phi_orig|{g}"], f2)
    new[f"VphiR{nm}"] = f2(me[f"phi_redux|{g}"]); new[f"VphiR{nm}Ci"] = ci(mc[f"phi_redux|{g}"], f2)
    new[f"VforcR{nm}"] = f2(me[f"forced_redux|{g}"]); new[f"VforcR{nm}Ci"] = ci(mc[f"forced_redux|{g}"], f2)
assert new["VkeyRFrontPct"] == mac["VkeyFrontRedux"] and new["VkeyRHelmLowPct"] == mac["VkeyHelmLowRedux"]
new["VkeySFront"] = f1(100 * me["keywrong_sources|frontier"]); new["VkeySFrontCi"] = ci([100 * v for v in mc["keywrong_sources|frontier"]], f1)
new["VkeySFrontPct"] = f0(100 * me["keywrong_sources|frontier"])
# ---- the teacher's mark by base (six judges with students on all four bases)
for b in ("S", "T", "O", "L8"):
    bl = b.replace("8", "")  # LaTeX macro names take letters only
    new[f"Vown{bl}Six"] = f2(te[f"own|{b}|six"]); new[f"Vown{bl}SixCi"] = ci(tc[f"own|{b}|six"], f2)
    new[f"Vacc{bl}Six"] = f0(te[f"acc|{b}|six"])
    if f"hown|{b}|six" in te:
        new[f"Vhown{bl}Six"] = f2(te[f"hown|{b}|six"]); new[f"Vplac{bl}Six"] = f2(te[f"plac|{b}|six"]); new[f"Vch{bl}Six"] = f2(te[f"ch|{b}|six"])
        new[f"Vag{bl}Six"] = f0(xe[f"agree|{b}|six"]); new[f"VagHum{bl}Six"] = f0(xe[f"hagree|{b}|six"]); new[f"VagPlac{bl}Six"] = f0(xe[f"zagree|{b}|six"])
        new[f"VmhAg{bl}"] = f1(xe[f"mh_ag|{b}|six"]); new[f"VmzAg{bl}"] = f1(xe[f"mz_ag|{b}|six"])
new["VdOwn"] = sg(te["d_own|T>L8"], f2); new["VdOwnCi"] = ci(tc["d_own|T>L8"], f2); assert te["n_own|T>L8"] == 6 and te["n_ch|T>L8"] == xe["n_mh_ag|T>L8"] and te["n_own|O>L8"] == 6
new["VnOwnST"] = WORD[sum(te[f"own|T|{x}"] > te[f"own|S|{x}"] for x in J)]; assert new["VnOwnST"] == "twelve"
new["VdCh"] = sg(te["d_ch|T>L8"], f2); new["VdChCi"] = ci(tc["d_ch|T>L8"], f2); new["VnCh"] = WORD[int(te["n_ch|T>L8"])]
new["VdAg"] = sg(xe["d_agree|T>L8"], f1); new["VdAgCi"] = ci(xc["d_agree|T>L8"], f1); assert xe["n_agree|T>L8"] == 6
new["VdHumAg"] = sg(xe["d_hagree|T>L8"], f1)
new["VdmhAg"] = sg(xe["d_mh_ag|T>L8"], f1); new["VdmhAgCi"] = ci(xc["d_mh_ag|T>L8"], f1); new["VnmhAg"] = WORD[int(xe["n_mh_ag|T>L8"])]
X12 = json.load(open((_R + "/work/more/reason/x6_an12_low.json")))["per_model_acc"]   # gains as differences of the rounded entries of the reasoning table
new["VrHaikuGainTab"] = f1(round(100 * X12["haiku"][1], 1) - round(100 * X12["haiku"][0], 1)); new["VrLunaGainTab"] = f1(round(100 * X12["o_luna"][1], 1) - round(100 * X12["o_luna"][0], 1))
new["VzMFaccL"] = f1(te["zacc|L8|MF"]); new["VzMFplacL"] = f2(te["plac|L8|MF"])   # the 8B student of Gemini 3.6 Flash's placebo
UN = json.load(open(f"{A}/v8_unan.json"))["est"]   # experts' corrections by how many frontier models agree against the key
for k, nm in ((2, "Two"), (8, "Eight"), (12, "Twelve")): new[f"VunanR{nm}"] = f0(100 * UN[f"redux{k}"])
MB = json.load(open(f"{A}/v8_modelboot.json")); be, bc = MB["est"], MB["ci"]["both"]   # models and questions resampled
for g, nm in (("helm70", "HelmLow"), ("helm7080", "HelmMid"), ("helm80", "HelmTop"), ("frontier", "Front")):
    new[f"VkeyRm{nm}Ci"] = ci([100 * v for v in bc[f"keyR|{g}"]], f1); new[f"VkeyRm{nm}CiZ"] = ci([100 * v for v in bc[f"keyR|{g}"]], f0)
    new[f"VcntR{nm}"] = f0(be[f"countR|{g}"]); new[f"VcntR{nm}Ci"] = ci(bc[f"countR|{g}"], f0)
    new[f"VcntO{nm}"] = f"{be[f'countO|{g}']:,.0f}".replace(",", "{,}")
new["VcntRd"] = sg(be["countR|F-H70"], f0); new["VcntRdCi"] = ci(bc["countR|F-H70"], f0)
new["VphiOd"] = sg(be["phiO|F-H80"], f2); new["VphiOdCi"] = ci(bc["phiO|F-H80"], f2); new["VphiRd"] = sg(be["phiR|F-H80"], f2); new["VphiRdCi"] = ci(bc["phiR|F-H80"], f2)
UC = json.load(open(f"{A}/v8_unan.json"))["ci"]
for k, nm in ((2, "Two"), (8, "Eight"), (12, "Twelve")): new[f"VunanR{nm}Ci"] = ci([100 * v for v in UC[f"redux{k}"]], f0)
NO = json.load(open(f"{A}/v8_norm.json")); ne, nc = NO["est"], NO["ci"]   # error correlations divided by their maximum given the two error rates
for b, bl in (("T", "T"), ("O", "O"), ("L8", "L")):
    new[f"VmhN{bl}"] = f2(ne[f"mh_n|{b}|six"]); new[f"VmhN{bl}Ci"] = ci(nc[f"mh_n|{b}|six"], f2)
    new[f"VownN{bl}"] = f2(ne[f"own_n|{b}|six"]); new[f"VhumN{bl}"] = f2(ne[f"hum_n|{b}|six"])
new["VdmhN"] = sg(ne["d_mh_n|T>L8"], f2); new["VdmhNCi"] = ci(nc["d_mh_n|T>L8"], f2); new["VnmhN"] = WORD[int(ne["n_mh_n|T>L8"])]
for k in new: assert k not in mac, ("macro exists", k)
for k in new: assert re.fullmatch(r"[A-Za-z]+", k), ("macro name must be letters only", k)
open(f"{SRC}/nums_v8.tex", "w").write("% generated by gen_v8.py from the stored analysis files\n" +
                                      "".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in new.items()))
m = {**mac, **new}
# ---- Table 1 of the main text
L = ["\\begin{tabular}{@{}l@{\\hskip 4pt}c@{\\hskip 5pt}c@{}}", "\\toprule", " & Estimate & 95\\% interval \\\\", "\\midrule",
     "\\multicolumn{3}{@{}l}{\\emph{All twelve frontier models against the key}}\\\\",
     f"Questions & {m['VunanAll']} & \\\\",
     f"\\quad key corrected by MMLU-Redux's experts & {m['VunanRedux']} & \\\\",
     f"\\quad key wrong by published sources & {m['VsrcWrong']} & \\\\",
     f"\\quad open; key upheld & {m['VsrcOpenN']}; {m['VsrcUpheldN']} & \\\\",
     f"Blind crowd check of the other {m['VunanLeft']} keys & \\multicolumn{{2}}{{c}}{{{m['VcrowdOv']} overturned, {m['VcrowdUpN']} upheld}} \\\\",
     f"Key corrected when $\\ge$2 / $\\ge$8 / 12 agree against it (\\%) & \\multicolumn{{2}}{{c}}{{{m['VunanRTwo']} / {m['VunanREight']} / {m['VunanRTwelve']}}} \\\\",
     "\\addlinespace[2pt]", "\\multicolumn{3}{@{}l}{\\emph{Questions two models both miss (per pair)$^{\\ast}$}}\\\\",
     f"Key corrected by experts: HELM below 70\\% & {m['VcntRHelmLow']} & {m['VcntRHelmLowCi']} \\\\",
     f"\\quad frontier & {m['VcntRFront']} & {m['VcntRFrontCi']} \\\\",
     f"Other joint misses: HELM below 70\\%; frontier & {m['VcntOHelmLow']}; {m['VcntOFront']} & \\\\",
     f"Share with a corrected key (\\%): HELM below 70\\% & {m['VkeyRHelmLow']} & {m['VkeyRmHelmLowCi']} \\\\",
     f"\\quad HELM above 80\\% & {m['VkeyRHelmTop']} & {m['VkeyRmHelmTopCi']} \\\\",
     f"\\quad frontier & {m['VkeyRFront']} & {m['VkeyRmFrontCi']} \\\\",
     f"\\quad frontier, 11 models, lowest setting / reasoning on & \\multicolumn{{2}}{{c}}{{{m['VrReduxLo']} / {m['VrReduxHi']}}} \\\\",
     f"\\quad frontier, with the source-settled keys & {m['VkeySFront']} & {m['VkeySFrontCi']} \\\\",
     "\\addlinespace[2pt]", "\\multicolumn{3}{@{}l}{\\emph{Error correlation of two models}}\\\\",
     f"HELM above 80\\%: original key & {m['VphiOHelmTop']} & {m['VphiOHelmTopCi']} \\\\",
     f"\\quad experts' key & {m['VphiRHelmTop']} & {m['VphiRHelmTopCi']} \\\\",
     f"Frontier: original key & {m['VphiOFront']} & {m['VphiOFrontCi']} \\\\",
     f"\\quad experts' key & {m['VphiRFront']} & {m['VphiRFrontCi']} \\\\",
     f"\\quad forced by the wrong keys alone & {m['VforcRFront']} & {m['VforcRFrontCi']} \\\\",
     f"Frontier minus HELM above 80\\%, original key$^{{\\ast}}$ & {m['VphiOd']} & {m['VphiOdCi']} \\\\",
     f"\\quad experts' key$^{{\\ast}}$ & {m['VphiRd']} & {m['VphiRdCi']} \\\\",
     "\\bottomrule", "\\end{tabular}"]
R = ["\\begin{tabular}{@{}l@{\\hskip 4pt}c@{\\hskip 5pt}c@{}}", "\\toprule", " & Estimate & 95\\% interval \\\\", "\\midrule",
     f"\\multicolumn{{3}}{{@{{}}l}}{{\\emph{{Swapping the teacher: error correlation with the judge}}}}\\\\",
     f"SmolLM2-1.7B: the judge's student & {m['VownT']} & {m['VownTCi']} \\\\",
     f"\\quad the placebo's student & {m['VplacT']} & {m['VplacTCi']} \\\\",
     f"\\quad difference, across the twelve judges & {m['VgapT']} & {m['VgapTJ']}$^{{\\ddagger}}$ \\\\",
     f"OLMo-2-1B: difference & {m['VgapO']} & {m['VgapOJ']}$^{{\\ddagger}}$ \\\\",
     f"Llama-3.1-8B (six judges): difference & {m['VgapL']} & {m['VgapLJ']}$^{{\\ddagger}}$ \\\\",
     "\\addlinespace[2pt]", f"\\multicolumn{{3}}{{@{{}}l}}{{\\emph{{Six judges, four students: 360M, 1.7B, 1B, 8B}}}}\\\\",
     f"Students' accuracy by the human vote (\\%) & \\multicolumn{{2}}{{c}}{{{m['VaccSSix']}, {m['VaccTSix']}, {m['VaccOSix']}, {m['VaccLSix']}}} \\\\",
     f"Error correlation with the teacher & \\multicolumn{{2}}{{c}}{{{m['VownSSix']}, {m['VownTSix']}, {m['VownOSix']}, {m['VownLSix']}}} \\\\",
     f"\\quad human-vote student & \\multicolumn{{2}}{{c}}{{--, {m['VhownTSix']}, {m['VhownOSix']}, {m['VhownLSix']}}} \\\\",
     f"\\quad 8B $-$ 1.7B, the judge's own student & {m['VdOwn']} & {m['VdOwnCi']} \\\\",
     f"Mark over the human-vote student, $\\phi/\\phi_{{\\max}}$: 1.7B & {m['VmhNT']} & {m['VmhNTCi']} \\\\",
     f"\\quad OLMo-2-1B & {m['VmhNO']} & {m['VmhNOCi']} \\\\",
     f"\\quad Llama-3.1-8B & {m['VmhNL']} & {m['VmhNLCi']} \\\\",
     f"\\quad 8B $-$ 1.7B & {m['VdmhN']} & {m['VdmhNCi']} \\\\",
     f"Agreement with the teacher, 1.7B / 8B (\\%) & \\multicolumn{{2}}{{c}}{{{m['VagTSix']} / {m['VagLSix']}}} \\\\",
     f"\\quad human-vote student & \\multicolumn{{2}}{{c}}{{{m['VagHumTSix']} / {m['VagHumLSix']}}} \\\\",
     "\\addlinespace[2pt]", "\\multicolumn{3}{@{}l}{\\emph{The teacher as grader}}\\\\",
     f"Judges ranking their own students first, 1.7B & {NUM[m['VfirstT']]} of 12 & [{m['VfirstTLo']}, {m['VfirstTHi']}] \\\\",
     f"\\quad OLMo-2-1B; Llama-3.1-8B & {NUM[m['VfirstO']]} of 12; {NUM[m['VfirstL']]} of 6 & \\\\",
     f"Teacher's grade minus the human vote's (points), 1.7B & {m['VgainT']} & {m['VgainTCi']} \\\\",
     f"\\quad Llama-3.1-8B (six judges) & {m['VgainL']} & {m['VgainLCi']} \\\\",
     "\\bottomrule", "\\end{tabular}"]
open(f"{SRC}/tab_head8_keys.tex", "w").write("\n".join(L) + "\n"); open(f"{SRC}/tab_head8_teach.tex", "w").write("\n".join(R) + "\n")
print(len(new), "macros; wrote nums_v8.tex, tab_head8_keys.tex, tab_head8_teach.tex")
for k, v in new.items(): print(f"  {k} = {v}")
