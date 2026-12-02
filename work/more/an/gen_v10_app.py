"""(2026-11-24) Version 10 of the paper, appendix: the tables and macros that the appendix needs beyond the main text's (nums_v10a.tex).
Reads only analysis outputs (no number is typed here):
  an/v6_mmlu.json           counts, error correlations, forced correlations and covariance removed by group of models (questions resampled)
  an/v10_unan.json          agreement against the key in the convention of figure 2a (all questions, the six open ones included)
  an/v10_audit_experts.json panels of four frontier models against the experts' 85 corrections
  mark2/kin2.json           the correction of a judge's grades by d(2q-1), q by class of relation (39 students on SmolLM2-1.7B, seeds 1-2)
  an/v10_rb_loop.json       RewardBench 2: runs trained on GPT-4o-judged preferences against runs trained on Skywork's, by base and subset
  an/v6_swap.json           judge names
Writes into the paper source: nums_v10a.tex, tab_whose10.tex, tab_phi10.tex, tab_unan10.tex, tab_corr10.tex, tab_corrjudge10.tex, tab_rbloop10.tex.
usage: python3 -I gen_v10_app.py [paper source folder]"""
import os as _os
_R = _os.path.dirname(_os.path.abspath(__file__))
while not _os.path.exists(_os.path.join(_R, ".repo_root")) and _os.path.dirname(_R) != _R: _R = _os.path.dirname(_R)
import sys, json, re
SRC = sys.argv[1] if len(sys.argv) > 1 else (_R + "/paper"); A = (_R + "/work/more/an")
MM = json.load(open(f"{A}/v6_mmlu.json")); me, mc, mn = MM["est"], MM["ci"], MM["counts"]
UN = json.load(open(f"{A}/v10_unan.json")); ue, uc, un = UN["est"], UN["ci"], UN["counts"]
AU = json.load(open(f"{A}/v10_audit_experts.json")); assert AU["experts_only"] and AU["positives"] == 85 and AU["NB"] == 1000; au = AU["stats"]
KN = json.load(open((_R + "/work/mark2/kin2.json"))); ks, kb = KN["stats"], KN["by_judge"]; assert KN["models"] == 39
RB = json.load(open(f"{A}/v10_rb_loop.json")); re_, rc = RB["est"], RB["ci"]
NAME = json.load(open(f"{A}/v6_swap.json"))["names"]
mac = {}
for fn in ("nums", "nums_m", "nums_r", "nums_v6", "nums_v8", "nums_v9", "nums_v10"):
    for name, val in re.findall(r"\\newcommand\{\\([A-Za-z]+)\}\{(.*)\}\s*$", open(f"{SRC}/{fn}.tex").read(), re.M): mac[name] = val
new = {}
def put(k, v):
    assert re.fullmatch(r"[A-Za-z]+", k), k; assert k not in new and k not in mac, k; new[k] = str(v)
def fd(x, d):
    s = f"{x:.{d}f}"
    return s.lstrip("-") if float(s) == 0 else s
def num(x, d=1):
    s = fd(x, d); return "$-$" + s[1:] if s.startswith("-") else s
def ci(c, d=1, s=1): return "[" + ", ".join(num(s * v, d) for v in c) + "]"
def sg(x, d=1):
    s = fd(x, d)
    if float(s) == 0: return s
    return "$-$" + s[1:] if s.startswith("-") else "$+$" + s
th = lambda n: f"{int(n):,}".replace(",", "{,}")
# ---------------------------------------------------------------- tab:whose (experts' key for every group; crowd and sources for the frontier only)
p = lambda k, d=1: f"{100 * me[k]:.{d}f} [{100 * mc[k][0]:.{d}f}, {100 * mc[k][1]:.{d}f}]"
G = (("helm70", "HELM, both below 70\\%"), ("helm7080", "HELM, both 70--80\\%"), ("helm80", "HELM, both at least 80\\%"), ("frontier", "Frontier"))
L = ["\\begin{tabular}{@{}lcccccccc@{}}", "\\toprule",
     " & & Joint & Same & \\multicolumn{3}{c}{Key wrong (\\%)} & \\multicolumn{2}{c}{Covariance removed (\\%)} \\\\", "\\cmidrule(lr){5-7}\\cmidrule(l){8-9}",
     "Two models & Pairs & misses & answer (\\%) & experts & + crowd & + sources & experts' keys & all known \\\\", "\\midrule"]
for g, nm in G:
    fr = g == "frontier"
    L.append(f"{nm} & {MM['pairs'][g]} & {th(round(me[f'both|{g}']))} & {100 * me[f'same_share|{g}']:.0f} & {p(f'keywrong_redux|{g}')} & "
             + (f"{100 * me[f'keywrong_crowd|{g}']:.1f} & {p(f'keywrong_sources|{g}')}" if fr else "-- & --")
             + f" & {p(f'covshare_redux|{g}')} & " + (p(f"covshare_sources|{g}") if fr else "--") + " \\\\")
L += ["\\bottomrule", "\\end{tabular}"]; open(f"{SRC}/tab_whose10.tex", "w").write("\n".join(L) + "\n")
# ---------------------------------------------------------------- tab:phi
q2 = lambda k: f"{me[k]:.2f} [{mc[k][0]:.2f}, {mc[k][1]:.2f}]"
L = ["\\begin{tabular}{@{}lccccc@{}}", "\\toprule", " & \\multicolumn{3}{c}{Measured error correlation, by the} & \\multicolumn{2}{c}{Forced by wrong keys alone} \\\\",
     "\\cmidrule(lr){2-4}\\cmidrule(l){5-6}", "Two models & original key & experts' key & key with sources & experts' keys & with sources \\\\", "\\midrule"]
for g, nm in G:
    fr = g == "frontier"
    L.append(f"{nm} & {q2(f'phi_orig|{g}')} & {q2(f'phi_redux|{g}')} & " + (q2(f"phi_sources|{g}") if fr else "--") + f" & {q2(f'forced_redux|{g}')} & " + (q2(f"forced_sources|{g}") if fr else "--") + " \\\\")
L += ["\\bottomrule", "\\end{tabular}"]; open(f"{SRC}/tab_phi10.tex", "w").write("\n".join(L) + "\n")
put("VAerrFlawedReduxHelm", f"{me['errflawed_redux_helm80']:.0f}"); put("VAerrSoundReduxHelm", f"{me['errsound_redux_helm80']:.0f}")
put("VAphiReduxHelmLow", f"{me['phi_redux|helm70']:.2f}"); put("VAphiReduxHelmTop", f"{me['phi_redux|helm80']:.2f}")
assert mac["VphiOrig"] == f"{me['phi_orig|frontier']:.2f}" and mac["VphiRedux"] == f"{me['phi_redux|frontier']:.2f}" and mac["VforcedReduxHelmTop"] == f"{me['forced_redux|helm80']:.2f}"
# ---------------------------------------------------------------- tab:unan (all questions, as in figure 2a)
K = (2, 4, 6, 8, 10, 12); pc0 = lambda k: f"{100 * ue[k]:.0f} [{100 * uc[k][0]:.0f}, {100 * uc[k][1]:.0f}]"
L = ["\\begin{tabular}{@{}lcccccc@{}}", "\\toprule", "$k$ & " + " & ".join(map(str, K)) + " \\\\", "\\midrule",
     "Questions & " + " & ".join(f"{ue[f'n{k}']:.0f}" for k in K) + " \\\\",
     "Key corrected by the experts (\\%) & " + " & ".join(pc0(f"redux{k}") for k in K) + " \\\\",
     "Key known wrong (\\%) & " + " & ".join(pc0(f"known{k}") for k in K) + " \\\\", "\\bottomrule", "\\end{tabular}"]
open(f"{SRC}/tab_unan10.tex", "w").write("\n".join(L) + "\n")
assert int(ue["n12"]) == un["unanimous"] == int(mac["VunanAll"]) and int(ue["n2"]) == int(mac["VnAgTwo"]) and int(ue["n8"]) == int(mac["VnAgEight"])
assert f"{100 * ue['redux12']:.0f}" == mac["VunanRTwelve"] and f"{100 * ue['redux2']:.0f}" == mac["VunanRTwo"] and f"{100 * ue['redux8']:.0f}" == mac["VunanREight"]
put("VAunanReduxRecall", f"{100 * un['redux_flagged_by_unanimity'] / un['redux']:.0f}"); assert un["redux_flagged_by_unanimity"] == int(mac["VunanRedux"])
put("VAunanKnownAll", f"{100 * un['unanimous_known_wrong'] / un['unanimous']:.0f}"); assert un["unanimous_known_wrong"] == int(mac["VunanWrong"])
# ---------------------------------------------------------------- panels of four against the experts' corrections
for nl, w in ((1, "One"), (2, "Two"), (3, "Three")):
    put(f"VApanPrec{w}", f"{au[f'precision|{nl} labs'][0]:.2f}"); put(f"VApanRec{w}", f"{au[f'recall|{nl} labs'][0]:.2f}"); put(f"VApanN{w}", f"{au[f'panels|{nl} labs'][0]:.0f}")
put("VApanDiff", sg(au["precision 3 labs - 1 lab"][0], 2)); put("VApanDiffCi", ci(au["precision 3 labs - 1 lab"][1:], 2))
for L_, w in (("anthropic", "A"), ("google", "G"), ("openai", "O")): put(f"VApanLab{w}", f"{au[f'lab {L_}|precision'][0]:.2f}")
put("VApanR", num(au["r precision, corr"][0], 2)); put("VApanRCi", ci(au["r precision, corr"][1:], 2))
put("VApanCoef", f"{-10 * au['coef corr'][0]:.0f}"); put("VApanCoefCi", "[" + ", ".join(f"{-10 * v:.0f}" for v in sorted(au["coef corr"][1:], reverse=True)) + "]")
assert au["all twelve|flagged"][0] == un["unanimous"] and abs(au["all twelve|recall"][0] - un["redux_flagged_by_unanimity"] / 85) < 1e-12
# ---------------------------------------------------------------- the correction of a judge's grades (kin2.json)
CL = (("own", "the judge itself"), ("related", "the other judge of its series"), ("same kind", "another judge of its group"), ("other kind", "a judge of the other group"),
      ("human-trained", "the human vote"), ("placebo", "a placebo"), ("rule", "the length rule"))
b = lambda m, kn: ks[f"bias|{m}|{kn}"]
L = ["\\begin{tabular}{@{}lccc@{}}", "\\toprule", "Teacher of the student & No correction & One shift & By relation \\\\", "\\midrule",
     "\\multicolumn{4}{@{}l}{\\emph{Judge's grade minus the human vote's (points)}}\\\\"]
for kn, nm in CL:
    L.append(f"\\quad {nm} & " + " & ".join(f"{sg(100 * b(m, kn)[0])} {ci(b(m, kn)[1:], 1, 100)}" for m in ("raw", "one shift", "kinship")) + " \\\\")
L += ["\\addlinespace[2pt]",
      "Mean absolute difference (points) & " + " & ".join(f"{100 * ks[f'mae|{m}'][0]:.1f} {ci(ks[f'mae|{m}'][1:], 1, 100)}" for m in ("raw", "one shift", "kinship")) + " \\\\",
      "Rank correlation over the students & " + f"{ks['spearman|raw'][0]:.2f} {ci(ks['spearman|raw'][1:], 2)} & as without & {ks['spearman|kinship'][0]:.2f} {ci(ks['spearman|kinship'][1:], 2)} \\\\",
      "Rank of the human-vote students (of 13) & " + f"{ks['H rank|raw'][0]:.1f} {ci(ks['H rank|raw'][1:], 1)} & as without & {ks['H rank|kinship'][0]:.1f} {ci(ks['H rank|kinship'][1:], 1)} \\\\",
      "Judges that rank them first & " + f"{ks['H top|raw'][0]:.0f} & as without & {ks['H top|kinship'][0]:.0f} [{ks['H top|kinship'][1]:.0f}, {ks['H top|kinship'][2]:.0f}] \\\\",
      "\\bottomrule", "\\end{tabular}"]
open(f"{SRC}/tab_corr10.tex", "w").write("\n".join(L) + "\n")
assert abs(ks["spearman|raw"][0] - ks["spearman|one shift"][0]) < 1e-12
assert mac["VcorrOwnRaw"] == f"{100 * b('raw', 'own')[0]:.1f}" and mac["VcorrOwnKin"] == f"{100 * b('kinship', 'own')[0]:.1f}" and mac["VcorrMaeRaw"] == f"{100 * ks['mae|raw'][0]:.1f}"
put("VAownRaw", f"{100 * b('raw', 'own')[0]:.1f}"); put("VArelRaw", f"{100 * b('raw', 'related')[0]:.1f}"); put("VAsameRaw", f"{100 * b('raw', 'same kind')[0]:.1f}")
put("VAunrelMax", f"{max(abs(100 * b('raw', k)[0]) for k in ('other kind', 'human-trained', 'placebo', 'rule')):.1f}")
put("VAoneLo", f"{min(-100 * b('one shift', k)[0] for k in ('other kind', 'human-trained', 'placebo')):.1f}"); put("VAoneHi", f"{max(-100 * b('one shift', k)[0] for k in ('other kind', 'human-trained', 'placebo')):.1f}")
put("VAmaeOne", f"{100 * ks['mae|one shift'][0]:.1f}"); put("VAkinMax", f"{max(abs(100 * b('kinship', k)[0]) for k, _ in CL):.1f}")
put("VAspRaw", f"{ks['spearman|raw'][0]:.2f}"); put("VAspKin", f"{ks['spearman|kinship'][0]:.2f}"); put("VAgspRaw", f"{ks['group spearman|raw'][0]:.2f}"); put("VAgspKin", f"{ks['group spearman|kinship'][0]:.2f}")
put("VAnBetterSp", f"{ks['n better spearman'][0]:.0f}"); put("VAqOwn", f"{KN['q_by_kin']['own']:.2f}"); put("VAqHum", f"{KN['q_by_kin']['human-trained']:.2f}"); put("VAqOther", f"{KN['q_by_kin']['other kind']:.2f}")
worse = [NAME[y] for y in KN["judges"] if kb[y]["mae_kin"] > kb[y]["mae_raw"]]; put("VAworseN", len(worse))
L = ["\\begin{tabular}{@{}lccccccl@{}}", "\\toprule", " & \\multicolumn{2}{c}{Mean abs.\\ difference} & \\multicolumn{2}{c}{Rank correlation} & \\multicolumn{2}{c}{Human-vote students' rank} & First after \\\\",
     "\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}\\cmidrule(lr){6-7}", "Judge & before & after & before & after & before & after & the correction \\\\", "\\midrule"]
for y in ("C", "CS", "MF", "ML", "OM", "ON", "Q7", "Q3", "P5", "P3", "G8", "G2"):
    v = kb[y]; top = "the human vote's students" if v["top_kin"] == "H" else ("its own students" if v["top_kin"] == y else f"students of {NAME[v['top_kin']]}")
    L.append(f"{NAME[y]} & {100 * v['mae_raw']:.1f} & {100 * v['mae_kin']:.1f} & {num(v['sp_raw'], 2)} & {num(v['sp_kin'], 2)} & {v['H_rank_raw']:.0f} & {v['H_rank_kin']:.0f} & {top} \\\\")
L += ["\\bottomrule", "\\end{tabular}"]; open(f"{SRC}/tab_corrjudge10.tex", "w").write("\n".join(L) + "\n")
# ---------------------------------------------------------------- RewardBench 2: gaps by base and subset
SUBS = ["Factuality", "Math", "Precise IF", "Safety", "Focus"]; bases = RB["bases"]; assert len(bases) == int(mac["VrbBases"]) if mac["VrbBases"].isdigit() else True
L = ["\\begin{tabular}{@{}lcccccccc@{}}", "\\toprule", " & \\multicolumn{2}{c}{Runs} & \\multicolumn{5}{c}{Tulu~3 mix minus Skywork mix (points)} & Factuality minus \\\\", "\\cmidrule(lr){2-3}\\cmidrule(lr){4-8}",
     "Base & Tulu~3 & Skywork & " + " & ".join(SUBS) + " & Math, Precise IF \\\\", "\\midrule"]
for bs in bases:
    L.append(f"{bs} & {RB['runs'][bs + '|tulu']} & {RB['runs'][bs + '|skywork']} & " + " & ".join(sg(re_[f"gap|{bs}|{s_}"]) for s_ in SUBS) + f" & {sg(re_['did|' + bs])} {ci(rc['did|' + bs])} \\\\")
L += ["\\midrule", f"Mean over the bases & {sum(RB['runs'][b_ + '|tulu'] for b_ in bases)} & {sum(RB['runs'][b_ + '|skywork'] for b_ in bases)} & "
      + " & ".join(f"\\makecell{{{sg(re_['gap|mean|' + s_])}\\\\{{}}{ci(rc['gap|mean|' + s_])}}}" for s_ in SUBS) + f" & {sg(re_['did|mean'])} {ci(rc['did|mean'])} \\\\",
      "Prompts & & & " + " & ".join(str(RB["prompts"][s_]) for s_ in SUBS) + " & \\\\", "\\bottomrule", "\\end{tabular}"]
open(f"{SRC}/tab_rbloop10.tex", "w").write("\n".join(L) + "\n")
assert sum(RB["runs"].values()) == int(mac["VrbRuns"])
for s_, nm in (("Factuality", "Fact"), ("Safety", "Safety"), ("Focus", "Focus"), ("Math", "Math"), ("Precise IF", "Pif")): put(f"VArbPrompts{nm}", RB["prompts"][s_])
put("VArbTulu", sum(RB["runs"][b_ + "|tulu"] for b_ in bases)); put("VArbSky", sum(RB["runs"][b_ + "|skywork"] for b_ in bases))
put("VArbFactLo", fd(min(re_[f"gap|{b_}|Factuality"] for b_ in bases), 1)); put("VArbFactHi", fd(max(re_[f"gap|{b_}|Factuality"] for b_ in bases), 1))
assert all(re_[f"gap|{b_}|Focus"] < 0 for b_ in bases); put("VArbSafetyLower", ["none", "one", "two", "three", "four"][sum(re_[f"gap|{b_}|Safety"] < 0 for b_ in bases)])
open(f"{SRC}/nums_v10a.tex", "w").write("% generated by gen_v10_app.py from the stored analysis files\n" + "".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in new.items()))
print(len(new), "macros; wrote nums_v10a.tex, tab_whose10.tex, tab_phi10.tex, tab_unan10.tex, tab_corr10.tex, tab_corrjudge10.tex, tab_rbloop10.tex")
for k, v in new.items(): print(f"  {k} = {v}")
print("judges whose mean absolute difference rises:", worse)
