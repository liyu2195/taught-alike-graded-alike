"""(2026-11-25) Version 12 macros (nums_v12.tex) from stored analysis files:
  v12/v12_parity.json        frontier vs HELM >= 80% error correlation by the original and the experts' key (two-way resamples)
  v12/v12_recuse.json        recusal by family and the other ways to grade with judges, per base (v12_recuse.py)
  v12/v12_recuse_pool.json   pooled gain over a single judge and the paired family gaps (v12_recuse_pool.py)
  v12/v12_inherit.json       how alike two judges are against how alike their students are (agreement, no reference)
  mark2/jury12.json          panels of the twelve judges (mixed families against one family)
  story/lineage_nn.json      nearest neighbours of toxicity scorers (Civil Comments, Wikipedia E12)
  fix/mmlu_root3.json        Corollary 2 (single-rate form of Lemma 1) against the observed change, all pairs and out of sample
usage: python3 -I gen_v12.py [paper source folder]"""
import os as _os
_R = _os.path.dirname(_os.path.abspath(__file__))
while not _os.path.exists(_os.path.join(_R, ".repo_root")) and _os.path.dirname(_R) != _R: _R = _os.path.dirname(_R)
import sys, json, re
SRC = sys.argv[1] if len(sys.argv) > 1 else (_R + "/paper"); V = (_R + "/work/more/v12")
mac = {}
for fn in ("nums", "nums_m", "nums_r", "nums_v6", "nums_v8", "nums_v9", "nums_v10", "nums_v10a", "nums_v11", "nums_v11b"):
    for name, val in re.findall(r"\\newcommand\{\\([A-Za-z]+)\}\{(.*)\}\s*$", open(f"{SRC}/{fn}.tex").read(), re.M): mac[name] = val
new = {}
def put(k, v):
    assert re.fullmatch(r"[A-Za-z]+", k), k; assert k not in new and k not in mac, ("macro exists", k); new[k] = str(v)
def f(x, d): return f"{x:.{d}f}"
def sg(x, d): return ("$+" if round(x, d) > 0 else "$-" if round(x, d) < 0 else "$") + f"{abs(x):.{d}f}$"
def ci(c, d): return "[" + ", ".join((f"{v:.{d}f}" if round(v, d) >= 0 else f"$-${abs(v):.{d}f}") for v in c) + "]"
# --- parity
P = json.load(open(f"{V}/v12_parity.json")); e, c = P["est"], P["ci"]
assert f(e["front|orig"], 2) == mac["VphiOrig"] and f(e["front|experts"], 2) == mac["VphiRedux"] and f(e["helm80|orig"], 2) == mac["VphiOrigHelmTop"] and f(e["helm80|experts"], 2) == mac["VphiReduxHelmTop"]
put("VparGapO", sg(e["gap|orig"], 2)); put("VparGapOCi", ci(c["gap|orig"], 2)); put("VparGapR", sg(e["gap|experts"], 2)); put("VparGapRCi", ci(c["gap|experts"], 2))
put("VparKey", sg(e["key_part_of_gap"], 2)); put("VparKeyCi", ci(c["key_part_of_gap"], 2)); put("VparNTop", P["n_helm80"])
# --- recusal
R = json.load(open(f"{V}/v12_recuse.json")); RP = json.load(open(f"{V}/v12_recuse_pool.json"))
for b, s in (("T", "T"), ("O", "O"), ("L8", "L")):
    x = R[b]; put(f"VrecRho{s}", f(x["M2"]["rho_all"], 2)); put(f"VrecOne{s}", f(x["M0_mean"]["rho_all"], 2)); put(f"VrecBest{s}", f(x["M0_max"]["rho_all"], 2))
    put(f"VrecAll{s}", f(x["M1"]["rho_all"], 2) if x["M1"]["rho_all"] >= 0 else f"$-${abs(x['M1']['rho_all']):.2f}"); put(f"VrecSer{s}", f(x["M3"]["rho_all"], 2))
    put(f"VrecRhoJ{s}", f(x["M2"]["rho_judges"], 2)); put(f"VrecOneJ{s}", f(x["M0_mean"]["rho_judges"], 2))
    put(f"VrecHalf{s}", f(x["cross_half"]["M2"], 2)); put(f"VrecHalfOne{s}", f(x["cross_half"]["M0_mean"], 2)); put(f"VrecCeil{s}", f(x["cross_half"]["ceiling"], 2))
    put(f"VrecHrankOne{s}", f(x["M0_mean"]["rank_H"], 1)); put(f"VrecHrank{s}", x["M2"]["rank_H"]); put(f"VrecHfirst{s}", f"{100 * x['M2_rank_H_first_share']:.0f}")
    assert x["M2"]["rank_H"] == 1
    for fam, nm in (("API judges", "Api"), ("open-weight judges", "Open")):
        put(f"VrecGap{nm}{s}", f(RP["fam_gap"][b][fam], 1)); put(f"VrecGap{nm}{s}Ci", ci(RP["fam_gap_ci"][f"{b}|{fam}"], 1))
xs = R["S"]; put("VrecRhoS", f(xs["M2"]["rho_judges"], 2)); put("VrecOneS", f(xs["M0_mean"]["rho_judges"], 2)); put("VrecAllS", f(xs["M1"]["rho_judges"], 2)); put("VrecCeilS", f(xs["cross_half"]["ceiling"], 2))
put("VrecSerS", f(xs["M3"]["rho_judges"], 2)); put("VrecBestS", f(xs["M0_max"]["rho_judges"], 2)); put("VrecHalfS", f(xs["cross_half"]["M2"], 2)); put("VrecHalfOneS", f(xs["cross_half"]["M0_mean"], 2))
put("VrecMean", f(RP["point"]["M2_mean_rho_all"], 2)); put("VrecOneMean", f(RP["point"]["M0_mean_rho_all"], 2))
put("VrecGain", sg(RP["point"]["M2_mean_rho_all"] - RP["point"]["M0_mean_rho_all"], 2)); put("VrecGainCi", ci(RP["pooled_gain"][1:3], 2))
gaps = [RP["fam_gap"][b][fam] for b in ("T", "O", "L8") for fam in ("API judges", "open-weight judges")]
put("VrecGapLo", f(min(gaps), 1)); put("VrecGapHi", f(max(gaps), 1)); assert all(v[0] > 0 for v in RP["fam_gap_ci"].values())
# --- inheritance (agreement, no reference)
I = json.load(open(f"{V}/v12_inherit.json"))
for b, s in (("T", "T"), ("O", "O"), ("L8", "L"), ("S", "S")):
    put(f"VinhSlope{s}", f(I[b]["slope_agree"], 2)); put(f"VinhR{s}", f(I[b]["r_agree"], 2))
for b, s_ in (("T", "T"), ("O", "O"), ("L8", "L"), ("S", "S")): put(f"VinhPhiSlope{s_}", f(I[b]["slope_phi"], 2)); put(f"VinhPhiR{s_}", f(I[b]["r_phi"], 2))
put("VinhSlopeTCi", ci(I["T"]["ci"]["slope_agree"], 2)); put("VinhRMin", f(min(I[b]["r_agree"] for b in I), 2))
put("VinhSlopeLo", f(min(I[b]["slope_agree"] for b in I), 2)); put("VinhSlopeHi", f(max(I[b]["slope_agree"] for b in I), 2))
# --- panels of the twelve judges
JY = json.load(open((_R + "/work/mark2/jury12.json")))["stats"]
put("VjuryMix", f(100 * JY["k5|coef|acc + mixed"][0], 1)); put("VjuryMixCi", ci([100 * v for v in JY["k5|coef|acc + mixed"][1:3]], 1))
put("VjuryPairs", f"{json.load(open((_R + '/work/mark2/jury12.json')))['pairs']:,}".replace(",", "{,}")); put("VjuryCorr", f(abs(100 * 0.1 * JY["k5|coef|acc + corr"][0]), 1))   # points of accuracy per 0.1 of mean pairwise error correlation
assert f(100 * JY["acc|majority of twelve"][0], 1) == mac["pMaj"]
# --- toxicity scorers
NN = json.load(open((_R + "/work/story/lineage_nn.json")))
put("VnnCivPar", f"{100 * NN['civil']['nn_same_paradigm']:.0f}"); put("VnnCivSig", f"{100 * NN['civil']['nn_same_signal']:.0f}"); put("VnnCivSigN", NN["civil"]["evaluators_with_a_same_signal_partner"])
def pv(x): return "0.0001" if x < 0.00015 else f"{x:.3f}"
put("VnnCivP", pv(NN["civil"]["p_paradigm"])); put("VnnCivSigP", pv(NN["civil"]["p_signal"])); put("VnnWikP", pv(NN["w12"]["p_paradigm"])); put("VnnWikSigP", pv(NN["w12"]["p_signal"]))
put("VnnWikPar", f"{100 * NN['w12']['nn_same_paradigm']:.0f}"); put("VnnWikSig", f"{100 * NN['w12']['nn_same_signal']:.0f}"); put("VnnWikSigN", NN["w12"]["evaluators_with_a_same_signal_partner"])
# --- Corollary 2 against the observed change
RT = json.load(open((_R + "/work/fix/mmlu_root3.json")))
put("VfitR", f(RT["scalars"]["r"][0], 2)); put("VfitOos", f(RT["out_of_sample"]["r"][0], 2)); put("VfitOosCi", ci(RT["out_of_sample"]["r"][1:3], 2)); put("VfitPairs", f"{RT['n_pairs']:,}".replace(",", "{,}"))
open(f"{SRC}/nums_v12.tex", "w").write("% generated by gen_v12.py from the stored analysis files\n" + "".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in new.items()))
print(len(new), "macros"); [print(f"  {k} = {v}") for k, v in new.items()]
# ---- the main-text table of headline numbers, version 12 (macro references; values come from the nums files)
TL = r"""\begin{tabular}{@{}l@{\hskip 4pt}c@{\hskip 5pt}c@{}}
\toprule
 & Estimate & 95\% interval \\
\midrule
\multicolumn{3}{@{}l}{\emph{All twelve frontier models give one answer against the key}}\\
Questions: experts' keys; wrong by a source & \VunanAll: \VunanRedux; \VsrcWrong & \\
\quad open; key upheld & \VsrcOpenN; \VsrcUpheldN & \\
\quad share of the error covariance (\%) & \VcovUnan & \VcovUnanCi \\
Experts' keys when $\ge$2 / $\ge$8 / 12 agree (\%) & \multicolumn{2}{c}{\VunanRTwo{} / \VunanREight{} / \VunanRTwelve} \\
\addlinespace[2pt]
\multicolumn{3}{@{}l}{\emph{Wrong keys among the misses of frontier models (\%)}}\\
Joint misses: experts' keys; all known wrong & \VkeyFrontRedux; \VkeyFront & \VkeyFrontCi \\
Best model's misses: experts'; all known & \VbestShareRedux; \VbestShareKnown & \VbestShareKnownCi \\
\addlinespace[2pt]
\multicolumn{3}{@{}l}{\emph{Covariance removed by the experts' keys (\%)}}\\
Earlier models below 70\% & \VremHelmLowD & \VremHelmLowDCi$^{\ast}$ \\
\quad 70--80\%; 80\% or more & \VremHelmMidD; \VremHelmTopD & \\
\quad frontier models & \VremFrontD & \VremFrontDCi$^{\ast}$ \\
\quad frontier minus earlier, 80\% or more & \VremdD & \VremdDCi$^{\ast}$ \\
Frontier, all \VnWrongAll{} known wrong keys & \VcovSrc & \VcovSrcCi \\
\addlinespace[2pt]
\multicolumn{3}{@{}l}{\emph{Error correlation: frontier; earlier models, 80\% or more}}\\
Original key & \VphiOrig; \VphiOrigHelmTop & \\
Experts' key & \VphiRedux; \VphiReduxHelmTop & \\
Key's part of the frontier's excess & \VparKey & \VparKeyCi$^{\ast}$ \\
Frontier, all known wrong keys corrected & \VphiSrc & \\
Added by the experts' wrong keys (\cref{thm:root}) & \VkeyPartFront & \VkeyPartFrontCi \\
\addlinespace[2pt]
\multicolumn{3}{@{}l}{\emph{Fourteen benchmarks cleaned by hand, 17 models}}\\
Covariance removed, one-answer sets (\%) & \cShare & \VplatShareCi \\
\quad by the wrong labels alone & \cLabels & \VplatLabelsCi \\
Independent models: original; cleaned & \cNeffOrig; \cNeffClean & \\
\bottomrule
\end{tabular}
"""
TR = r"""\begin{tabular}{@{}l@{\hskip 4pt}c@{\hskip 5pt}c@{}}
\toprule
 & Estimate & 95\% interval \\
\midrule
\multicolumn{3}{@{}l}{\emph{A student's error correlation with a judge (SmolLM2-1.7B)}}\\
Its teacher; the teacher's series partner & \VownT; \VkinPartT & \\
\quad another of its group; the other group & \VkinKindT; \VkinOtherT & \\
Teacher minus placebo & \VgapT & \VgapTJ$^{\ddagger}$ \\
\quad OLMo-2-1B; Llama-3.1-8B & \VgapO; \VgapL & \\
Teacher minus the judge most like it & \VmcGapT & \VmcGapTCi$^{\ddagger}$ \\
\quad OLMo-2-1B; Llama-3.1-8B & \VmcGapO; \VmcGapL & \\
Teacher's margin, growth 1.7B to 8B (points) & \VtrDmh & \VtrDmhCi \\
\addlinespace[2pt]
\multicolumn{3}{@{}l}{\emph{Agreement without a reference (\%, SmolLM2-1.7B)}}\\
Students of two judges; the two judges & \VampStudT; \VampTeachT & \\
\quad difference & \VampDiffT & \VampDiffTCi \\
Students' agreement on the judges', slope & \VinhSlopeT & \VinhSlopeTCi \\
\addlinespace[2pt]
\multicolumn{3}{@{}l}{\emph{Thirteen graders, thirteen student groups (SmolLM2-1.7B)}}\\
Graders that rank their own students first & \VgrFirstTN{} of 13 & \VgrFirstTCi \\
Rank correlation: within API; within open; across & \multicolumn{2}{c}{\VgrRhoApiT; \VgrRhoOpenT; \VgrRhoCrossT} \\
Credit to own students (points) & \VgainT & \VgainTJ$^{\ddagger}$ \\
\quad partner's; same group; other group & \multicolumn{2}{c}{$+$\VgainPartT; $+$\VgainKindT; $-$\VgainOtherKindT} \\
\addlinespace[2pt]
\multicolumn{3}{@{}l}{\emph{Recusal: rank correlation with the human vote's order}}\\
Recused judges: 1.7B; 1B; 8B & \multicolumn{2}{c}{\VrecRhoT; \VrecRhoO; \VrecRhoL} \\
A single judge, mean & \multicolumn{2}{c}{\VrecOneT; \VrecOneO; \VrecOneL} \\
Gain, mean over the three bases & \VrecGain & \VrecGainCi \\
\addlinespace[2pt]
\multicolumn{3}{@{}l}{\emph{Public reward models (RewardBench~2)}}\\
Error correlation: seed; another developer & \VladSeed; \VladDev & \\
142 public models count as & \VpoolEq & \VpoolEqCi$^{\S}$ \\
\bottomrule
\end{tabular}
"""
open(f"{SRC}/tab_head12_keys.tex", "w").write(TL); open(f"{SRC}/tab_head12_teach.tex", "w").write(TR); print("wrote tab_head12_keys.tex, tab_head12_teach.tex")

# ---- appendix table: recusal and the other ways to grade with judges
TRC = r"""\begin{tabular}{@{}lcccccc@{}}
\toprule
 & One judge & All judges & Recused & Recused & Cross-half: & Human-vote students' \\
Base & mean; best & averaged & by series & by group & recused; ceiling & rank: one judge; recused \\
\midrule
SmolLM2-1.7B & \VrecOneT; \VrecBestT & \VrecAllT & \VrecSerT & \VrecRhoT & \VrecHalfT; \VrecCeilT & \VrecHrankOneT; \VrecHrankT{} (\VrecHfirstT\%) \\
OLMo-2-1B & \VrecOneO; \VrecBestO & \VrecAllO & \VrecSerO & \VrecRhoO & \VrecHalfO; \VrecCeilO & \VrecHrankOneO; \VrecHrankO{} (\VrecHfirstO\%) \\
Llama-3.1-8B & \VrecOneL; \VrecBestL & \VrecAllL & \VrecSerL & \VrecRhoL & \VrecHalfL; \VrecCeilL & \VrecHrankOneL; \VrecHrankL{} (\VrecHfirstL\%) \\
SmolLM2-360M$^{\dagger}$ & \VrecOneS; \VrecBestS & \VrecAllS & \VrecSerS & \VrecRhoS & \VrecHalfS; \VrecCeilS & -- \\
\bottomrule
\end{tabular}
"""
open(f"{SRC}/tab_recuse12.tex", "w").write(TRC); print("wrote tab_recuse12.tex")
