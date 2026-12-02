"""(2026-11-24) Version 7 of the paper (as version 6.1, plus the student side by base from an/v7_trend.json; also reads an/v61_l8.json, an/v61_vc.json, an/m3_vc_ph.json and the compute records): every new number of the text as a LaTeX macro, and the tables that hold new numbers.
Reads only analysis outputs (no number is typed here):
  an/w3_an.json  an/m2_an.json  an/v6_swap.json  an/v6_vc.json  an/v6_mmlu.json  reason/x6_an.json  reason/x6_an12_low.json  reason/qset.json  s1/s1_verdicts.json
Writes into the paper source: nums_v6.tex, tab_judges6.tex, tab_w3bases.tex, tab_w3api.tex, tab_w3two.tex, tab_whose6.tex, tab_unan6.tex, tab_sources.tex.
usage: python3 -I gen_v6.py [paper source folder]"""
import os as _os
_R = _os.path.dirname(_os.path.abspath(__file__))
while not _os.path.exists(_os.path.join(_R, ".repo_root")) and _os.path.dirname(_R) != _R: _R = _os.path.dirname(_R)
import sys, json, re
SRC = sys.argv[1] if len(sys.argv) > 1 else (_R + "/paper"); A = (_R + "/work/more/an"); M = (_R + "/work/more")
W3 = json.load(open(f"{A}/w3_an.json")); M2 = json.load(open(f"{A}/m2_an.json")); SW = json.load(open(f"{A}/v6_swap.json")); VC = json.load(open(f"{A}/v61_vc.json")); VC0 = json.load(open(f"{A}/m3_vc_ph.json")); L8 = json.load(open(f"{A}/v61_l8.json")); le, lc = L8["est"], L8["ci"]
assert all(abs(VC["fit"][k]["mean_abs"] - VC0["fit"][k]["mean_abs"]) < 1e-9 and VC["fit"][k]["n"] == VC0["fit"][k]["n"] for k in ("JJ", "SJ", "SS")) and VC["params"]["n_params"] == VC0["params"]["n_params"]; MM = json.load(open(f"{A}/v6_mmlu.json"))
X11 = json.load(open(f"{M}/reason/x6_an.json")); X12 = json.load(open(f"{M}/reason/x6_an12_low.json")); QS = json.load(open(f"{M}/reason/qset.json")); S1 = json.load(open(f"{M}/s1/s1_verdicts.json"))
we, wc, wt = W3["est"], W3["ci"], W3["t_across_judges"]; se, sc, st = SW["est"], SW["ci"], SW["t_across_judges"]; me, mc, mn = MM["est"], MM["ci"], MM["counts"]
J = ["C", "CS", "MF", "ML", "OM", "ON", "Q7", "Q3", "P5", "P3", "G8", "G2"]; NAME = SW["names"]
WORD = {0: "none", 1: "one", 2: "two", 3: "three", 4: "four", 5: "five", 6: "six", 7: "seven", 8: "eight", 9: "nine", 10: "ten", 11: "eleven", 12: "twelve"}
mac = {}
def put(k, v):
    assert re.fullmatch(r"[A-Za-z]+", k), k; assert k not in mac, k; mac[k] = str(v)
f2 = lambda x: f"{x:.2f}"; f3 = lambda x: f"{x:.3f}"; f1 = lambda x: f"{x:.1f}"; f0 = lambda x: f"{x:.0f}"; sg = lambda x, d=2: f"$+{x:.{d}f}$" if x >= 0 else f"$-{abs(x):.{d}f}$"
neg = lambda x, d: (f"$-${abs(x):.{d}f}" if round(x, d) < 0 else f"{abs(x):.{d}f}")
ci = lambda lo, hi, d=2: f"[{neg(lo, d)}, {neg(hi, d)}]"; th = lambda n: f"{int(n):,}".replace(",", "{,}")
def est_ci(prefix, v, c, d=2, signed=False):
    put(prefix, sg(v, d) if signed else f"{v:.{d}f}"); put(prefix + "Ci", ci(c[0], c[1], d))
# ---------------------------------------------------------------- MMLU
put("VunanAll", mn["unanimous"]); put("VunanRedux", mn["unanimous_rekeyed"]); put("VunanReduxHit", mn["unanimous_rekeyed_to_models"]); put("VunanLeft", mn["disputed"])
put("VsrcWrong", mn["src_wrong"]); put("VsrcModels", mn["src_models_right"]); put("VsrcUpheld", WORD[mn["src_upheld"]]); put("VsrcUpheldN", mn["src_upheld"]); put("VsrcOpen", WORD[mn["src_open"]]); put("VsrcOpenN", mn["src_open"])
put("VsrcQuoted", mn["src_by_basis"]["source"]); put("VsrcProof", WORD[mn["src_by_basis"]["proof"]]); put("VsrcLogic", WORD[mn["src_by_basis"]["logic"]]); put("VsrcFlawed", WORD[mn["src_no_right_option"]])
put("VcrowdOv", mn["crowd_overturned"]); put("VcrowdUp", WORD[mn["crowd_upheld"]]); put("VcrowdUpN", mn["crowd_upheld"]); put("VcrowdUnd", mn["crowd_undecided"]); put("VcrowdOvSrc", mn["crowd_overturned_src_wrong"]); put("VcrowdUndSrc", mn["crowd_undecided_src_wrong"])
assert mn["crowd_upheld_src_wrong"] == mn["crowd_upheld"]                                        # both keys the crowd upheld are wrong by their sources
put("VunanSettled", mn["unanimous_settled"]); put("VunanWrong", mn["unanimous_wrong"]); put("VunanLoPct", f0(100 * mn["unanimous_wrong"] / mn["unanimous"])); put("VunanModelsRight", mn["unanimous_models_right"])
put("VknownWrong", mn["known_wrong"]); put("VauditRecall", f0(100 * mn["known_wrong_found_by_unanimity"] / mn["known_wrong"])); put("VeightyFive", mn["rekeyed"])
lo12 = X12["low"]; hi12 = X12["high"]; lo11 = X11["low"]; hi11 = X11["high"]
assert abs(lo12["keywrong_sources"][0] - me["keywrong_sources|frontier"]) < 1e-9 and abs(lo12["keywrong_redux"][0] - me["keywrong_redux|frontier"]) < 1e-9
pc = lambda t, d=0: (f"{100 * t[0]:.{d}f}", ci(100 * t[1], 100 * t[2], d))
for nm, t in (("VkeyFront", lo12["keywrong_sources"]), ("VkeyFrontRedux", lo12["keywrong_redux"])):
    put(nm, pc(t)[0]); put(nm + "Ci", pc(t)[1]); put(nm + "D", pc(t, 1)[0]); put(nm + "DCi", pc(t, 1)[1]); put(nm + "Lo", f0(100 * t[1])); put(nm + "Hi", f0(100 * t[2]))
for g, nm in (("helm70", "Low"), ("helm7080", "Mid"), ("helm80", "Top")):
    put("VkeyHelm" + nm, f0(100 * me[f"keywrong_sources|{g}"])); put("VkeyHelm" + nm + "Redux", f0(100 * me[f"keywrong_redux|{g}"]))
put("Vjoint", f0(lo12["joint"][0])); put("Vsame", f0(100 * me["same_share|frontier"])); put("VkeyFrontUpper", f0(100 * me["keywrong_upper|frontier"])); put("VkeyFrontCrowd", f0(100 * me["keywrong_crowd|frontier"]))
put("VrN", th(len(QS["missed"]) + len(QS["sample"]))); put("VrMissed", th(len(QS["missed"]))); put("VrSample", len(QS["sample"]))
put("VrAccLo", f1(100 * lo11["acc"][0])); put("VrAccHi", f1(100 * hi11["acc"][0])); put("VrJointLo", f0(lo11["joint"][0])); put("VrJointHi", f0(hi11["joint"][0]))
put("VrKeyLo", f1(100 * lo11["keywrong_sources"][0])); put("VrKeyHi", f1(100 * hi11["keywrong_sources"][0])); put("VrKeyHiCi", ci(100 * hi11["keywrong_sources"][1], 100 * hi11["keywrong_sources"][2], 1)); put("VrKeyLoCi", ci(100 * lo11["keywrong_sources"][1], 100 * lo11["keywrong_sources"][2], 1))
put("VrKeyLoR", f0(100 * lo11["keywrong_sources"][0])); put("VrKeyHiR", f0(100 * hi11["keywrong_sources"][0])); put("VrKeyHiRCi", ci(100 * hi11["keywrong_sources"][1], 100 * hi11["keywrong_sources"][2], 0))
put("VrReduxLo", f1(100 * lo11["keywrong_redux"][0])); put("VrReduxHi", f1(100 * hi11["keywrong_redux"][0])); put("VrReduxHiCi", ci(100 * hi11["keywrong_redux"][1], 100 * hi11["keywrong_redux"][2], 1))
put("VrUnanLo", f0(lo11["unanimous"][0])); put("VrUnanHi", f0(hi11["unanimous"][0])); put("VrUnanHiKnown", f0(hi11["unanimous"][0] * hi11["unanimous_keywrong"][0]))
put("VrTwKeyLo", f1(100 * lo12["keywrong_sources"][0])); put("VrTwKeyHi", f1(100 * hi12["keywrong_sources"][0])); put("VrTwReduxLo", f1(100 * lo12["keywrong_redux"][0])); put("VrTwReduxHi", f1(100 * hi12["keywrong_redux"][0])); put("VrTwUnanLo", f0(lo12["unanimous"][0])); put("VrTwUnanHi", f0(hi12["unanimous"][0]))
pm = X11["per_model_acc"]; put("VrHaikuGain", f1(100 * (pm["haiku"][1] - pm["haiku"][0]))); put("VrLunaGain", f1(100 * (pm["o_luna"][1] - pm["o_luna"][0])))
put("VphiOrig", f2(me["phi_orig"])); put("VphiRedux", f2(me["phi_redux"])); put("VphiSrc", f2(me["phi_sources"])); put("VphiSrcCi", ci(*mc["phi_sources"])); put("VphiOrigCi", ci(*mc["phi_orig"]))
for nm, k in (("VcovSrc", "covshare_sources|frontier"), ("VcovRedux", "covshare_redux|frontier"), ("VcovSrcHelm", "covshare_sources|helm80"), ("VcovReduxHelm", "covshare_redux|helm80")):
    put(nm, f0(100 * me[k])); put(nm + "Ci", ci(100 * mc[k][0], 100 * mc[k][1], 0))
est_ci("VforcedSrc", me["forced_sources"], mc["forced_sources"]); est_ci("VforcedRedux", me["forced_redux"], mc["forced_redux"]); put("VforcedHelmTop", f2(me["forced_sources_helm80"])); put("VforcedHelmLow", f2(me["forced_sources_helm70"]))
put("VforcedShare", f0(100 * me["forced_share_sources"])); put("VforcedShareCi", ci(100 * mc["forced_share_sources"][0], 100 * mc["forced_share_sources"][1], 0)); put("VforcedShareRedux", f0(100 * me["forced_share_redux"]))
put("VerrFlawed", f0(me["errflawed_sources"])); put("VerrSound", f1(me["errsound_sources"])); put("VetaSrc", f1(me["eta_sources"])); put("VerrFlawedHelm", f0(me["errflawed_sources_helm80"])); put("VerrSoundHelm", f0(me["errsound_sources_helm80"]))
for k in (2, 4, 6, 8, 10, 12): put("Vunan" + WORD[k].capitalize(), f0(100 * me[f"unan{k}"])); put("Vunan" + WORD[k].capitalize() + "N", f0(me[f"unan{k}_n"]))
for g_, nm_ in (("helm70", "HelmLow"), ("helm7080", "HelmMid"), ("helm80", "HelmTop")): put("VphiOrig" + nm_, f2(me[f"phi_orig|{g_}"])); put("VphiSrc" + nm_, f2(me[f"phi_sources|{g_}"])); put("VphiSrc" + nm_ + "Ci", ci(*mc[f"phi_sources|{g_}"]))
put("VforcedHelmMid", f2(me["forced_sources|helm7080"])); put("VforcedHelmTopCi", ci(*mc["forced_sources|helm80"]))
put("VallMissN", f0(me["allmiss12_n"])); put("VallMissShare", f0(100 * me["allmiss12_covshare"])); put("VallMissShareCi", ci(100 * mc["allmiss12_covshare"][0], 100 * mc["allmiss12_covshare"][1], 0))
put("VnineMissN", f0(me["allmiss9_n"])); put("VnineMissShare", f0(100 * me["allmiss9_covshare"]))
put("VaccOrigLo", f1(MM["frontier_acc_orig"][0])); put("VaccOrigHi", f1(MM["frontier_acc_orig"][1])); put("VaccSrcLo", f1(MM["frontier_acc_sources"][0])); put("VaccSrcHi", f1(MM["frontier_acc_sources"][1]))
# ---------------------------------------------------------------- swap
put("VnStud", SW["n_students"] + L8["n_students"]); put("VnStudL", L8["n_students"]); assert W3["n_students"] == SW["n_students"] + L8["n_students"]; put("VnStudT", SW["by_base"]["T"]); put("VnStudO", SW["by_base"]["O"]); put("VnStudS", SW["by_base"]["S"]); assert SW["n_pairs"] == W3["n_pairs"] == 2993
for b in ("T", "O"):
    est_ci(f"Vown{b}", we[f"{b}|own"], wc[f"{b}|own"]); est_ci(f"Vother{b}", we[f"{b}|other"], wc[f"{b}|other"]); est_ci(f"Vplac{b}", we[f"{b}|placebo"], wc[f"{b}|placebo"])
    est_ci(f"Vgap{b}", we[f"{b}|gap_placebo"], wc[f"{b}|gap_placebo"], signed=True); put(f"Vgap{b}J", ci(wt[f"{b}|gap_placebo"][0], wt[f"{b}|gap_placebo"][1])); assert we[f"{b}|n own>placebo"] == 12 and wt[f"{b}|gap_placebo"][2] == 12
    est_ci(f"VgapOther{b}", we[f"{b}|gap_other"], wc[f"{b}|gap_other"], signed=True); put(f"VgapOther{b}J", ci(wt[f"{b}|gap_other"][0], wt[f"{b}|gap_other"][1]))
    for kd in ("API", "open"):
        K = kd.capitalize() if kd == "open" else "Api"
        put(f"Vown{b}{K}", f2(we[f"{b}|own|{kd}"])); put(f"Vother{b}{K}", f2(we[f"{b}|other|{kd}"])); put(f"Vplac{b}{K}", f2(we[f"{b}|placebo|{kd}"])); put(f"Vgap{b}{K}", sg(we[f"{b}|own|{kd}"] - we[f"{b}|placebo|{kd}"]))
    est_ci(f"VapiAll{b}", we[f"{b}|gap_other|API"], wc[f"{b}|gap_other|API"], 3, True); est_ci(f"VapiCons{b}", we[f"{b}|cons_gap_stored|API"], wc[f"{b}|cons_gap_stored|API"], 3, True)
    put(f"Vslope{b}", f2(we[f"{b}|pairs|slope"])); put(f"Vicpt{b}", f2(we[f"{b}|pairs|intercept"])); put(f"VpairR{b}", f2(we[f"{b}|pairs|r"])); put(f"Vabove{b}", f0(we[f"{b}|pairs|n above"])); put(f"VpairStud{b}", f2(we[f"{b}|pairs|students"]))
    put(f"VagOwn{b}", f0(se[f"{b}|agree_own"])); put(f"VagOther{b}", f0(se[f"{b}|agree_other"])); put(f"VagPlac{b}", f0(se[f"{b}|agree_placebo"])); assert se[f"{b}|agree_own_gt_placebo"] == 12 and se[f"{b}|agree_own_gt_other"] == 12
    put(f"VagOwn{b}D", f1(se[f"{b}|agree_own"])); put(f"VagOther{b}D", f1(se[f"{b}|agree_other"])); put(f"VagPlac{b}D", f1(se[f"{b}|agree_placebo"])); est_ci(f"VagGap{b}", se[f"{b}|agree_own_minus_placebo"], sc[f"{b}|agree_own_minus_placebo"], 1, True)
    put(f"Vfirst{b}", WORD[int(se[f"{b}|first_own"])]); put(f"Vfirst{b}Cap", WORD[int(se[f"{b}|first_own"])].capitalize()); put(f"Vsecond{b}", WORD[int(se[f"{b}|second_own"])]); put(f"Vthird{b}", WORD[12 - int(se[f"{b}|first_own"]) - int(se[f"{b}|second_own"])])
    put(f"VrankH{b}", f1(se[f"{b}|rank_H_by_judge"])); put(f"VrankHmin{b}", f0(se[f"{b}|rank_H_by_judge_min"])); put(f"VrankHmax{b}", f0(se[f"{b}|rank_H_by_judge_max"])); put(f"VrankOwn{b}", f1(se[f"{b}|rank_own_by_own"])); put(f"VrankOwnH{b}", f1(se[f"{b}|rank_own_by_human"])); assert se[f"{b}|rank_H_by_human"] == 1
    est_ci(f"Vgain{b}", se[f"{b}|gain"], sc[f"{b}|gain"], 1, True); put(f"Vgain{b}J", ci(st[f"{b}|gain"][0], st[f"{b}|gain"][1], 1)); put(f"Vgain{b}Plain", f1(se[f"{b}|gain"])); put(f"VgainLo{b}", f1(se[f"{b}|gain_min"])); put(f"VgainHi{b}", f1(se[f"{b}|gain_max"]))
    put(f"VgainApi{b}", f1(se[f"{b}|gain|API"])); put(f"VgainOpen{b}", f1(se[f"{b}|gain|open"])); put(f"VgainPart{b}", f1(se[f"{b}|gain_partner"])); put(f"VgainKind{b}", f1(se[f"{b}|gain_samekind"])); put(f"VgainOtherKind{b}", f1(abs(se[f"{b}|gain_otherkind"]))); assert se[f"{b}|gain_otherkind"] < 0
    put(f"VaccH{b}", f1(se[f"{b}|acc_H"])); put(f"VaccLo{b}", f1(se[f"{b}|acc_min"])); put(f"VaccHi{b}", f1(se[f"{b}|acc_max"])); put(f"VneffS{b}", f1(se[f"{b}|neff_students"])); put(f"VneffS{b}Ci", ci(*sc[f"{b}|neff_students"], 1))
    put(f"VfollowCons{b}", f0(se[f"{b}|follow_cons"])); put(f"VfollowInc{b}", f0(se[f"{b}|follow_inc"])); put(f"VtiltLo{b}", f0(se[f"{b}|tilt_lo"])); put(f"VtiltHi{b}", f0(se[f"{b}|tilt_hi"])); put(f"VruleLo{b}", f0(se[f"{b}|rule_lo"])); put(f"VruleHi{b}", f0(se[f"{b}|rule_hi"]))
    put(f"VplAg{b}", f0(se[f"{b}|plac_label_agree"])); put(f"VplStAg{b}", f0(se[f"{b}|plac_student_agree"])); put(f"VplPhi{b}", f2(se[f"{b}|plac_label_phi"])); put(f"VplStPhi{b}", f2(se[f"{b}|plac_student_phi"])); assert se[f"{b}|plac_agree_higher"] == 66
put("VownS", f2(we["S|own"])); put("VotherS", f2(we["S|other"])); put("VagOwnS", f0(se["S|agree_own"])); put("VagOtherS", f0(se["S|agree_other"])); est_ci("VgapOtherS", we["S|gap_other"], wc["S|gap_other"], signed=True); est_ci("VapiConsS", we["S|cons_gap_stored|API"], wc["S|cons_gap_stored|API"], 3, True); est_ci("VapiAllS", we["S|gap_other|API"], wc["S|gap_other|API"], 3, True)
put("VslopeS", f2(we["S|pairs|slope"])); put("VicptS", f2(we["S|pairs|intercept"])); put("VpairRS", f2(we["S|pairs|r"])); put("VaboveS", f0(we["S|pairs|n above"])); put("VpairStudS", f2(we["S|pairs|students"])); put("VneffSS", f1(se["S|neff_students"]))
put("VpairTeach", f2(we["T|pairs|teachers"])); put("VneffJ", f1(se["neff_judges"])); put("VneffJCi", ci(*sc["neff_judges"], 1)); put("VaccRule", f1(se["acc_length_rule"]))
est_ci("VapiB", we["T|gap_other_b|API"], wc["T|gap_other_b|API"], 3, True); est_ci("VapiConsB", we["T|cons_gap_b|API"], wc["T|cons_gap_b|API"], 3, True)
fl = SW["flip_all"]; put("VflipLo", f0(min(v["flip"] for v in fl.values()))); put("VflipHi", f0(max(v["flip"] for v in fl.values())))
for x, nm in (("C", "Haiku"), ("CS", "Sonnet"), ("MF", "Flash"), ("ML", "Lite"), ("OM", "Mini"), ("ON", "Nano")): put("Vflip" + nm, f0(fl[x]["flip"]))
# the 8B students (six judges)
J8 = L8["judges"]; assert len(J8) == 6 and we["L8|n own>placebo"] == 6 and wt["L8|gap_placebo"][2] == 6
est_ci("VownL", we["L8|own"], wc["L8|own"]); est_ci("VotherL", we["L8|other"], wc["L8|other"]); est_ci("VplacL", we["L8|placebo"], wc["L8|placebo"]); est_ci("VgapL", we["L8|gap_placebo"], wc["L8|gap_placebo"], signed=True); put("VgapLJ", ci(*wt["L8|gap_placebo"][:2]))
est_ci("VgapOtherL", we["L8|gap_other"], wc["L8|gap_other"], signed=True); put("VgapOtherLJ", ci(*wt["L8|gap_other"][:2]))
put("VownLApi", f2(we["L8|own|API"])); put("VotherLApi", f2(we["L8|other|API"])); put("VownLOpen", f2(we["L8|own|open"])); put("VotherLOpen", f2(we["L8|other|open"])); put("VplacLApi", f2(we["L8|placebo|API"])); put("VplacLOpen", f2(we["L8|placebo|open"]))
est_ci("VapiAllL", we["L8|gap_other|API"], wc["L8|gap_other|API"], 3, True); est_ci("VapiConsL", we["L8|cons_gap_stored|API"], wc["L8|cons_gap_stored|API"], 3, True); put("VapiAllLR", sg(we["L8|gap_other|API"])); put("VapiAllLRCi", ci(*wc["L8|gap_other|API"]))
put("VslopeL", f2(we["L8|pairs|slope"])); put("VicptL", f2(we["L8|pairs|intercept"])); put("VpairRL", f2(we["L8|pairs|r"])); put("VaboveL", f0(we["L8|pairs|n above"])); put("VpairNL", f0(we["L8|pairs|n"])); put("VpairStudL", f2(we["L8|pairs|students"])); put("VpairTeachL", f2(we["L8|pairs|teachers"]))
for b_, nm_ in (("S", "S"), ("T", "T"), ("O", "O"), ("L8", "L")): put("VownSix" + nm_, f2(le[f"own6|{b_}"]))
assert abs(le["own6|L8"] - we["L8|own"]) < 1e-9 and le["n_8b_above_1p7b"] == 6 and le["n_8b_above_olmo"] == 6 and le["n_1p7b_above_360m"] == 6
est_ci("VsizeGain", le["own6_8b_minus_1p7b"], lc["own6_8b_minus_1p7b"], signed=True)
put("VagOwnL", f0(le["agree_own"])); put("VagPlacL", f0(le["agree_placebo"])); put("VagOtherL", f0(le["agree_other"])); assert le["agree_own_gt_placebo"] == 6 and le["agree_own_gt_other"] == 6
put("VfirstL", WORD[int(le["first_own"])]); put("VfirstLLo", f0(lc["first_own"][0])); put("VfirstLHi", f0(lc["first_own"][1])); put("VrankHL", f1(le["rank_H_by_judge"])); assert le["rank_H_by_human"] == 1
est_ci("VgainL", le["gain"], lc["gain"], 1, True); put("VgainLPlain", f1(le["gain"])); put("VgainLoL", f1(le["gain_min"])); put("VgainHiL", f1(le["gain_max"])); put("VgainApiL", f1(le["gain|API"])); put("VgainOpenL", f1(le["gain|open"]))
put("VaccHL", f1(le["acc_H"])); put("VaccLoL", f1(le["acc_min"])); put("VaccHiL", f1(le["acc_max"])); put("VfollowConsL", f0(le["follow_cons"])); put("VfollowIncL", f0(le["follow_inc"]))
rbj = [L8["rb2"][x] for x in J8]; rbz = [L8["rb2"]["z" + x] for x in J8]; put("VrbLJudgeLo", f0(min(rbj))); put("VrbLJudgeHi", f0(max(rbj))); put("VrbLPlaceboLo", f0(min(rbz))); put("VrbLPlaceboHi", f0(max(rbz))); put("VgpuL", f0(L8["train_hours"]))
put("VttLabTL", f2(M2["SD|L8-T"]["est"])); put("VttNoneTL", f2(M2["DD|L8-T"]["est"])); put("VttBaseL", f2(M2["DS|L8"]["est"]))
for nm, k in (("VttLabelAcrossL", "label across T,L8"), ("VttBaseOtherL", "base effect other labels T,L8")): put(nm, sg(M2[k]["est"])); put(nm + "Ci", ci(*M2[k]["judges"]))
# compute, from the records of the cloud provider's operation log
rec1 = open((_R + "/work/records/2026-11-23/fixpass_confidence.md")).read(); rec2 = open((_R + "/work/records/2026-11-24/wave3_addenda.md")).read()
g1 = float(re.search(r"First swap experiment.*?\): ([\d.]+) GPU-hours", rec1).group(1)); g2 = float(re.search(r"Second swap experiment.*?\): ([\d.]+) GPU-hours", rec1).group(1)); m3_ = re.search(r"([\d.]+) L4-hours and ([\d.]+) A100-hours", rec2); g3, ga = float(m3_.group(1)), float(m3_.group(2))
put("VgpuFirst", f1(g1)); put("VgpuMainA", f1(g2)); put("VgpuMainB", f1(g3)); put("VgpuAhundred", f1(ga)); put("VgpuLfour", f1(g1 + g2 + g3)); put("VgpuMain", f1(g2 + g3))
# the student side by base (six judges with students on all four bases), ordered by the students' accuracy
TR = json.load(open(f"{A}/v7_trend.json")); te, tc = TR["est"], TR["ci"]; assert TR["judges6"] == J8
for b_, nm_ in (("S", "S"), ("T", "T"), ("O", "O"), ("L8", "L")):
    put("VtrAcc" + nm_, f0(te[f"acc|{b_}|six"])); put("VtrAccD" + nm_, f1(te[f"acc|{b_}|six"])); put("VtrShare" + nm_, f0(te[f"share|{b_}|six"])); put("VtrShareCi" + nm_, ci(*tc[f"share|{b_}|six"], 0)); put("VtrAgree" + nm_, f0(te[f"agree|{b_}|six"])); put("VtrGain" + nm_, f1(te[f"gain|{b_}|six"]))
    put("VtrOwnCi" + nm_, ci(*tc[f"own|{b_}|six"])); assert abs(te[f"own|{b_}|six"] - le[f"own6|{b_}"]) < 1e-9
    if f"zshare|{b_}|six" in te: put("VtrZshare" + nm_, f0(te[f"zshare|{b_}|six"])); put("VtrPlac" + nm_, f2(te[f"plac|{b_}|six"])); put("VtrGap" + nm_, sg(te[f"gap|{b_}|six"])); put("VtrGapCi" + nm_, ci(*tc[f"gap|{b_}|six"]))
assert te["acc|S|six"] < te["acc|T|six"] < te["acc|O|six"] < te["acc|L8|six"] and te["own|S|six"] < te["own|T|six"] < te["own|O|six"] < te["own|L8|six"] and te["share|S|six"] < te["share|T|six"] < te["share|O|six"] < te["share|L8|six"]
assert te["n_own|T>L8"] == 6 and te["n_own|O>L8"] == 6 and te["n_own|S>T"] == 6 and te["n_share|T>L8"] == 6 and te["n_share|O>L8"] == 6 and te["n_agree|T>L8"] == 6 and te["n_acc|T>L8"] == 6
assert sum(we[f"T|own|{x}"] > we[f"S|own|{x}"] for x in J) == 12
for b_, nm_ in (("T", "T"), ("O", "O"), ("L8", "L")):
    put("VtrHshare" + nm_, f0(te[f"hshare|{b_}|six"])); put("VtrHown" + nm_, f2(te[f"hown|{b_}|six"])); put("VtrHacc" + nm_, f0(te[f"hacc|{b_}|six"])); put("VtrMz" + nm_, f0(te[f"mz|{b_}|six"])); put("VtrMh" + nm_, f0(te[f"mh|{b_}|six"])); put("VtrCh" + nm_, sg(te[f"ch|{b_}|six"])); put("VtrZacc" + nm_, f0(te[f"zacc|{b_}|six"]))
est_ci("VtrDmz", te["d_mz|T>L8"], tc["d_mz|T>L8"], 1, True); est_ci("VtrDmh", te["d_mh|T>L8"], tc["d_mh|T>L8"], 1, True); est_ci("VtrDch", te["d_ch|T>L8"], tc["d_ch|T>L8"], signed=True); put("VtrNmz", WORD[int(te["n_mz|T>L8"])]); put("VtrNmh", WORD[int(te["n_mh|T>L8"])]); put("VtrNch", WORD[int(te["n_ch|T>L8"])])
assert tc["d_mz|T>L8"][0] > 0 and tc["d_mh|T>L8"][0] > 0 and tc["d_ch|T>L8"][0] > 0 and tc["d_gap|T>L8"][0] > 0
put("VtrHshareLo", f0(min(te[f"hshare|{b_}|six"] for b_ in ("T", "O")))); put("VtrHshareHi", f0(max(te[f"hshare|{b_}|six"] for b_ in ("T", "O"))))
put("VtrTerr", f0(te["terr|six"])); est_ci("VtrDshare", te["d_share|T>L8"], tc["d_share|T>L8"], 1, True); est_ci("VtrDgain", te["d_gain|T>L8"], tc["d_gain|T>L8"], 1, True); put("VtrNgain", WORD[int(te["n_gain|T>L8"])]); est_ci("VtrDgap", te["d_gap|T>L8"], tc["d_gap|T>L8"], signed=True); put("VtrNgap", WORD[int(te["n_gap|T>L8"])])
est_ci("VtrDacc", te["d_acc|T>L8"], tc["d_acc|T>L8"], 1, True); est_ci("VtrDownSL", te["d_own|S>L8"], tc["d_own|S>L8"], signed=True); put("VtrZshareLo", f0(min(te[f"zshare|{b_}|six"] for b_ in ("T", "O", "L8")))); put("VtrZshareHi", f0(max(te[f"zshare|{b_}|six"] for b_ in ("T", "O", "L8"))))
# two teachers: 2 x 2 (labels, base)
put("VttBoth", f2(M2["SS|T"]["est"])); put("VttBaseT", f2(M2["DS|T"]["est"])); put("VttBaseO", f2(M2["DS|O"]["est"])); put("VttBaseS", f2(M2["DS|S"]["est"])); put("VttLabTO", f2(M2["SD|O-T"]["est"])); put("VttNoneTO", f2(M2["DD|O-T"]["est"])); put("VttLabTS", f2(M2["SD|S-T"]["est"])); put("VttNoneTS", f2(M2["DD|S-T"]["est"]))
put("VttLabOS", f2(M2["SD|O-S"]["est"])); put("VttNoneOS", f2(M2["DD|O-S"]["est"]))
for nm, k in (("VttLabelAcross", "label across T,O"), ("VttLabelWithin", "label within T"), ("VttBaseOther", "base effect other labels T,O"), ("VttBaseSame", "base effect same labels T,O"), ("VttLabelAcrossS", "label across T,S"), ("VttBaseOtherS", "base effect other labels T,S"), ("VttBaseSameS", "base effect same labels T,S"), ("VttInter", "interaction T,O")):
    put(nm, sg(M2[k]["est"])); put(nm + "Ci", ci(*M2[k]["judges"])); put(nm + "CiPairs", ci(*M2[k]["pairs"]))
# variance components
put("VvcUnits", VC["n_units"]); put("VvcStud", VC["n_students"]); put("VvcN", th(VC["n_moments"])); put("VvcPar", int(VC["params"]["n_params"])); put("VvcJJ", f3(VC["fit"]["JJ"]["mean_abs"])); put("VvcSJ", f3(VC["fit"]["SJ"]["mean_abs"])); put("VvcSS", f3(VC["fit"]["SS"]["mean_abs"]))
put("VvcNJJ", VC["fit"]["JJ"]["n"]); put("VvcNSJ", VC["fit"]["SJ"]["n"]); put("VvcNSS", th(VC["fit"]["SS"]["n"])); put("VvcMin", neg(min(VC["spread"][k]["min"] for k in VC["spread"]), 2)); put("VvcMax", f2(max(VC["spread"][k]["max"] for k in VC["spread"])))
put("VvcCellLo", f2(min(VC["spread"][k]["mad_cells"] for k in VC["spread"]))); put("VvcCellHi", f2(max(VC["spread"][k]["mad_cells"] for k in VC["spread"]))); put("VvcMaxRes", f2(max(VC["fit"][k]["max_abs"] for k in VC["fit"])))
for k in ("JJ", "SJ", "SS"): put("VvcSd" + k, f2(VC["spread"][k]["sd"])); put("VvcCell" + k, f3(VC["spread"][k]["mad_cells"])); put("VvcRmse" + k, f3(VC["fit"][k]["rmse"])); put("VvcMaxAbs" + k, f2(VC["fit"][k]["max_abs"])); put("VvcCells" + k, VC["spread"][k]["cells"])
put("VvcGamma", f2(VC["params"]["gamma"])); put("VvcBetaT", f2(VC["params"]["beta"]["T"])); put("VvcBetaO", f2(VC["params"]["beta"]["O"])); put("VvcBetaS", f2(VC["params"]["beta"]["S"]))
# compute: logged training time of the students of the main experiment
import glob, os
mins = {}
for f in glob.glob((_R + "/work/mark2/out2/*.json")):
    b = os.path.basename(f).split("_")[0]
    if b in ("T", "O", "S"): mins[b] = mins.get(b, 0) + (json.load(open(f)).get("minutes") or 0)
put("VgpuTrain", f0(sum(mins.values()) / 60)); put("VgpuT", f0(mins["T"] / 60)); put("VgpuO", f0(mins["O"] / 60)); put("VgpuS", f0(mins["S"] / 60))
for b in ("T", "O"): put(f"Vfirst{b}Lo", f0(sc[f"{b}|first_own"][0])); put(f"Vfirst{b}Hi", f0(sc[f"{b}|first_own"][1]))
rb = {}
for f in glob.glob((_R + "/work/mark2/out2/*.json")):
    b, l, s_ = os.path.basename(f)[:-5].rsplit("_", 2)
    if b in ("T", "O") and (l in J or (l.startswith("z") and not l.endswith("b"))): rb.setdefault((b, "judge" if l in J else "placebo"), []).append(100 * json.load(open(f))["rb2_acc"])
for (b, k), v in rb.items(): put(f"Vrb{b}{k.capitalize()}Lo", f0(min(v))); put(f"Vrb{b}{k.capitalize()}Hi", f0(max(v)))
sd = [we[f"T|placebo_sd|{x}"] for x in J]; put("VplacSdMean", f2(sum(sd) / len(sd))); put("VplacSdMax", f2(max(sd)))
put("VcovSrcD", f1(100 * me["covshare_sources|frontier"])); put("VcovSrcDCi", ci(100 * mc["covshare_sources|frontier"][0], 100 * mc["covshare_sources|frontier"][1], 1)); put("VcovSrcHelmD", f1(100 * me["covshare_sources|helm80"])); put("VcovSrcHelmDCi", ci(100 * mc["covshare_sources|helm80"][0], 100 * mc["covshare_sources|helm80"][1], 1))
put("VsrcModelsPct", f0(100 * mn["src_models_right"] / mn["disputed"])); put("VetaRedux", f2(me["eta_redux"])); put("VnanoAll", f2(we["T|own|ON"])); put("VnanoCons", f2(we["T|cons_own_stored|ON"])); put("VphiReduxHelmTop", f2(me["phi_redux|helm80"]))
put("VerrFlawedRedux", f0(me["errflawed_redux"])); put("VerrSoundRedux", f1(me["errsound_redux"])); put("VforcedReduxHelmTop", f2(me["forced_redux|helm80"]))
mac_out = dict(mac)
OLD = dict(re.findall(r"\\newcommand\{\\(\w+)\}\{(.*)\}", open((_R + "/paper/nums_r.tex")).read()))
mac["cNeffElevenOrigX"] = OLD["cNeffElevenOrig"]; mac["cNeffElevenCleanX"] = OLD["cNeffElevenClean"]
open(f"{SRC}/nums_v6.tex", "w").write("% generated by gen_v6.py from the analysis outputs; do not edit\n" + "".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in mac_out.items()))
print(f"wrote nums_v6.tex ({len(mac_out)} macros)")
# ---------------------------------------------------------------- Table 2 of the main text: the twelve judges on two bases
rows = []
for x in J:
    rows.append(f"{NAME[x].replace('Flash-Lite', 'Fl.-Lite')} & {we[f'T|own|{x}']:.2f} & {we[f'T|placebo|{x}']:.2f} & {we[f'O|own|{x}']:.2f} & {we[f'O|placebo|{x}']:.2f} & {int(se[f'T|rank_by_human|{x}'])} & {int(se[f'T|rank_by_own|{x}'])} & {int(se[f'O|rank_by_human|{x}'])} & {int(se[f'O|rank_by_own|{x}'])} \\\\")
    if x == "ON": rows.append("\\addlinespace[2pt]")
mean = f"Mean & {we['T|own']:.2f} & {we['T|placebo']:.2f} & {we['O|own']:.2f} & {we['O|placebo']:.2f} & {se['T|rank_own_by_human']:.1f} & {se['T|rank_own_by_own']:.1f} & {se['O|rank_own_by_human']:.1f} & {se['O|rank_own_by_own']:.1f} \\\\"
open(f"{SRC}/tab_judges6.tex", "w").write("\\begin{tabular}{@{}l@{\\hskip 3pt}c@{\\hskip 2.5pt}c@{\\hskip 5pt}c@{\\hskip 2.5pt}c@{\\hskip 6pt}c@{\\hskip 3pt}c@{\\hskip 5pt}c@{\\hskip 3pt}c@{}}\n\\toprule\n & \\multicolumn{4}{c}{Error correlation} & \\multicolumn{4}{c}{Rank} \\\\\n\\cmidrule(lr){2-5}\\cmidrule(l){6-9}\n"
    " & \\multicolumn{2}{c}{SmolLM2} & \\multicolumn{2}{c}{OLMo-2} & \\multicolumn{2}{c}{Smol.} & \\multicolumn{2}{c}{OLMo} \\\\\nJudge & stud. & plac. & stud. & plac. & H & J & H & J \\\\\n\\midrule\n" + "\n".join(rows) + "\n\\midrule\n" + mean + "\n\\bottomrule\n\\end{tabular}\n")
# ---------------------------------------------------------------- appendix: bases, API order, two teachers
def row3(label, k, d=2, signed=False):
    out = [label]
    for b in ("T", "O", "S"):
        kk = f"{b}|{k}"; v = we.get(kk, float("nan"))
        out.append("--" if v != v else ((sg(v, d) if signed else f"{v:.{d}f}") + " " + ci(wc[kk][0], wc[kk][1], d)))
    return " & ".join(out) + " \\\\"
L = ["\\begin{tabular}{@{}lccc@{}}", "\\toprule", " & SmolLM2-1.7B & OLMo-2-1B & SmolLM2-360M \\\\", f"Students (of the judges; of placebos; of the human vote) & 36; 36; 3 & 12; 12; 1 & 12; --; -- \\\\", "\\midrule",
     row3("Student and its teacher", "own"), row3("\\quad API judges", "own|API"), row3("\\quad open-weight judges", "own|open"), row3("Student and a judge of another series", "other"), row3("\\quad API judges", "other|API"), row3("\\quad open-weight judges", "other|open"),
     row3("Placebo's student and the teacher", "placebo"), row3("\\quad API judges", "placebo|API"), row3("\\quad open-weight judges", "placebo|open"), "\\addlinespace[2pt]", row3("Student minus placebo's student", "gap_placebo", 2, True)]
L.append("\\quad across the twelve judges ($t$) & " + " & ".join((ci(wt[f"{b}|gap_placebo"][0], wt[f"{b}|gap_placebo"][1]) if f"{b}|gap_placebo" in wt else "--") for b in ("T", "O", "S")) + " \\\\")
L.append("\\quad judges with student above placebo's & " + " & ".join((f"{int(we[f'{b}|n own>placebo'])} of {int(we[f'{b}|n with both'])}" if we[f"{b}|n with both"] else "--") for b in ("T", "O", "S")) + " \\\\")
L.append(row3("Student minus another judge", "gap_other", 2, True)); L.append("\\quad across the twelve judges ($t$) & " + " & ".join(ci(wt[f"{b}|gap_other"][0], wt[f"{b}|gap_other"][1]) for b in ("T", "O", "S")) + " \\\\")
L.append("\\addlinespace[2pt]"); L.append("Agreement with the teacher (\\%) & " + " & ".join(f"{se[f'{b}|agree_own']:.1f}" for b in ("T", "O", "S")) + " \\\\"); L.append("\\quad with a judge of another series & " + " & ".join(f"{se[f'{b}|agree_other']:.1f}" for b in ("T", "O", "S")) + " \\\\")
L.append("\\quad placebo's student with the teacher & " + " & ".join((f"{se[k]:.1f}" if k in se else "--") for k in (f"{b}|agree_placebo" for b in ("T", "O", "S"))) + " \\\\")
L.append("\\addlinespace[2pt]"); L.append("Two students against their two teachers: slope & " + " & ".join(f"{we[f'{b}|pairs|slope']:.2f} {ci(*wc[f'{b}|pairs|slope'])}" for b in ("T", "O", "S")) + " \\\\")
L.append("\\quad intercept & " + " & ".join(f"{we[f'{b}|pairs|intercept']:.2f} {ci(*wc[f'{b}|pairs|intercept'])}" for b in ("T", "O", "S")) + " \\\\"); L.append("\\quad correlation over the 66 pairs & " + " & ".join(f"{we[f'{b}|pairs|r']:.2f}" for b in ("T", "O", "S")) + " \\\\")
L.append("\\quad mean of the students (teachers: " + f"{we['T|pairs|teachers']:.2f}" + ") & " + " & ".join(f"{we[f'{b}|pairs|students']:.2f}" for b in ("T", "O", "S")) + " \\\\"); L.append("\\quad pairs with students above teachers & " + " & ".join(f"{int(we[f'{b}|pairs|n above'])} of 66" for b in ("T", "O", "S")) + " \\\\")
L.append("Effective number, one student of each judge & " + " & ".join(f"{se[f'{b}|neff_students']:.1f}" for b in ("T", "O", "S")) + " \\\\")
L += ["\\bottomrule", "\\end{tabular}"]; open(f"{SRC}/tab_w3bases.tex", "w").write("\n".join(L) + "\n")
L = ["\\begin{tabular}{@{}lccccccc@{}}", "\\toprule", " & Order flips & \\multicolumn{2}{c}{All test pairs} & \\multicolumn{2}{c}{Order-consistent pairs} & \\multicolumn{2}{c}{Students side with the label (\\%)} \\\\", "\\cmidrule(lr){3-4}\\cmidrule(lr){5-6}\\cmidrule(l){7-8}",
     "Judge & (\\%) & own & another judge & own & another judge & orders agree & orders disagree \\\\", "\\midrule"]
for x in ("C", "CS", "MF", "ML", "OM", "ON"):
    L.append(f"{NAME[x]} & {fl[x]['flip']:.0f} & {we[f'T|own|{x}']:.2f} & {we[f'T|other|{x}']:.2f} & {we[f'T|cons_own_stored|{x}']:.2f} & {we[f'T|cons_other_stored|{x}']:.2f} & {se[f'T|follow_cons|{x}']:.0f} & {se[f'T|follow_inc|{x}']:.0f} \\\\")
L += ["\\midrule", f"Mean, SmolLM2-1.7B & & {we['T|own|API']:.2f} & {we['T|other|API']:.2f} & \\multicolumn{{2}}{{c}}{{margin {sg(we['T|cons_gap_stored|API'], 3)} {ci(*wc['T|cons_gap_stored|API'], 3)}}} & {se['T|follow_cons']:.0f} & {se['T|follow_inc']:.0f} \\\\",
      f"Mean, OLMo-2-1B & & {we['O|own|API']:.2f} & {we['O|other|API']:.2f} & \\multicolumn{{2}}{{c}}{{margin {sg(we['O|cons_gap_stored|API'], 3)} {ci(*wc['O|cons_gap_stored|API'], 3)}}} & {se['O|follow_cons']:.0f} & {se['O|follow_inc']:.0f} \\\\",
      f"Mean, SmolLM2-360M & & {we['S|own|API']:.2f} & {we['S|other|API']:.2f} & \\multicolumn{{2}}{{c}}{{margin {sg(we['S|cons_gap_stored|API'], 3)} {ci(*wc['S|cons_gap_stored|API'], 3)}}} & {se['S|follow_cons']:.0f} & {se['S|follow_inc']:.0f} \\\\", "\\bottomrule", "\\end{tabular}"]
open(f"{SRC}/tab_w3api.tex", "w").write("\n".join(L) + "\n")
c2 = lambda k: f"{M2[k]['est']:.2f} {ci(*M2[k]['judges'])}"
L = ["\\begin{tabular}{@{}lccc@{}}", "\\toprule", "Two students that share & \\makecell{SmolLM2-1.7B and\\\\OLMo-2-1B} & \\makecell{SmolLM2-1.7B and\\\\SmolLM2-360M} & \\makecell{OLMo-2-1B and\\\\SmolLM2-360M} \\\\", "\\midrule",
     f"neither labels nor base & {c2('DD|O-T')} & {c2('DD|S-T')} & {c2('DD|O-S')} \\\\", f"their labels & {c2('SD|O-T')} & {c2('SD|S-T')} & {c2('SD|O-S')} \\\\",
     f"their base (on the first; on the second) & {M2['DS|T']['est']:.2f}; {M2['DS|O']['est']:.2f} & {M2['DS|T']['est']:.2f}; {M2['DS|S']['est']:.2f} & {M2['DS|O']['est']:.2f}; {M2['DS|S']['est']:.2f} \\\\",
     f"both (seeds on SmolLM2-1.7B) & \\multicolumn{{3}}{{c}}{{{c2('SS|T')}}} \\\\", "\\midrule",
     f"Labels, across bases & {sg(M2['label across T,O']['est'])} {ci(*M2['label across T,O']['judges'])} & {sg(M2['label across T,S']['est'])} {ci(*M2['label across T,S']['judges'])} & \\\\",
     f"Labels, within SmolLM2-1.7B & \\multicolumn{{3}}{{c}}{{{sg(M2['label within T']['est'])} {ci(*M2['label within T']['judges'])}}} \\\\",
     f"Base, other labels & {sg(M2['base effect other labels T,O']['est'])} {ci(*M2['base effect other labels T,O']['judges'])} & {sg(M2['base effect other labels T,S']['est'])} {ci(*M2['base effect other labels T,S']['judges'])} & \\\\",
     f"Base, same labels & {sg(M2['base effect same labels T,O']['est'])} {ci(*M2['base effect same labels T,O']['judges'])} & {sg(M2['base effect same labels T,S']['est'])} {ci(*M2['base effect same labels T,S']['judges'])} & \\\\",
     f"Labels and base together, beyond their sum & {sg(M2['interaction T,O']['est'])} {ci(*M2['interaction T,O']['judges'])} & {sg(M2['interaction T,S']['est'])} {ci(*M2['interaction T,S']['judges'])} & \\\\", "\\bottomrule", "\\end{tabular}"]
open(f"{SRC}/tab_w3two.tex", "w").write("\n".join(L) + "\n")
# ---------------------------------------------------------------- appendix: MMLU tables with the source-settled keys
p = lambda k, d=1: f"{100 * me[k]:.{d}f} [{100 * mc[k][0]:.{d}f}, {100 * mc[k][1]:.{d}f}]"
L = ["\\begin{tabular}{@{}lccccccc@{}}", "\\toprule", " & & Joint & Same & \\multicolumn{3}{c}{Key wrong (\\%)} & Key's share of \\\\", "\\cmidrule(lr){5-7}", "Two models & Pairs & misses & answer (\\%) & MMLU-Redux & + crowd & + sources & covariance (\\%) \\\\", "\\midrule"]
for g, nm in (("helm70", "HELM, both below 70\\%"), ("helm7080", "HELM, both 70--80\\%"), ("helm80", "HELM, both at least 80\\%"), ("frontier", "Frontier")):
    L.append(f"{nm} & {MM['pairs'][g]} & {th(round(me[f'both|{g}']))} & {100 * me[f'same_share|{g}']:.0f} & {p(f'keywrong_redux|{g}')} & {100 * me[f'keywrong_crowd|{g}']:.1f} & {p(f'keywrong_sources|{g}')} & {p(f'covshare_sources|{g}')} \\\\")
L += ["\\bottomrule", "\\end{tabular}"]; open(f"{SRC}/tab_whose6.tex", "w").write("\n".join(L) + "\n")
L = ["\\begin{tabular}{@{}lcccccc@{}}", "\\toprule", "$k$ & 2 & 4 & 6 & 8 & 10 & 12 \\\\", "\\midrule", "Questions & " + " & ".join(f"{me[f'unan{k}_n']:.0f}" for k in (2, 4, 6, 8, 10, 12)) + " \\\\",
     "Key wrong (\\%) & " + " & ".join(f"{100 * me[f'unan{k}']:.0f} [{100 * mc[f'unan{k}'][0]:.0f}, {100 * mc[f'unan{k}'][1]:.0f}]" if k < 12 else f"{100 * me[f'unan{k}']:.0f}" for k in (2, 4, 6, 8, 10, 12)) + " \\\\", "\\bottomrule", "\\end{tabular}"]
open(f"{SRC}/tab_unan6.tex", "w").write("\n".join(L) + "\n")
UNI = {"\u03b2": "$\\beta$", "\u014d": "\\=o", "\u2013": "--", "\u2014": "---", "\u2019": "'", "\u2018": "`", "\u201c": "``", "\u201d": "''", "\u00e9": "\\'e", "\u2026": "\\ldots{}", "\u00d7": "$\\times$"}
def uni(s):
    for a_, b_ in UNI.items(): s = s.replace(a_, b_)
    assert all(ord(c) < 128 for c in s), [c for c in s if ord(c) > 127]; return s
def tex(s): return uni(tex0(s))
def tex0(s): return s.replace("\\", "\\textbackslash ").replace("&", "\\&").replace("%", "\\%").replace("_", "\\_").replace("#", "\\#").replace("$", "\\$").replace("^", "\\^{}").replace("~", "\\~{}").replace("'", "'").replace('"', "''")
crowd = {d["n"]: d["crowd"] for d in MM["disputed"]}; L = []
for r in S1["rows"]:
    v = {"models": "key wrong; the models' option is right", "flawed": "key wrong; no option is fully right", "open": "open"}[r["verdict"]]
    basis = {"source": "", "proof": " (by derivation)", "logic": " (the key's option contradicts itself)"}.get(r.get("basis") or "", "")
    url = r.get("url") or ""; srcc = ("\\url{" + url.replace("%", "\\%").replace("#", "\\#") + "}") if url and url != "-" else "--"
    q = tex(r.get("quote") or r.get("note") or ""); q = ("``" + q + "''") if (r["verdict"] != "open" and r.get("basis") == "source") else q
    L.append(f"{r['k']} & {tex(r['subject'].replace('_', ' '))} & {r['key']} & {r['models']} & {crowd[r['n']]} & {v}{basis} & {srcc} & {q} \\\\")
open(f"{SRC}/tab_sources.tex", "w").write("\n".join(L) + "\n"); print("wrote tables")

# ---------------------------------------------------------------- Table 1 of the main text (rows that did not change are copied from the tables of version 5)
V5 = (_R + "/paper")
def v5row(fn, start):
    hits = [l.rstrip("\n") for l in open(f"{V5}/{fn}") if l.startswith(start)]; assert len(hits) == 1, (fn, start, hits); return hits[0]
m = lambda k: mac[k]
L = ["\\begin{tabular}{@{}l@{\\hskip 4pt}c@{\\hskip 5pt}c@{}}", "\\toprule", " & Estimate & 95\\% interval \\\\", "\\midrule",
     "\\multicolumn{3}{@{}l}{\\emph{MMLU (twelve frontier models, 66 pairs)}}\\\\",
     f"All twelve against the key: key wrong & {m('VunanWrong')} of {m('VunanSettled')} & settled \\\\",
     f"\\quad blind crowd check of {m('VunanLeft')} keys & \\multicolumn{{2}}{{c}}{{{m('VcrowdOv')} overturned, {m('VcrowdUpN')} upheld}} \\\\",
     f"\\quad check against sources, the same {m('VunanLeft')} & \\multicolumn{{2}}{{c}}{{{m('VsrcWrong')} wrong, {m('VsrcUpheldN')} upheld}} \\\\",
     f"Key wrong on joint misses (\\%) & {m('VkeyFrontD')} & {m('VkeyFrontDCi')} \\\\", f"\\quad by MMLU-Redux alone & {m('VkeyFrontReduxD')} & {m('VkeyFrontReduxDCi')} \\\\",
     f"\\quad with reasoning on (11 models) & {m('VrKeyHi')} & {m('VrKeyHiCi')} \\\\", f"Key's share of error covariance (\\%) & {m('VcovSrc')} & {m('VcovSrcCi')} \\\\",
     f"Error correlation, original key & {m('VphiOrig')} & {m('VphiOrigCi')} \\\\", f"\\quad corrected key & {m('VphiSrc')} & {m('VphiSrcCi')} \\\\", f"\\quad forced by wrong keys alone & {m('VforcedSrc')} & {m('VforcedSrcCi')} \\\\",
     "\\addlinespace[2pt]", "\\multicolumn{3}{@{}l}{\\emph{Cleaned benchmarks (17 models)}}\\\\", v5row("tab_wild.tex", "Flawed questions' share of covariance").replace("Flawed questions' share of covariance", "Flawed items' share of covariance"),
     f"Effective models, original / cleaned & {m('cNeffElevenOrigX')} / {m('cNeffElevenCleanX')} & 11 sets \\\\", v5row("tab_wild.tex", "Effective number, original / cleaned").replace("Effective number, original / cleaned", "\\quad the same").replace("&  \\\\", "& 14 sets \\\\"),
     "\\addlinespace[2pt]", "\\multicolumn{3}{@{}l}{\\emph{Open-ended answer grading}}\\\\", v5row("tab_wild.tex", "Reference wrong, both graders right"), v5row("tab_wild.tex", "Contradictions upheld, outsiders dissent"), v5row("tab_wild.tex", "\\quad outsiders agree"),
     "\\addlinespace[2pt]", "\\multicolumn{3}{@{}l}{\\emph{Pools and panels}}\\\\", v5row("tab_evidence.tex", "Effective number of the 142 models").replace("Effective number of the 142 models", "Effective models, 142 reward models"),
     v5row("tab_evidence.tex", "Held-out ensembles, error of Eq.").replace("Held-out ensembles, error of", "Held-out ensembles, error by"), v5row("tab_evidence.tex", "\\quad with independent errors"),
     v5row("tab_evidence.tex", "Majority vote").replace("Majority vote", "Twelve judges, majority vote (\\%)"), v5row("tab_evidence.tex", "Best single judge").replace("Best single judge", "\\quad best single judge"), "\\bottomrule", "\\end{tabular}"]
open(f"{SRC}/tab_keys6.tex", "w").write("\n".join(L) + "\n")
L = ["\\begin{tabular}{@{}l@{\\hskip 4pt}c@{\\hskip 5pt}c@{}}", "\\toprule", " & Estimate & 95\\% interval \\\\", "\\midrule",
     f"\\multicolumn{{3}}{{@{{}}l}}{{\\emph{{Swapping the teacher, SmolLM2-1.7B ({m('VnStudT')} reward models)}}}}\\\\", f"Error correlation, student and its teacher & {m('VownT')} & {m('VownTCi')} \\\\", f"\\quad placebo's student and the teacher & {m('VplacT')} & {m('VplacTCi')} \\\\",
     f"\\quad student and another judge & {m('VotherT')} & {m('VotherTCi')} \\\\", f"\\quad student minus placebo's student & {m('VgapT')} & {m('VgapTJ')}$^{{\\ddagger}}$ \\\\",
     f"\\quad the same on OLMo-2-1B & {m('VgapO')} & {m('VgapOJ')}$^{{\\ddagger}}$ \\\\", f"\\quad on Llama-3.1-8B (six judges) & {m('VgapL')} & {m('VgapLJ')}$^{{\\ddagger}}$ \\\\", "\\addlinespace[2pt]",
     "\\multicolumn{3}{@{}l}{\\emph{Six judges, four bases: 360M, 1.7B, 1B, 8B}}\\\\",
     f"Students' accuracy by people (\\%) & \\multicolumn{{2}}{{c}}{{{m('VtrAccS')}, {m('VtrAccT')}, {m('VtrAccO')}, {m('VtrAccL')}}} \\\\", f"Error correlation with the teacher & \\multicolumn{{2}}{{c}}{{{m('VownSixS')}, {m('VownSixT')}, {m('VownSixO')}, {m('VownSixL')}}} \\\\",
     f"Student's errors its teacher shares (\\%) & \\multicolumn{{2}}{{c}}{{{m('VtrShareS')}, {m('VtrShareT')}, {m('VtrShareO')}, {m('VtrShareL')}}} \\\\", f"\\quad placebo's student (\\%) & \\multicolumn{{2}}{{c}}{{--, {m('VtrZshareT')}, {m('VtrZshareO')}, {m('VtrZshareL')}}} \\\\", f"\\quad student taught by people (\\%) & \\multicolumn{{2}}{{c}}{{--, {m('VtrHshareT')}, {m('VtrHshareO')}, {m('VtrHshareL')}}} \\\\",
     f"Margin over placebo's, 8B minus 1.7B (pts) & {m('VtrDmz')} & {m('VtrDmzCi')} \\\\", f"\\quad over student taught by people & {m('VtrDmh')} & {m('VtrDmhCi')} \\\\", "\\addlinespace[2pt]",
     "\\multicolumn{3}{@{}l}{\\emph{API judges: own teacher minus another judge}}\\\\", f"1.7B students, all test pairs & {m('VapiAllT')} & {m('VapiAllTCi')} \\\\", f"\\quad pairs with one verdict in both orders & {m('VapiConsT')} & {m('VapiConsTCi')} \\\\", f"8B students, all test pairs & {m('VapiAllL')} & {m('VapiAllLCi')} \\\\", "\\addlinespace[2pt]",
     "\\multicolumn{3}{@{}l}{\\emph{Two teachers (SmolLM2-1.7B and OLMo-2-1B)}}\\\\", f"Shared labels add & {m('VttLabelAcross')} & {m('VttLabelAcrossCi')}$^{{\\S}}$ \\\\", f"A shared base adds & {m('VttBaseOther')} & {m('VttBaseOtherCi')}$^{{\\S}}$ \\\\", "\\addlinespace[2pt]",
     "\\multicolumn{3}{@{}l}{\\emph{Swapping the grader}}\\\\", f"Teacher's grade minus people's (pts), 1.7B & {m('VgainT')} & {m('VgainTCi')} \\\\", f"\\quad across the twelve judges & {m('VgainT')} & {m('VgainTJ')}$^{{\\ddagger}}$ \\\\", f"\\quad on OLMo-2-1B & {m('VgainO')} & {m('VgainOCi')} \\\\", f"\\quad on Llama-3.1-8B (six judges) & {m('VgainL')} & {m('VgainLCi')} \\\\", "\\bottomrule", "\\end{tabular}"]
open(f"{SRC}/tab_teach6.tex", "w").write("\n".join(L) + "\n"); print("wrote Table 1")

# ---------------------------------------------------------------- appendix: grader swap on two bases, variance components, reasoning on
gr = lambda k, d=1: " & ".join(f"{se[f'{b}|{k}']:.{d}f}" for b in ("T", "O"))
L = ["\\begin{tabular}{@{}lcc@{}}", "\\toprule", " & SmolLM2-1.7B & OLMo-2-1B \\\\", "\\midrule",
     "Judges that rank their own students first (second; third) of thirteen & " + " & ".join(f"{int(se[f'{b}|first_own'])} ({int(se[f'{b}|second_own'])}; {12 - int(se[f'{b}|first_own']) - int(se[f'{b}|second_own'])})" for b in ("T", "O")) + " \\\\",
     "\\quad 95\\% interval of the first count over test pairs & " + " & ".join(f"{sc[f'{b}|first_own'][0]:.0f}--{sc[f'{b}|first_own'][1]:.0f}" for b in ("T", "O")) + " \\\\",
     f"Mean rank of a judge's students, by the human vote & {gr('rank_own_by_human')} \\\\", f"\\quad by the judge itself & {gr('rank_own_by_own')} \\\\", f"Rank of the human-trained students, by the human vote & {gr('rank_H_by_human', 0)} \\\\",
     f"\\quad by a judge, mean (range) & " + " & ".join(f"{se[f'{b}|rank_H_by_judge']:.1f} ({se[f'{b}|rank_H_by_judge_min']:.0f}--{se[f'{b}|rank_H_by_judge_max']:.0f})" for b in ("T", "O")) + " \\\\", "\\addlinespace[2pt]",
     "Own teacher's grade minus people's (points) & " + " & ".join(f"{se[f'{b}|gain']:.1f} {ci(*sc[f'{b}|gain'], 1)}" for b in ("T", "O")) + " \\\\", "\\quad across the twelve judges ($t$) & " + " & ".join(ci(*st[f"{b}|gain"], 1) for b in ("T", "O")) + " \\\\",
     f"\\quad smallest and largest by judge & " + " & ".join(f"{se[f'{b}|gain_min']:.1f}; {se[f'{b}|gain_max']:.1f}" for b in ("T", "O")) + " \\\\", f"\\quad API judges & {gr('gain|API')} \\\\", f"\\quad open-weight judges & {gr('gain|open')} \\\\",
     "Grade of the teacher's series partner minus people's & " + " & ".join(f"{se[f'{b}|gain_partner']:.1f} {ci(*sc[f'{b}|gain_partner'], 1)}" for b in ("T", "O")) + " \\\\",
     "\\quad of another judge of the teacher's group & " + " & ".join(f"{se[f'{b}|gain_samekind']:.1f} {ci(*sc[f'{b}|gain_samekind'], 1)}" for b in ("T", "O")) + " \\\\",
     "\\quad of a judge of the other group & " + " & ".join(f"${se[f'{b}|gain_otherkind']:.1f}$ {ci(*sc[f'{b}|gain_otherkind'], 1)}" for b in ("T", "O")) + " \\\\", "\\addlinespace[2pt]",
     f"Accuracy by the human vote (\\%): human-trained students & {gr('acc_H')} \\\\", "\\quad students of the judges, lowest and highest group & " + " & ".join(f"{se[f'{b}|acc_min']:.1f}; {se[f'{b}|acc_max']:.1f}" for b in ("T", "O")) + " \\\\", "\\bottomrule", "\\end{tabular}"]
open(f"{SRC}/tab_w3grader.tex", "w").write("\n".join(L).replace("$-", "$-") + "\n")
KN = {"JJ": "Two judges", "SJ": "A student and a judge", "SS": "Two students"}
L = ["\\begin{tabular}{@{}lrcccccc@{}}", "\\toprule", " & & \\multicolumn{2}{c}{The correlations} & Cell means & \\multicolumn{3}{c}{The model} \\\\", "\\cmidrule(lr){3-4}\\cmidrule(lr){5-5}\\cmidrule(l){6-8}",
     "Kind of pair & Number & mean & s.d. & mean $|$residual$|$ & mean $|$residual$|$ & r.m.s. & largest \\\\", "\\midrule"]
for k in ("JJ", "SJ", "SS"):
    sp_, ft = VC["spread"][k], VC["fit"][k]; L.append(f"{KN[k]} & {th(ft['n'])} & {sp_['mean']:.2f} & {sp_['sd']:.2f} & {sp_['mad_cells']:.3f} ({sp_['cells']} cells) & {ft['mean_abs']:.3f} & {ft['rmse']:.3f} & {ft['max_abs']:.2f} \\\\")
L += ["\\bottomrule", "\\end{tabular}"]; open(f"{SRC}/tab_vc.tex", "w").write("\n".join(L) + "\n")
r3 = lambda t, d=1, sc_=100: f"{sc_ * t[0]:.{d}f} [{sc_ * t[1]:.{d}f}, {sc_ * t[2]:.{d}f}]"
L = ["\\begin{tabular}{@{}lcccc@{}}", "\\toprule", " & \\multicolumn{2}{c}{Eleven models} & \\multicolumn{2}{c}{Twelve models} \\\\", "\\cmidrule(lr){2-3}\\cmidrule(l){4-5}", " & lowest setting & reasoning on & lowest setting & reasoning on \\\\", "\\midrule",
     f"Mean accuracy by the original key (\\%) & {r3(lo11['acc'])} & {r3(hi11['acc'])} & {r3(lo12['acc'])} & {r3(hi12['acc'])} \\\\",
     f"Questions a pair misses together & {r3(lo11['joint'], 0, 1)} & {r3(hi11['joint'], 0, 1)} & {r3(lo12['joint'], 0, 1)} & {r3(hi12['joint'], 0, 1)} \\\\",
     f"\\quad key wrong by MMLU-Redux (\\%) & {r3(lo11['keywrong_redux'])} & {r3(hi11['keywrong_redux'])} & {r3(lo12['keywrong_redux'])} & {r3(hi12['keywrong_redux'])} \\\\",
     f"\\quad key wrong with the sources (\\%) & {r3(lo11['keywrong_sources'])} & {r3(hi11['keywrong_sources'])} & {r3(lo12['keywrong_sources'])} & {r3(hi12['keywrong_sources'])} \\\\",
     f"Questions on which all agree against the key & {lo11['unanimous'][0]:.0f} & {hi11['unanimous'][0]:.0f} & {lo12['unanimous'][0]:.0f} & {hi12['unanimous'][0]:.0f} \\\\",
     f"\\quad key already known to be wrong & {lo11['unanimous'][0] * lo11['unanimous_keywrong'][0]:.0f} & {hi11['unanimous'][0] * hi11['unanimous_keywrong'][0]:.0f} & {lo12['unanimous'][0] * lo12['unanimous_keywrong'][0]:.0f} & {hi12['unanimous'][0] * hi12['unanimous_keywrong'][0]:.0f} \\\\", "\\bottomrule", "\\end{tabular}"]
open(f"{SRC}/tab_reason.tex", "w").write("\n".join(L) + "\n")
MN = {"haiku": "Claude Haiku 5.5", "sonnet": "Claude Sonnet 5.5", "opus": "Claude Opus 5.5", "fable": "Claude Fable 5.2", "g_carbon": "Gemini 4 Carbon", "g_argon": "Gemini 4 Argon", "g_hydrogen": "Gemini 4 Hydrogen", "g_flash38": "Gemini 3.8 Flash", "o_astra": "GPT-6.2 Astra", "o_sol": "GPT-6.2 Sol", "o_terra": "GPT-6.1 Terra", "o_luna": "GPT-6 Luna"}
pm12 = X12["per_model_acc"]; ks = list(pm12); L = ["\\begin{tabular}{@{}l" + "c" * 6 + "@{}}", "\\toprule"]
for half in (ks[:6], ks[6:]):
    L += [" & " + " & ".join(MN[k].replace("Claude ", "").replace("Gemini ", "Gem.~") for k in half) + " \\\\", "\\midrule", "Lowest setting & " + " & ".join(f"{100 * pm12[k][0]:.1f}" for k in half) + " \\\\", "Reasoning on & " + " & ".join(f"{100 * pm12[k][1]:.1f}" + ("$^{\\ast}$" if k == "g_carbon" else "") for k in half) + " \\\\"]
    if half is ks[:6]: L.append("\\midrule")
L += ["\\bottomrule", "\\end{tabular}"]; open(f"{SRC}/tab_reasonacc.tex", "w").write("\n".join(L) + "\n"); print("wrote appendix tables 2")

e3 = lambda k: f"{me[k]:.2f} {ci(*mc[k])}"
L = ["\\begin{tabular}{@{}lccccc@{}}", "\\toprule", " & \\multicolumn{3}{c}{Measured error correlation, by the} & \\multicolumn{2}{c}{Forced by wrong keys alone} \\\\", "\\cmidrule(lr){2-4}\\cmidrule(l){5-6}",
     "Two models & original key & MMLU-Redux key & key with sources & MMLU-Redux & with sources \\\\", "\\midrule"]
for g_, nm in (("helm70", "HELM, both below 70\\%"), ("helm7080", "HELM, both 70--80\\%"), ("helm80", "HELM, both at least 80\\%"), ("frontier", "Frontier")):
    L.append(f"{nm} & {e3(f'phi_orig|{g_}')} & {e3(f'phi_redux|{g_}')} & {e3(f'phi_sources|{g_}')} & {e3(f'forced_redux|{g_}')} & {e3(f'forced_sources|{g_}')} \\\\")
L += ["\\bottomrule", "\\end{tabular}"]; open(f"{SRC}/tab_phi6.tex", "w").write("\n".join(L) + "\n"); print("wrote tab_phi6")

# ================================================================ version 6.1: appendix tables with the 8B students
B4 = ("T", "O", "S", "L8"); HEAD4 = " & SmolLM2-1.7B & OLMo-2-1B & SmolLM2-360M & Llama-3.1-8B \\\\"
sx = dict(se); cx = dict(sc)
for k, v in le.items(): sx["L8|" + k] = v; cx["L8|" + k] = lc[k]
def r4(label, k, d=2, signed=False):
    out = [label]
    for b in B4:
        kk = f"{b}|{k}"; v = we.get(kk, float("nan")); out.append("--" if v != v else ((sg(v, d) if signed else f"{v:.{d}f}") + " " + ci(wc[kk][0], wc[kk][1], d)))
    return " & ".join(out) + " \\\\"
g4 = lambda f: " & ".join(f(b) for b in B4)
L = ["\\begin{tabular}{@{}lcccc@{}}", "\\toprule", HEAD4, "Judges; students of judges, placebos, human vote & 12; 36, 36, 3 & 12; 12, 12, 1 & 12; 12, --, -- & 6; 6, 6, 1 \\\\", "\\midrule",
     r4("Student and its teacher", "own"), r4("\\quad API judges", "own|API"), r4("\\quad open-weight judges", "own|open"), r4("Student and a judge of another series", "other"), r4("\\quad API judges", "other|API"), r4("\\quad open-weight judges", "other|open"),
     r4("Placebo's student and the teacher", "placebo"), r4("\\quad API judges", "placebo|API"), r4("\\quad open-weight judges", "placebo|open"), "\\addlinespace[2pt]", r4("Student minus placebo's student", "gap_placebo", 2, True),
     "\\quad across the judges ($t$) & " + g4(lambda b: ci(*wt[f"{b}|gap_placebo"][:2]) if f"{b}|gap_placebo" in wt else "--") + " \\\\",
     "\\quad judges with student above placebo's & " + g4(lambda b: f"{int(we[f'{b}|n own>placebo'])} of {int(we[f'{b}|n with both'])}" if we[f"{b}|n with both"] else "--") + " \\\\",
     r4("Student minus another judge", "gap_other", 2, True), "\\quad across the judges ($t$) & " + g4(lambda b: ci(*wt[f"{b}|gap_other"][:2])) + " \\\\", "\\addlinespace[2pt]",
     "Agreement with the teacher (\\%) & " + g4(lambda b: f"{sx[f'{b}|agree_own']:.1f}") + " \\\\", "\\quad with a judge of another series & " + g4(lambda b: f"{sx[f'{b}|agree_other']:.1f}") + " \\\\",
     "\\quad placebo's student with the teacher & " + g4(lambda b: f"{sx[f'{b}|agree_placebo']:.1f}" if f"{b}|agree_placebo" in sx else "--") + " \\\\", "\\addlinespace[2pt]",
     "Two students and their teachers: pairs of judges & " + g4(lambda b: f"{int(we[f'{b}|pairs|n'])}") + " \\\\", "\\quad slope & " + g4(lambda b: f"{we[f'{b}|pairs|slope']:.2f} {ci(*wc[f'{b}|pairs|slope'])}") + " \\\\",
     "\\quad intercept & " + g4(lambda b: f"{we[f'{b}|pairs|intercept']:.2f} {ci(*wc[f'{b}|pairs|intercept'])}") + " \\\\", "\\quad correlation over the pairs & " + g4(lambda b: f"{we[f'{b}|pairs|r']:.2f}") + " \\\\",
     "\\quad mean of the students; of their teachers & " + g4(lambda b: f"{we[f'{b}|pairs|students']:.2f}; {we[f'{b}|pairs|teachers']:.2f}") + " \\\\", "\\quad pairs with students above teachers & " + g4(lambda b: f"{int(we[f'{b}|pairs|n above'])} of {int(we[f'{b}|pairs|n'])}") + " \\\\",
     "\\bottomrule", "\\end{tabular}"]
open(f"{SRC}/tab_w3bases.tex", "w").write("\n".join(L) + "\n")
# API judges: add the 8B row
t = open(f"{SRC}/tab_w3api.tex").read().split("\n"); i = next(k for k, l in enumerate(t) if l.startswith("Mean, SmolLM2-360M"))
t.insert(i + 1, f"Mean, Llama-3.1-8B & & {we['L8|own|API']:.2f} & {we['L8|other|API']:.2f} & \\multicolumn{{2}}{{c}}{{margin {sg(we['L8|cons_gap_stored|API'], 3)} {ci(*wc['L8|cons_gap_stored|API'], 3)}}} & {le['follow_cons']:.0f} & {le['follow_inc']:.0f} \\\\")
open(f"{SRC}/tab_w3api.tex", "w").write("\n".join(t))
c2 = lambda k: f"{M2[k]['est']:.2f} {ci(*M2[k]['judges'])}"; ef = lambda k: f"{sg(M2[k]['est'])} {ci(*M2[k]['judges'])}"
L = ["\\begin{tabular}{@{}lccc@{}}", "\\toprule", "Two students that share & \\makecell{SmolLM2-1.7B and\\\\OLMo-2-1B} & \\makecell{SmolLM2-1.7B and\\\\SmolLM2-360M} & \\makecell{SmolLM2-1.7B and\\\\Llama-3.1-8B} \\\\", "\\midrule",
     f"neither labels nor base & {c2('DD|O-T')} & {c2('DD|S-T')} & {c2('DD|L8-T')} \\\\", f"their labels & {c2('SD|O-T')} & {c2('SD|S-T')} & {c2('SD|L8-T')} \\\\",
     f"their base (on the first; on the second) & {M2['DS|T']['est']:.2f}; {M2['DS|O']['est']:.2f} & {M2['DS|T']['est']:.2f}; {M2['DS|S']['est']:.2f} & {M2['DS|T']['est']:.2f}; {M2['DS|L8']['est']:.2f} \\\\",
     f"both (seeds on SmolLM2-1.7B) & \\multicolumn{{3}}{{c}}{{{c2('SS|T')}}} \\\\", "\\midrule",
     f"Labels, across bases & {ef('label across T,O')} & {ef('label across T,S')} & {ef('label across T,L8')} \\\\", f"Labels, within SmolLM2-1.7B & \\multicolumn{{3}}{{c}}{{{ef('label within T')}}} \\\\",
     f"Base, other labels & {ef('base effect other labels T,O')} & {ef('base effect other labels T,S')} & {ef('base effect other labels T,L8')} \\\\", f"Base, same labels & {ef('base effect same labels T,O')} & {ef('base effect same labels T,S')} & {ef('base effect same labels T,L8')} \\\\",
     f"Labels and base together, beyond their sum & {ef('interaction T,O')} & {ef('interaction T,S')} & {ef('interaction T,L8')} \\\\", "\\bottomrule", "\\end{tabular}"]
open(f"{SRC}/tab_w3two.tex", "w").write("\n".join(L) + "\n")
B3 = ("T", "O", "L8"); g3_ = lambda f: " & ".join(f(b) for b in B3); third = lambda b: (12 if b != "L8" else 6) - int(sx[f"{b}|first_own"]) - int(sx[f"{b}|second_own"])
L = ["\\begin{tabular}{@{}lccc@{}}", "\\toprule", " & SmolLM2-1.7B & OLMo-2-1B & Llama-3.1-8B \\\\", "Judges; groups of students & 12; 13 & 12; 13 & 6; 7 \\\\", "\\midrule",
     "Judges that rank their own students first (second; third) & " + g3_(lambda b: f"{int(sx[f'{b}|first_own'])} ({int(sx[f'{b}|second_own'])}; {third(b)})") + " \\\\",
     "\\quad 95\\% interval of the first count over test pairs & " + g3_(lambda b: f"{cx[f'{b}|first_own'][0]:.0f}--{cx[f'{b}|first_own'][1]:.0f}") + " \\\\",
     "Mean rank of a judge's students, by the human vote & " + g3_(lambda b: f"{sx[f'{b}|rank_own_by_human']:.1f}") + " \\\\", "\\quad by the judge itself & " + g3_(lambda b: f"{sx[f'{b}|rank_own_by_own']:.1f}") + " \\\\",
     "Rank of the human-trained students, by the human vote & " + g3_(lambda b: f"{sx[f'{b}|rank_H_by_human']:.0f}") + " \\\\", "\\quad by a judge, mean (range) & " + g3_(lambda b: f"{sx[f'{b}|rank_H_by_judge']:.1f} ({sx[f'{b}|rank_H_by_judge_min']:.0f}--{sx[f'{b}|rank_H_by_judge_max']:.0f})") + " \\\\", "\\addlinespace[2pt]",
     "Own teacher's grade minus people's (points) & " + g3_(lambda b: f"{sx[f'{b}|gain']:.1f} {ci(*cx[f'{b}|gain'], 1)}") + " \\\\", "\\quad smallest and largest by judge & " + g3_(lambda b: f"{sx[f'{b}|gain_min']:.1f}; {sx[f'{b}|gain_max']:.1f}") + " \\\\",
     "\\quad API judges & " + g3_(lambda b: f"{sx[f'{b}|gain|API']:.1f}") + " \\\\", "\\quad open-weight judges & " + g3_(lambda b: f"{sx[f'{b}|gain|open']:.1f}") + " \\\\",
     "Grade of the teacher's series partner minus people's & " + g3_(lambda b: f"{sx[f'{b}|gain_partner']:.1f} {ci(*cx[f'{b}|gain_partner'], 1)}" if f"{b}|gain_partner" in sx else "--") + " \\\\",
     "\\quad of another judge of the teacher's group & " + g3_(lambda b: f"{sx[f'{b}|gain_samekind']:.1f} {ci(*cx[f'{b}|gain_samekind'], 1)}" if f"{b}|gain_samekind" in sx else "--") + " \\\\",
     "\\quad of a judge of the other group & " + g3_(lambda b: f"{neg(sx[f'{b}|gain_otherkind'], 1)} {ci(*cx[f'{b}|gain_otherkind'], 1)}" if f"{b}|gain_otherkind" in sx else "--") + " \\\\", "\\addlinespace[2pt]",
     "Accuracy by the human vote (\\%): human-trained students & " + g3_(lambda b: f"{sx[f'{b}|acc_H']:.1f}") + " \\\\", "\\quad students of the judges, lowest and highest group & " + g3_(lambda b: f"{sx[f'{b}|acc_min']:.1f}; {sx[f'{b}|acc_max']:.1f}") + " \\\\", "\\bottomrule", "\\end{tabular}"]
open(f"{SRC}/tab_w3grader.tex", "w").write("\n".join(L) + "\n")
L = ["\\begin{tabular}{@{}lcccccccccc@{}}", "\\toprule", " & \\multicolumn{4}{c}{Student with its teacher, by base} & \\multicolumn{6}{c}{Llama-3.1-8B students} \\\\", "\\cmidrule(lr){2-5}\\cmidrule(l){6-11}",
     "Judge & 360M & 1.7B & OLMo & 8B & plac. & other & rank H & rank J & gain & acc. \\\\", "\\midrule"]
for x in J8: L.append(f"{NAME[x]} & {le[f'own6|S|{x}']:.2f} & {le[f'own6|T|{x}']:.2f} & {le[f'own6|O|{x}']:.2f} & {le[f'own6|L8|{x}']:.2f} & {we[f'L8|placebo|{x}']:.2f} & {we[f'L8|other|{x}']:.2f} & {int(le[f'rank_by_human|{x}'])} & {int(le[f'rank_by_own|{x}'])} & {le[f'gain|{x}']:.1f} & {le[f'acc|{x}']:.1f} \\\\")
L += ["\\midrule", f"Mean & {le['own6|S']:.2f} & {le['own6|T']:.2f} & {le['own6|O']:.2f} & {le['own6|L8']:.2f} & {we['L8|placebo']:.2f} & {we['L8|other']:.2f} & {le['rank_own_by_human']:.1f} & {le['rank_own_by_own']:.1f} & {le['gain']:.1f} & \\\\", "\\bottomrule", "\\end{tabular}"]
open(f"{SRC}/tab_l8.tex", "w").write("\n".join(L) + "\n"); print("wrote 6.1 appendix tables")

# ================================================================ version 7: the student side by base (appendix table)
BN = {"S": "SmolLM2-360M", "T": "SmolLM2-1.7B", "O": "OLMo-2-1B", "L8": "Llama-3.1-8B"}; BO = ("S", "T", "O", "L8"); t3 = lambda k, d, sc_=1: f"{sc_ * te[k]:.{d}f} [{neg(sc_ * tc[k][0], d)}, {neg(sc_ * tc[k][1], d)}]"
L = ["\\begin{tabular}{@{}lcccc@{}}", "\\toprule", " & " + " & ".join(BN[b] for b in BO) + " \\\\", "\\midrule",
     "Students' accuracy by the human vote (\\%) & " + " & ".join(t3(f"acc|{b}|six", 1) for b in BO) + " \\\\", "Error correlation, student and its teacher & " + " & ".join(t3(f"own|{b}|six", 2) for b in BO) + " \\\\",
     "\\quad placebo's student and the teacher & " + " & ".join(t3(f"plac|{b}|six", 2) if f"plac|{b}|six" in te else "--" for b in BO) + " \\\\", "\\quad student minus placebo's student & " + " & ".join(t3(f"gap|{b}|six", 2) if f"gap|{b}|six" in te else "--" for b in BO) + " \\\\",
     "Of the student's errors, share the teacher makes too (\\%) & " + " & ".join(t3(f"share|{b}|six", 1) for b in BO) + " \\\\", "\\quad the same for the placebo's student & " + " & ".join(t3(f"zshare|{b}|six", 1) if f"zshare|{b}|six" in te else "--" for b in BO) + " \\\\", "\\quad the same for a student trained on human votes & " + " & ".join(t3(f"hshare|{b}|six", 1) if f"hshare|{b}|six" in te else "--" for b in BO) + " \\\\",
     "Accuracy of the placebos' students (\\%) & " + " & ".join(t3(f"zacc|{b}|six", 1) if f"zacc|{b}|six" in te else "--" for b in BO) + " \\\\", "\\quad of the students trained on human votes (\\%) & " + " & ".join(t3(f"hacc|{b}|six", 1) if f"hacc|{b}|six" in te else "--" for b in BO) + " \\\\",
     "Error correlation, human-trained student and the judge & " + " & ".join(t3(f"hown|{b}|six", 2) if f"hown|{b}|six" in te else "--" for b in BO) + " \\\\",
     "Agreement with the teacher (\\%) & " + " & ".join(t3(f"agree|{b}|six", 1) for b in BO) + " \\\\", "Teacher's grade of its students minus people's (points) & " + " & ".join(t3(f"gain|{b}|six", 1) for b in BO) + " \\\\", "\\midrule",
     "Judges (of six) for which the base exceeds the one to its left: & & & & \\\\", "\\quad error correlation with the teacher & & " + " & ".join(f"{int(te[f'n_own|{a}>{c}'])}" for a, c in (("S", "T"), ("T", "O"), ("O", "L8"))) + " \\\\",
     "\\quad share of errors the teacher makes too & & " + " & ".join(f"{int(te[f'n_share|{a}>{c}'])}" for a, c in (("S", "T"), ("T", "O"), ("O", "L8"))) + " \\\\", "\\quad the teacher's grade minus people's & & " + " & ".join(f"{int(te[f'n_gain|{a}>{c}'])}" for a, c in (("S", "T"), ("T", "O"), ("O", "L8"))) + " \\\\",
     "\\midrule", f"Llama-3.1-8B minus SmolLM2-1.7B: error correlation & \\multicolumn{{4}}{{c}}{{{t3('d_own|T>L8', 2)}, larger for {int(te['n_own|T>L8'])} of 6 judges}} \\\\",
     f"\\quad share of errors the teacher makes too (points) & \\multicolumn{{4}}{{c}}{{{t3('d_share|T>L8', 1)}, {int(te['n_share|T>L8'])} of 6}} \\\\", f"\\quad error correlation, student minus placebo's student & \\multicolumn{{4}}{{c}}{{{t3('d_gap|T>L8', 2)}, {int(te['n_gap|T>L8'])} of 6}} \\\\", f"\\quad error correlation, student minus human-trained student & \\multicolumn{{4}}{{c}}{{{t3('d_ch|T>L8', 2)}, {int(te['n_ch|T>L8'])} of 6}} \\\\",
     f"\\quad share, student minus placebo's student (points) & \\multicolumn{{4}}{{c}}{{{t3('d_mz|T>L8', 1)}, {int(te['n_mz|T>L8'])} of 6}} \\\\", f"\\quad share, student minus human-trained student (points) & \\multicolumn{{4}}{{c}}{{{t3('d_mh|T>L8', 1)}, {int(te['n_mh|T>L8'])} of 6}} \\\\",
     f"\\quad the teacher's grade minus people's (points) & \\multicolumn{{4}}{{c}}{{{t3('d_gain|T>L8', 1)}, {int(te['n_gain|T>L8'])} of 6}} \\\\", "\\bottomrule", "\\end{tabular}"]
open(f"{SRC}/tab_trend.tex", "w").write("\n".join(L) + "\n"); print("wrote tab_trend")
