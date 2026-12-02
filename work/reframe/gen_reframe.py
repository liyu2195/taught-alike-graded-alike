"""(2026-11-23) Numbers and generated text of the reframed paper ("Taught Alike, Graded Alike").
Every number of the new main text is a macro written here from the JSON outputs of the analysis scripts, so that the text cannot drift from them:
  nums_r.tex            macros (prefix t: teacher swap, p: public pool, g: grader swap, m: MMLU, c: cleaned benchmarks)
  tab_evidence.tex      Table 1: the headline numbers with their 95% intervals and what was resampled
  app_reframe_swap.tex  appendix: agreement without a reference, students against teachers, the judges as graders
  app_reframe_mmlu.tex  appendix: whose mistake, correlation forced by wrong keys, unanimity
Sources: reframe/reframe_an.json; mark2/swap2_an.json, jury12.json; fix/rb_evlevel.json, rb_extra.json, mmlu_root3.json, qa_mmlu_r6.json, mmlu_consensus.json, plat_root2.json.
usage: python3 -I gen_reframe.py"""
import os as _os
_R = _os.path.dirname(_os.path.abspath(__file__))
while not _os.path.exists(_os.path.join(_R, ".repo_root")) and _os.path.dirname(_R) != _R: _R = _os.path.dirname(_R)
import json, re
P = (_R + "/paper"); F = (_R + "/work/fix"); M2 = (_R + "/work/mark2")
R = json.load(open((_R + "/work/reframe/reframe_an.json"))); SW = R["swap"]; MM = R["mmlu"]
S = json.load(open(f"{M2}/swap2_an.json")); T = S["stats"]; AC = S["across"]; JN = S["judges_present"]; NAME = S["names"]; J = S["judges"]
KIND = {"C": "API", "CS": "API", "MF": "API", "ML": "API", "OM": "API", "ON": "API", "Q7": "open", "Q3": "open", "P5": "open", "P3": "open", "G8": "open", "G2": "open"}
ORDER = ["C", "CS", "MF", "ML", "OM", "ON", "Q7", "Q3", "P5", "P3", "G8", "G2"]
J12 = json.load(open(f"{M2}/jury12.json"))["stats"]; LAD = json.load(open(f"{F}/rb_evlevel.json"))["A"]["ladder"]; NE = json.load(open(f"{F}/rb_extra.json"))["neff"]
R3 = json.load(open(f"{F}/mmlu_root3.json")); R6 = json.load(open(f"{F}/qa_mmlu_r6.json")); C = json.load(open(f"{F}/mmlu_consensus.json")); PL = json.load(open(f"{F}/plat_root2.json"))
W = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven", "twelve", "thirteen"]
rd = lambda x, d=2: f"{x:.{d}f}"
pc = lambda x, d=0: f"{100 * x:.{d}f}"
def iv(v, d=2, s=1.0): return f"[{s * v[1]:.{d}f}, {s * v[2]:.{d}f}]"
def sg(x, d=2, s=1.0): return ("+" if x > 0 else "$-$") + f"{abs(s * x):.{d}f}"
mac = {}
# ---------------------------------------------------------------- teacher swap
mac["tOwn"] = rd(T["T|own"][0]); mac["tOther"] = rd(T["T|unrel"][0]); mac["tPlac"] = rd(T["T|zown"][0]); mac["tGap"] = "$+" + rd(T["T|own-zown"][0]) + "$"
assert AC["T|own-zown|judges"][5] == 12                                       # the judge's own student exceeds its placebo's student for all twelve judges
mac["tAgOwn"] = pc(SW["agree_own"][0]); mac["tAgOther"] = pc(SW["agree_other"][0]); mac["tAgPlac"] = pc(SW["agree_placebo"][0])
assert SW["agree_own_gt_placebo_judges"] == 12 and SW["agree_own_gt_other_judges"] == 12
pa = S["position_api"]; mac["tFollowCons"] = pc(pa["follow_consistent"]); mac["tFollowInc"] = pc(pa["follow_inconsistent"])
tilt = [100 * J[x]["longer"] for x in JN if KIND[x] == "open"]; rule = [100 * S["length"][x]["placebo_student"] for x in JN if KIND[x] == "open"]
mac["tTiltLo"] = f"{min(tilt):.0f}"; mac["tTiltHi"] = f"{max(tilt):.0f}"; mac["tRuleLo"] = f"{min(rule):.0f}"; mac["tRuleHi"] = f"{max(rule):.0f}"
pl = SW["placebo"]["all"]; mac["tPlAg"] = pc(pl["labels_agree"]); mac["tPlStAg"] = pc(pl["students_agree"]); assert pl["agree_higher"] == 66 and pl["phi_higher"] == 66
mac["tTeach"] = rd(SW["phi_teachers"][0]); mac["tStud"] = rd(SW["phi_students"][0]); mac["tAlikeN"] = str(int(SW["phi_higher"][0])); mac["tAlikeD"] = "$+" + rd(SW["phi_diff"][0]) + "$"
mac["tAgTeach"] = pc(SW["agree_teachers"][0]); mac["tAgStud"] = pc(SW["agree_students"][0]); mac["tAgAlikeN"] = str(int(SW["agree_higher"][0]))
at = SW["atten"]; mac["tRel"] = rd(at["rel_mean"]); mac["tPi"] = rd(at["pi_mean"]); mac["tAttPred"] = rd(at["pred_mean"]); mac["tAttMae"] = rd(at["mae"]); mac["tRawMae"] = rd(at["mae_raw"]); mac["tAttR"] = rd(at["r"])
cr = SW["cross"]; mac["tCrossPred"] = rd(cr["predicted"]); mac["tCrossObs"] = rd(cr["students"]); mac["tCrossRel"] = rd(cr["same_teacher"])
mac["tNeffJ"] = rd(SW["neff_judges"][0], 1); mac["tNeffS"] = rd(SW["neff_students"][0], 1); assert rd(J12["neff|twelve"][0], 1) == mac["tNeffJ"]      # 2.6 on the test pairs and on all 14,954 pairs
mac["tSameTeacher"] = rd(SW["two_students_one_teacher"])
# ---------------------------------------------------------------- public pool (RewardBench 2)
mac["pSeed"] = rd(LAD["phi|seed"][0]); mac["pHp"] = rd(LAD["phi|hp"][0]); mac["pBase"] = rd(LAD["phi|base other pretrain"][0]); mac["pDev"] = rd(LAD["phi|other family"][0])
mac["pPool"] = rd(NE["142 reward models|phi|equal"][0], 1); mac["pPoolDev"] = rd(NE["142 reward models|phi|one per developer"][0], 1)
mac["pMaj"] = pc(J12["acc|majority of twelve"][0], 1); mac["pBest"] = pc(J12["acc best single"][0], 1)
# ---------------------------------------------------------------- grader swap
rk = SW["ranks"]; nfirst = rk["first_own"]; assert nfirst == int(T["crown|n own first"][0]); mac["gFirst"] = W[nfirst]; mac["gFirstCap"] = W[nfirst].capitalize(); mac["gSecond"] = W[sum(v == 2 for v in rk["own_under_own"].values())]
assert all(v <= 2 for v in rk["own_under_own"].values()) and rk["human_trained_under_human"] == 1
mac["gRankH"] = rd(rk["mean_human_trained_under_judge"], 1); mac["gOwnRankH"] = rd(rk["mean_own_under_human"], 1); mac["gOwnRank"] = rd(rk["mean_own_under_own"], 1)
last = [x for x in JN if rk["own_under_human"][x] == 13 and rk["own_under_own"][x] == 1]; assert last == ["ON"] and NAME["ON"] == "GPT-5.4 nano"      # the text names this judge
hlo = min(rk["human_trained_under_judge"].values()); hhi = max(rk["human_trained_under_judge"].values()); mac["gRankHLo"] = W[hlo]; mac["gRankHHi"] = W[hhi]
mac["gGain"] = pc(T["gain|own"][0], 1); g_ = [100 * v for v in rk["gain"].values()]; mac["gGainLo"] = f"{min(g_):.1f}"; mac["gGainHi"] = f"{max(g_):.1f}"; assert abs(sum(g_) / 12 - 100 * T["gain|own"][0]) < 0.05
mac["gAccH"] = pc(T["T|acc|H"][0], 1); accs = [100 * T[f"T|acc|{x}"][0] for x in JN]; mac["gAccLo"] = f"{min(accs):.1f}"; mac["gAccHi"] = f"{max(accs):.1f}"
# ---------------------------------------------------------------- MMLU
cn = MM["counts"]; un = MM["unanimous"]; fr = lambda k: MM[k + "|frontier"]
mac["mWrongN"] = str(cn["rekeyed"]); mac["mEta"] = f"{100 * cn['rekeyed'] / cn['questions']:.2f}"; mac["mJoint"] = f"{fr('both')[0]:.0f}"; mac["mSame"] = pc(fr("same_share")[0])
mac["mKeyRedux"] = pc(fr("keywrong_redux")[0]); mac["mKeyLo"] = pc(fr("keywrong_lo")[0]); mac["mKeyHi"] = pc(fr("keywrong_hi")[0]); mac["mKeySet"] = pc(fr("keywrong_settled")[0])
mac["mKeyHelmTop"] = pc(MM["keywrong_redux|helm80"][0]); mac["mKeyHelmMid"] = pc(MM["keywrong_redux|helm7080"][0]); mac["mKeyHelmLow"] = pc(MM["keywrong_redux|helm70"][0])
g3 = R3["groups"]; mac["mCov"] = pc(g3["frontier x frontier"]["observed"][0]); mac["mCovHelm"] = pc(g3["HELM, both at least 80% right"]["observed"][0])
ovs = R6["share"]["overturned, all labels"]["frontier"]; mac["mCovOv"] = pc(ovs[0]); mac["mFitR"] = rd(R3["scalars"]["r"][0]); mac["mFitOos"] = rd(R3["out_of_sample"]["r"][0]); mac["mPairs"] = f"{R3['n_pairs']:,}".replace(",", "{,}")
mac["mForced"] = rd(MM["forced_redux"][0]); mac["mPhi"] = rd(MM["phi_orig"][0]); mac["mPhiCorr"] = rd(MM["phi_corr"][0]); mac["mForcedHelm"] = rd(MM["forced_redux_helm80"][0]); mac["mForcedShare"] = pc(MM["forced_share_redux"][0])
mac["mUnanAll"] = str(un["n"]); mac["mUnanRedux"] = str(un["rekeyed"]); mac["mUnanHit"] = str(un["rekeyed_hit"]); mac["mUnanLeft"] = str(un["disputed"]); assert un["disputed"] == 35
settled = un["rekeyed"] + un["overturned"] + un["upheld"]; wrong = un["rekeyed"] + un["overturned"]; mac["mUnanSettled"] = str(settled); mac["mUnanWrongN"] = str(wrong); mac["mUnanWrong"] = f"{100 * wrong / settled:.0f}"
assert abs(wrong / settled - MM["unan12"][0]) < 1e-9 and settled == round(MM["unan12_n"][0])
mac["mUnanEight"] = pc(MM["unan8"][0]); mac["mUnanTwo"] = pc(MM["unan2"][0]); mac["mUnanTen"] = pc(MM["unan10"][0])
rr = R6["readings"]["all labels"]; nm_ = rr["models_R"] + rr["models_W"] + rr["models_U"]; nk_ = rr["key_R"] + rr["key_W"] + rr["key_U"]; ncc = rr["ctrl_correct_R"] + rr["ctrl_correct_W"] + rr["ctrl_correct_U"]; ncw = rr["ctrl_wrong_R"] + rr["ctrl_wrong_W"] + rr["ctrl_wrong_U"]
mac["mAccModels"] = f"{100 * rr['models_R'] / nm_:.0f}"; mac["mAccKey"] = f"{100 * rr['key_R'] / nk_:.0f}"; mac["mCtrlRight"] = f"{100 * rr['ctrl_correct_R'] / ncc:.0f}"; mac["mCtrlWrong"] = f"{100 * rr['ctrl_wrong_R'] / ncw:.0f}"
mac["mOv"] = str(rr["overturned"]); mac["mUp"] = W[rr["upheld"]]; mac["mOpen"] = str(rr["mixed"]); assert rr["overturned"] == un["overturned"] and rr["upheld"] == un["upheld"] and rr["mixed"] == un["unsettled"]
mac["mAllN"] = f"{C['stats']['n|12+'][0]:.0f}"; mac["mAllShare"] = pc(C["stats"]["cov share|12+|all"][0]); mac["mAccLo"] = pc(cn["frontier_acc"][0]); mac["mAccHi"] = pc(cn["frontier_acc"][1])
# ---------------------------------------------------------------- cleaned benchmarks
p11 = PL["groups"]["11 sets with one answer"]; mac["cShare"] = pc(p11["share"][0]); rv = PL["revised keys only (rejected questions removed)"]["11 sets with one answer"]; mac["cLabels"] = pc(rv["share"]); mac["cItems"] = f"{p11['items']:,}".replace(",", "{,}"); mac["cFlawed"] = str(p11["flawed"])
mac["cShare"] = pc(p11["share"][0], 1)                                           # 58.5 (one decimal: at none it would round to 59)
CE = json.load(open(f"{F}/ceiling.json")); mac["cNeffOrig"] = rd(CE["14 cleaned benchmarks: 17 models, original keys"]["equal"], 1); mac["cNeffClean"] = rd(CE["14 cleaned benchmarks: 17 models, cleaned keys"]["equal"], 1)
rj = PL["rejected questions only (revised keys removed)"]["11 sets with one answer"]; mac["cWrongN"] = str(rv["flawed"]); mac["cIllN"] = str(rj["flawed"]); assert rv["flawed"] + rj["flawed"] == p11["flawed"]
# ---------------------------------------------------------------- pricing a pool (held-out ensembles of public reward models)
P2 = json.load(open(f"{F}/rb_price2.json")); pr_ = lambda kind, m: f"{100 * P2[kind][m]['mae']:.1f}"
mac["jMae"] = pr_("random", "lineage"); mac["jMaeShared"] = pr_("random", "one shared value"); mac["jMaeIndep"] = pr_("random", "errors average out"); mac["jN"] = f"{P2['random']['n']:,}".replace(",", "{,}")
mac["jMaeBranch"] = pr_("one branch", "lineage"); mac["jMaeBranchShared"] = pr_("one branch", "one shared value"); mac["jMaeBranchIndep"] = pr_("one branch", "errors average out")
# ---------------------------------------------------------------- open-ended answer grading
Q4 = json.load(open(f"{F}/qa_root_r4.json")); Q5 = json.load(open(f"{F}/qa_root_r5.json")); jd = Q5["jury_dissent_contrast"]
mac["aSide"] = str(Q4["frontier_disagreements"][0]); mac["aSideOf"] = str(Q4["frontier_disagreements"][1]); mac["aInfl"] = pc(Q4["circular"]["inflating"][0], 1)
mac["aUp"] = W[jd["jury_dissents"][0]]; mac["aUpN"] = str(jd["jury_dissents"][0]); mac["aUpOf"] = str(jd["jury_dissents"][1]); mac["aNoneN"] = str(jd["others"][0]); mac["aNoneOf"] = str(jd["others"][1]); mac["aP"] = f"{jd['fisher_p']:.3f}"; assert jd["others"][0] == 0
mac["aContra"] = str(Q5["summary"]["upheld"] + Q5["summary"]["overturned"]); mac["aContraOf"] = str(Q5["settled_agree3"] + 1)        # 10 contradictions among 235 settled answers (234 stay settled after the second panel)
RG = json.load(open((_R + "/work/reframe/regrade.json")))["judges"]["one kind"]; mac["gHideHuman"] = rd(RG["human"]); mac["gHideJudge"] = rd(RG["judge"]); mac["gHideShare"] = pc(1 - RG["share_up"]); mac["gHideN"] = str(RG["n"])
mac["pMixGain"] = f"{100 * (J12['k5|acc|mixed'][0] - J12['k5|acc|one kind'][0]):.1f}"
MF = json.load(open(f"{F}/mmlu_family.json"))["stats"]; mac["hSeries"] = rd(MF["partial|same series"][0]); mac["hLab"] = rd(MF["partial|same lab, other series"][0]); mac["hOther"] = rd(MF["partial|other lab"][0])
ID = json.load(open((_R + "/work/reframe/regrade.json"))); mac["tDisOwn"] = pc(ID["identity|own teacher"]["dissent"]); mac["tDisOther"] = pc(ID["identity|judge of another series"]["dissent"])
assert pc(ID["identity|own teacher"]["agree"]) == mac["tAgOwn"] and pc(ID["identity|judge of another series"]["agree"]) == mac["tAgOther"]
KN = json.load(open(f"{M2}/kin2.json"))["stats"]; first_ = lambda v: v[0] if isinstance(v, list) else v
hk = [first_(KN[f"H rank|kinship|{x}"]) for x in JN]; hr = [first_(KN[f"H rank|raw|{x}"]) for x in JN]; mac["gRankHFix"] = rd(sum(hk) / len(hk), 1); assert rd(sum(hr) / len(hr), 1) == mac["gRankH"]
AU = json.load(open(f"{F}/mmlu_audit.json")); mac["mAuditRecall"] = pc(AU["stats"]["all twelve|recall"][0]); mac["mAuditKnown"] = str(AU["positives"]); assert round(AU["stats"]["all twelve|flagged"][0]) == settled
mac["cArith"] = pc(PL["groups"]["arithmetic"]["share"][0]); mac["cLogic"] = pc(PL["groups"]["logic and tables"]["share"][0])
NN = json.load(open((_R + "/work/story/lineage_nn.json")))["civil"]; mac["nnPar"] = pc(NN["nn_same_paradigm"]); mac["nnSig"] = pc(NN["nn_same_signal"])
# ---- added after review round 6: numbers that scope the headline claims
for k_, key in (("tOtherApi", "T|unrel|kind API"), ("tOtherOpen", "T|unrel|kind open"), ("tOwnApi", "T|own|kind API"), ("tOwnOpen", "T|own|kind open"), ("tPlacApi", "T|zown|kind API"), ("tPlacOpen", "T|zown|kind open")): mac[k_] = rd(T[key][0])
mac["tGapApi"] = "$+" + rd(T["T|own-zown|kind API"][0]) + "$"; mac["tGapOpen"] = "$+" + rd(T["T|own-zown|kind open"][0]) + "$"
mac["tSlope"] = rd(at["slope"][0]); mac["tIcpt"] = rd(at["slope"][1]); mac["tImplied"] = rd((at["rel_mean"] * at["pi_mean"]) ** 0.5); mac["tCrossTeach"] = rd(cr["teachers"])
mac["gGainRel"] = pc(T["gain|rel"][0], 1); mac["gGainKind"] = pc(T["gain|samekind"][0], 1); mac["gGainOther"] = pc(abs(T["gain|otherkind"][0]), 1); assert T["gain|otherkind"][0] < 0
mac["gGainApi"] = pc(T["gain|own|kind API"][0], 1); mac["gGainOpen"] = pc(T["gain|own|kind open"][0], 1)
mac["pPoolOther"] = rd(NE["40 models of 16 other developers|phi|equal"][0], 1); mac["pPoolPartial"] = rd(NE["142 reward models|partial|equal"][0], 1); mac["pSweepN"] = "102"
mac["cNeffElevenOrig"] = rd(p11["neff_m"], 1); mac["cNeffElevenClean"] = rd(p11["neff_e"], 1); mac["cKopt"] = pc(p11["between"][0], 1)
RGA = json.load(open((_R + "/work/reframe/regrade.json")))["judges"]["all"]; mac["gAllHuman"] = rd(RGA["human"]); mac["gAllJudge"] = rd(RGA["judge"]); mac["gAllN"] = str(RGA["n"])
mac["mUnanLoPct"] = f"{100 * wrong / un['n']:.0f}"; mac["mUnanHiPct"] = f"{100 * (wrong + un['unsettled']) / un['n']:.0f}"; mac["mUnanHiN"] = str(wrong + un["unsettled"])
gaps = sorted(q["students"] - q["teachers"] for q in SW["pairs"]); mac["tAlikeClear"] = str(sum(d_ > 0.01 for d_ in gaps)); assert gaps[0] > 0 and gaps[0] < 0.01 and gaps[1] > 0.05      # one pair (the two Phi judges) is level; the next gap is 0.056
with open(f"{P}/nums_r.tex", "w") as f:
    for k, v in mac.items(): assert re.fullmatch(r"[A-Za-z]+", k), k; f.write(f"\\newcommand{{\\{k}}}{{{v}}}\n")
print(f"nums_r.tex: {len(mac)} macros"); print({k: v for k, v in mac.items()})
# ---------------------------------------------------------------- Table 1 (two halves): headline numbers with intervals
def table(fn, blocks):
    out = ["\\begin{tabular}{@{}l@{\\hskip 4pt}c@{\\hskip 5pt}c@{}}", "\\toprule", " & Estimate & 95\\% interval \\\\", "\\midrule"]
    for i, (head, rows) in enumerate(blocks):
        if i: out.append("\\addlinespace[2pt]")
        out.append(f"\\multicolumn{{3}}{{@{{}}l}}{{\\emph{{{head}}}}}\\\\")
        out += [(f"{r[0]} & {r[1]} & {r[2]} \\\\" if len(r) == 3 else f"{r[0]} & \\multicolumn{{2}}{{c}}{{{r[1]}}} \\\\") for r in rows]
    out += ["\\bottomrule", "\\end{tabular}"]; open(f"{P}/{fn}", "w").write("\n".join(out) + "\n"); print(fn, "written,", sum(len(r) for _, r in blocks), "rows")
DG = "$^{\\dagger}$"; DD = "$^{\\ddagger}$"
v1 = AC["T|own-zown|series"]; v2 = SW["agree_own_minus_placebo_series"]; v3 = SW["phi_diff"]; nj = SW["neff_judges"]; ns = SW["neff_students"]; v4 = NE["142 reward models|phi|equal"]; mj = J12["acc|majority of twelve"]; bj = J12["acc best single"]
table("tab_evidence.tex", [
  ("Swapping the teacher (39 students, 2{,}993 test pairs)", [
    ("Error correlation, student and its teacher", rd(T["T|own"][0]), iv(T["T|own"])),
    ("\\quad student and another judge", rd(T["T|unrel"][0]), iv(T["T|unrel"])),
    ("\\quad placebo's student and the teacher", rd(T["T|zown"][0]), iv(T["T|zown"])),
    ("\\quad student minus placebo's student", "$+" + rd(v1[0]) + "$", iv(v1) + DG),
    ("The same contrast in agreement (pts)", "$+" + f"{100 * v2[0]:.1f}" + "$", iv(v2, 1, 100) + DG),
    ("Two students minus their two teachers", "$+" + rd(v3[0]) + "$", iv(v3)),
    ("Effective number of the twelve judges", rd(nj[0], 1), iv(nj, 1)),
    ("\\quad of one student of each", rd(ns[0], 1), iv(ns, 1))]),
  ("Public reward models (RewardBench 2)", [
    ("Error correlation, another seed", rd(LAD["phi|seed"][0]), iv(LAD["phi|seed"])),
    ("\\quad another developer", rd(LAD["phi|other family"][0]), iv(LAD["phi|other family"])),
    ("Effective number of the 142 models", rd(v4[0], 1), iv(v4, 1)),
    ("Held-out ensembles, error of Eq.~\\ref{eq:price} (pts)", mac["jMae"], ""),
    ("\\quad with one shared correlation", mac["jMaeShared"], ""),
    ("\\quad with independent errors", mac["jMaeIndep"], "")]),
  ("Twelve judges as a panel (\\% agreement with people)", [
    ("Majority vote", pc(mj[0], 1), iv(mj, 1, 100)),
    ("Best single judge", pc(bj[0], 1), iv(bj, 1, 100))])])
g1 = T["gain|own"]; g2 = AC["gain|own|judges"]; k1 = fr("keywrong_redux"); k2 = fr("keywrong_settled"); c1 = g3["frontier x frontier"]["observed"]; f1 = MM["forced_redux"]; u1 = MM["unan12"]; ps = p11["share"]; ai = Q4["circular"]["inflating"]
table("tab_wild.tex", [
  ("Swapping the grader (the same 39 students)", [
    ("Own teacher's grade minus people's (pts)", "$+" + pc(g1[0], 1) + "$", iv(g1, 1, 100)),
    ("\\quad across the twelve judges", "$+" + pc(g2[0], 1) + "$", iv(g2, 1, 100) + DD)]),
  ("MMLU (66 pairs of twelve frontier models)", [
    ("Key wrong on joint misses (\\%)", pc(k1[0]), iv(k1, 0, 100)),
    ("\\quad with the keys our check overturned", pc(k2[0]), iv(k2, 0, 100)),
    ("Key's share of the error covariance (\\%)", pc(c1[0]), iv(c1, 0, 100)),
    ("\\quad with the overturned keys", pc(ovs[0]), iv(ovs, 0, 100)),
    ("Correlation forced by wrong keys alone", rd(f1[0]), iv(f1)),
    ("Key wrong, all twelve against it (\\%)", pc(u1[0]), iv(u1, 0, 100))]),
  ("Fourteen cleaned benchmarks (17 models)", [
    ("Flawed questions' share of covariance (\\%)", pc(ps[0], 1), iv(ps, 1, 100)),
    ("Effective number, original / cleaned", mac["cNeffOrig"] + " / " + mac["cNeffClean"], "")]),
  ("Open-ended answer grading", [
    ("Reference wrong, both graders right (\\%)", pc(ai[0], 1), iv(ai, 1, 100)),
    ("Contradictions upheld, outsiders dissent", f"{mac['aUpN']} of {mac['aUpOf']}", ""),
    ("\\quad outsiders agree", f"{mac['aNoneN']} of {mac['aNoneOf']}", f"$p={mac['aP']}$")])])
# ---------------------------------------------------------------- appendix: swap
def sub(t, d):
    for k, v in d.items(): t = t.replace("«" + k + "»", str(v))
    assert "«" not in t, re.findall(r"«[^»]*»", t)[:5]; return t
pj = SW["per_judge"]; lines = []
for x in ORDER:
    lines.append(f"{NAME[x]} & {rd(T[f'T|own|{x}'][0])} & {rd(T[f'T|unrel|{x}'][0])} & {rd(T[f'T|zown|{x}'][0])} & {100 * pj[x]['own']:.1f} & {100 * pj[x]['other']:.1f} & {100 * pj[x]['placebo']:.1f} & {rk['own_under_human'][x]} & {rk['own_under_own'][x]} & {rk['human_trained_under_judge'][x]} & {100 * rk['gain'][x]:.1f} \\\\")
tabj = "\n".join(lines)
bk = SW["judges_by_kind"]; pk = SW["placebo"]
d = dict(tabj=tabj, agOwn=pc(SW["agree_own"][0], 1), agOwnCI=iv(SW["agree_own"], 1, 100), agOther=pc(SW["agree_other"][0], 1), agPlac=pc(SW["agree_placebo"][0], 1),
         dOther=f"{100 * SW['agree_own_minus_other'][0]:.1f}", dOtherCI=iv(SW["agree_own_minus_other"], 1, 100), dOtherSer=iv(SW["agree_own_minus_other_series"], 1, 100),
         dPlac=f"{100 * SW['agree_own_minus_placebo'][0]:.1f}", dPlacCI=iv(SW["agree_own_minus_placebo"], 1, 100), dPlacSer=iv(SW["agree_own_minus_placebo_series"], 1, 100),
         teach=rd(SW["phi_teachers"][0], 3), stud=rd(SW["phi_students"][0], 3), diff=rd(SW["phi_diff"][0], 3), diffCI=iv(SW["phi_diff"], 3), r=rd(SW["phi_r"][0]), slope=rd(at["slope"][0]), icpt=rd(at["slope"][1]),
         agT=pc(SW["agree_teachers"][0], 1), agS=pc(SW["agree_students"][0], 1), agN=int(SW["agree_higher"][0]), agD=f"{100 * SW['agree_diff'][0]:.1f}", agDCI=iv(SW["agree_diff"], 1, 100),
         implied=rd((at["rel_mean"] * at["pi_mean"]) ** 0.5), own=rd(T["T|own"][0]),
         rel=rd(at["rel_mean"]), pi=rd(at["pi_mean"]), pred=rd(at["pred_mean"], 3), mae=rd(at["mae"], 3), maeraw=rd(at["mae_raw"], 3), bias=rd(abs(at["bias"]), 3), gap=pc(at["share_of_gap"]),
         okT=rd(at["one_kind"]["teachers"]), okP=rd(at["one_kind"]["pred"]), okO=rd(at["one_kind"]["obs"]), tkT=rd(at["two_kinds"]["teachers"]), tkP=rd(at["two_kinds"]["pred"]), tkO=rd(at["two_kinds"]["obs"]),
         ssT=rd(at["same_series"]["teachers"]), ssP=rd(at["same_series"]["pred"]), ssO=rd(at["same_series"]["obs"]),
         crT=rd(cr["teachers"], 3), crS=rd(cr["students"], 3), crP=rd(cr["predicted"], 3), crMae=rd(cr["mae"], 3), crN=cr["higher"], crRel=rd(cr["same_teacher"]), crAgT=pc(cr["agree_teachers"], 1), crAgS=pc(cr["agree_students"], 1),
         plL=pc(pk["all"]["labels_agree"], 1), plS=pc(pk["all"]["students_agree"], 1), plLphi=rd(pk["all"]["labels_phi"]), plSphi=rd(pk["all"]["students_phi"]), plApiL=pc(pk["API"]["labels_agree"], 1), plApiS=pc(pk["API"]["students_agree"], 1),
         plOpL=pc(pk["open"]["labels_agree"], 1), plOpS=pc(pk["open"]["students_agree"], 1), apiT=rd(bk["API"]["labels_phi"]), apiS=rd(bk["API"]["students_phi"]), opT=rd(bk["open"]["labels_phi"]), opS=rd(bk["open"]["students_phi"]),
         neffJ=rd(SW["neff_judges"][0], 2), neffJCI=iv(SW["neff_judges"], 2), neffS=rd(SW["neff_students"][0], 2), neffSCI=iv(SW["neff_students"], 2), same=rd(SW["two_students_one_teacher"]), sameAg=pc(SW["agree_two_students_one_teacher"], 1),
         first=W[nfirst], rankH=rd(rk["mean_human_trained_under_judge"], 1), ownH=rd(rk["mean_own_under_human"], 1), ownO=rd(rk["mean_own_under_own"], 2))
txt = r"""
\subsection{Agreement without a reference, students against teachers, and judges as graders}
\label{app:alike}

These analyses use the 39 students on SmolLM2-1.7B and the \swTest{} test pairs of \cref{app:swap2}; intervals resample test pairs and redraw the seeds within each cell (1{,}000 resamples), and intervals marked ``series'' are $t$-intervals across the six series.

\paragraph{Agreement without a reference.} \Cref{eq:three} separates what two models agree on from what the reference says about it, so the first result of \cref{sec:swap} can be stated with no reference at all. A student prefers the same response as its teacher on «agOwn»\% of test pairs «agOwnCI», as a judge of another series on «agOther»\%, and the student of the teacher's placebo agrees with the teacher on «agPlac»\%. The student exceeds a judge of another series by «dOther» points «dOtherCI» (series: «dOtherSer») and the placebo's student by «dPlac» points «dPlacCI» (series: «dPlacSer»), each for all twelve judges (\cref{tab:perjudge}).

\begin{table}[h]
\caption{Per judge. Error correlation (against the human vote) of a judge with its own students, of its students with judges of other series (mean), and of the judge with its placebo's student; the same three as shares of test pairs with the same preference (\%); rank among the thirteen groups of students of the judge's own students when the human vote is the reference and when the judge is, and of the human-trained students when the judge is; the gain in accuracy of the judge's students when the judge is the reference (points).}
\label{tab:perjudge}
\centering\small
\setlength{\tabcolsep}{4pt}
\begin{tabular}{@{}lccccccccccc@{}}
\toprule
 & \multicolumn{3}{c}{Error correlation} & \multicolumn{3}{c}{Agreement (\%)} & \multicolumn{3}{c}{Rank of 13} & Gain \\
\cmidrule(lr){2-4}\cmidrule(lr){5-7}\cmidrule(lr){8-10}
Judge & own & other & placebo & own & other & placebo & own, people & own, judge & human-tr., judge & (pts) \\
\midrule
«tabj»
\bottomrule
\end{tabular}
\end{table}

\paragraph{Students against teachers.} For each of the 66 pairs of judges we compare the error correlation of the two judges with the mean error correlation of their students (four pairs of students). The judges correlate «teach» on average and their students «stud», a difference of «diff» «diffCI», positive for all 66 pairs (by 0.002 for the two Phi judges, whose errors already correlate 0.79, and by at least 0.056 for the other 65); across pairs the two follow each other at $r=«r»$ (students $=«icpt»+«slope»\times$ teachers; \cref{fig:taught}b). With no reference, two judges prefer the same response on «agT»\% of pairs and their students on «agS»\% ($+«agD»$ points «agDCI»; higher for «agN» of 66 pairs). By kind of judge: two API judges «apiT», their students «apiS»; two open-weight judges «opT», their students «opS». Two students of one teacher correlate «same» and agree on «sameAg»\% of pairs.

\paragraph{Placebos.} A placebo is the human vote with independent flips, so two placebos share nothing but the human vote and, for the open-weight judges, a tilt toward the longer response. The labels of two placebos agree on «plL»\% of pairs (error correlation «plLphi») and their students on «plS»\% («plSphi»), higher for all 66 pairs; for the API judges' placebos «plApiL»\% against «plApiS»\%, and for the open-weight judges' placebos, whose ideal student is the length rule (\cref{thm:inherit}), «plOpL»\% against «plOpS»\%.

\paragraph{Correction for attenuation: an idealised case.} If a labeller's error is a tendency plus noise uncorrelated with everything else, $x=t_x+n_x$ with $\pi_x=\Var(t_x)/\Var(x)$, and a student's error is $s_x=h_xt_x+\xi$ with remainders uncorrelated with one another and with the labellers, then $\corr(s_x,s_y)=\sqrt{r_xr_y/(\pi_x\pi_y)}\,\corr(x,y)$, where $r_x$ is the error correlation of two students of $x$: Spearman's correction for attenuation \citep{spearman1904proof}, with students more alike than their teachers whenever $r>\pi$ (proof in \cref{app:proofs}). The data do not satisfy its assumptions, and we do not use it as a test. With $r_x$ from the two seeds (mean «rel») and $\pi_x$ from the fit of \cref{thm:path}(ii) in \cref{app:swap2} (mean «pi»), the formula gives «pred» for two students against «stud» observed, but the same assumptions imply a correlation of $\sqrt{r\pi}=«implied»$ between a student and its own teacher, and we observe «own»: the students' remainders are not independent of one another (they share a base model, their training pairs and what every model finds hard), which raises $r$, and the fit of $\pi$ absorbs that common part in its constants. What the data support is the regression above (slope «slope», intercept «icpt») and the comparison across base models below. By class of pair: two judges of one kind and different series, teachers «okT», students «okO»; two judges of different kinds, «tkT» and «tkO»; two judges of one series, «ssT» and «ssO».

\paragraph{Students on two base models.} The 360M students (one per judge) give pairs of students that do not share a base. Across bases two students of one teacher correlate «crRel». A 1.7B student of one judge and a 360M student of another correlate «crS», against «crT» for the two teachers (132 ordered pairs; students higher in «crN»): without a shared base, students are about as alike as their teachers. In plain agreement the cross-base students agree on «crAgS»\% of pairs and their teachers on «crAgT»\%. In this experiment the narrowing of the same-base students is therefore what a shared base, shared training pairs and a shared reference add, on top of a resemblance between teachers that is passed on almost in full.

\paragraph{Effective numbers.} On the test pairs the twelve judges have a mean error correlation of «teach» and count as «neffJ» «neffJCI» independent judges with equal votes; one 1.7B student of each has «stud» and counts as «neffS» «neffSCI».

\paragraph{Judges as graders.} With each of the thirteen labellings as the reference in turn, we rank the thirteen groups of students by accuracy (\cref{tab:perjudge}). By the human vote the human-trained students are first and the judges' own students have a mean rank of «ownH». With a judge as the reference its own students are first for «first» judges and second for the other three (mean rank «ownO»), and the human-trained students have a mean rank of «rankH».
"""
open(f"{P}/app_reframe_swap.tex", "w").write(sub(txt, d))
# ---------------------------------------------------------------- appendix: MMLU
def gr(k, g, d=1, s=100): v = MM[f"{k}|{g}"]; return f"{s * v[0]:.{d}f} {iv(v, d, s)}"
groups = [("helm70", "HELM, both below 70\\%"), ("helm7080", "HELM, both 70--80\\%"), ("helm80", "HELM, both at least 80\\%"), ("frontier", "Frontier")]
lines = []
for g, nm in groups:
    lines.append(f"{nm} & {cn['pairs'][g]} & {MM[f'both|{g}'][0]:.0f} & {100 * MM[f'same_share|{g}'][0]:.0f} & {gr('keywrong_redux', g)} & {100 * MM[f'keywrong_lo|{g}'][0]:.1f}--{100 * MM[f'keywrong_hi|{g}'][0]:.1f} & {gr('keywrong_settled', g)} \\\\")
tabw = "\n".join(lines)
ul = " & ".join(f"{MM[f'unan{k}_n'][0]:.0f}" for k in (2, 4, 6, 8, 10, 12)); uw = " & ".join(f"{100 * MM[f'unan{k}'][0]:.0f} {iv(MM[f'unan{k}'], 0, 100)}" for k in (2, 4, 6, 8, 10, 12))
d = dict(tabw=tabw, ul=ul, uw=uw, n=cn["questions"], rek=cn["rekeyed"], ov=cn["overturned"], up=cn["upheld"], open=cn["unsettled"], accLo=pc(cn["frontier_acc_orig"][0], 1), accHi=pc(cn["frontier_acc_orig"][1], 1),
         phiO=rd(MM["phi_orig"][0], 3), phiOCI=iv(MM["phi_orig"], 3), phiC=rd(MM["phi_corr"][0], 3), phiC2=rd(MM["phi_corr2"][0], 3), drop=rd(MM["phi_drop"][0], 3), dropCI=iv(MM["phi_drop"], 3),
         fR=rd(MM["forced_redux"][0], 3), fRCI=iv(MM["forced_redux"], 3), fRH=rd(MM["forced_redux_helm80"][0], 3), fRHCI=iv(MM["forced_redux_helm80"], 3), fS=rd(MM["forced_settled"][0], 3), fSCI=iv(MM["forced_settled"], 3),
         fShare=pc(MM["forced_share_redux"][0]), fShareCI=iv(MM["forced_share_redux"], 0, 100), eF=pc(MM["errflawed_redux"][0]), eS=pc(MM["errsound_redux"][0], 1), phiH=rd(MM["phi_orig_helm80"][0], 3),
         unAll=un["n"], unRek=un["rekeyed"], unHit=un["rekeyed_hit"], unSet=settled, unWrong=wrong, sameSet=pc(fr("keywrong_same_settled")[0], 1), sameRed=pc(fr("keywrong_same_redux")[0], 1))
txt = r"""
\subsection{Whose mistake: counts, forced correlation and unanimity}
\label{app:whose}

\paragraph{Jointly missed questions.} For a pair of models we count the questions that both miss by the original key and the share of these on which the key is wrong (\cref{tab:whose}). ``MMLU-Redux'' counts as wrong the «rek» keys it changed. The blind check of \cref{sec:mmlu} overturned «ov» further keys, upheld «up» and left «open» undecided; the bounds count the «open» undecided keys as all right or all wrong, and ``settled'' drops those «open» questions. When the two models give the same answer, the frontier's shares are «sameRed»\% (MMLU-Redux) and «sameSet»\% (settled). The twelve frontier models are «accLo»--«accHi»\% accurate by the original key. Intervals resample the «n» questions (1{,}000 resamples).

\begin{table}[h]
\caption{Questions that two models both miss by the original MMLU key: mean number per pair, share missed with the same answer, and share on which the key is wrong (\%; 95\% intervals over questions).}
\label{tab:whose}
\centering\small
\setlength{\tabcolsep}{5pt}
\begin{tabular}{@{}lcccccc@{}}
\toprule
 & & & & \multicolumn{3}{c}{Key wrong (\%)} \\
\cmidrule(l){5-7}
Two models & Pairs & Joint misses & Same answer (\%) & MMLU-Redux & Bounds with the check & Settled \\
\midrule
«tabw»
\bottomrule
\end{tabular}
\end{table}

\paragraph{Correlation forced by wrong keys.} Let $F$ mark the questions with a wrong key, $\eta=P(F)$, and let model $j$ have measured error rates $a_j$ on those questions and $c_j$ elsewhere, $\bar m_j$ overall. If two models err independently given $F$, their measured errors correlate $\eta(1-\eta)(a_j-c_j)(a_l-c_l)/\sqrt{\bar m_j(1-\bar m_j)\bar m_l(1-\bar m_l)}$ (\cref{cor:outgrow}). With each frontier model's own rates (on average «eF»\% of the questions with a wrong key and «eS»\% of the others are missed) this is «fR» «fRCI» for the mean frontier pair, «fShare»\% «fShareCI» of the measured «phiO»; for HELM pairs with both models at least 80\% accurate it is «fRH» «fRHCI» of «phiH». With the «ov» overturned keys counted as wrong and the «open» undecided questions dropped, the frontier's value is «fS» «fSCI». The measured correlation of the frontier pairs is «phiO» «phiOCI» by the original keys, «phiC» by MMLU-Redux's and «phiC2» with the overturned keys as well; correcting the «rek» keys lowers it by «drop» «dropCI».

\paragraph{Unanimity as an audit.} For each question we take the largest number of frontier models that give one answer that is not the original key. All twelve do so on «unAll» questions: «unRek» whose key MMLU-Redux changed (in «unHit» to the models' answer) and the 35 of \cref{tab:unanimous}. Of the «unSet» that are settled, «unWrong» have a wrong key.

\begin{table}[h]
\caption{Questions on which at least $k$ of the twelve frontier models give one answer that is not the original key (the «open» undecided questions dropped), and the share of them whose key is wrong (\%; 95\% intervals over questions).}
\label{tab:unan}
\centering\small
\begin{tabular}{@{}lcccccc@{}}
\toprule
$k$ & 2 & 4 & 6 & 8 & 10 & 12 \\
\midrule
Questions & «ul» \\
Key wrong (\%) & «uw» \\
\bottomrule
\end{tabular}
\end{table}
"""
open(f"{P}/app_reframe_mmlu.tex", "w").write(sub(txt, d))
# ---------------------------------------------------------------- Table 2 of the main text: the twelve judges, one by one
SHORT = {"C": "Claude Haiku 5.5", "CS": "Claude Sonnet 5.5", "MF": "Gemini 3.6 Flash", "ML": "Gemini 3.5 Flash-Lite", "OM": "GPT-5.4 mini", "ON": "GPT-5.4 nano", "Q7": "Qwen2.5-7B", "Q3": "Qwen2.5-3B", "P5": "Phi-3.5-mini", "P3": "Phi-3-mini", "G8": "Granite-3.1-8B", "G2": "Granite-3.1-2B"}
assert all(SHORT[x] == NAME[x] for x in ORDER), {x: NAME[x] for x in ORDER}
out = ["\\begin{tabular}{@{}l@{\\hskip 3pt}c@{\\hskip 3pt}c@{\\hskip 5pt}c@{\\hskip 3pt}c@{\\hskip 4pt}c@{}}", "\\toprule", " & \\multicolumn{2}{c}{Error corr.\\ with} & \\multicolumn{2}{c}{Rank by} & Gain \\\\", "\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}",
       "Judge & student & placebo's & people & itself & (pts) \\\\", "\\midrule"]
for i, x in enumerate(ORDER):
    if i == 6: out.append("\\addlinespace[2pt]")
    out.append(f"{NAME[x]} & {rd(T[f'T|own|{x}'][0])} & {rd(T[f'T|zown|{x}'][0])} & {rk['own_under_human'][x]} & {rk['own_under_own'][x]} & $+{100 * rk['gain'][x]:.1f}$ \\\\")
out += ["\\midrule", f"Mean & {rd(T['T|own'][0])} & {rd(T['T|zown'][0])} & {rd(rk['mean_own_under_human'], 1)} & {rd(rk['mean_own_under_own'], 1)} & $+{100 * T['gain|own'][0]:.1f}$ \\\\", "\\bottomrule", "\\end{tabular}"]
open(f"{P}/tab_judges.tex", "w").write("\n".join(out) + "\n")
assert all(T[f"T|own|{x}"][0] > T[f"T|zown|{x}"][0] for x in ORDER)
print("appendix files written")
