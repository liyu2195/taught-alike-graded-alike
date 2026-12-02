# Index: where each number, table and figure comes from

The paper's numbers are LaTeX macros (`paper/nums*.tex`). Scripts write the macros, the number-dense tables and the figures from the analysis outputs in `work/`. Paths below are relative to `work/` for scripts and inputs, and to `paper/` for paper files.

## Paper files and the scripts that write them

| Script | Writes (in `paper/`) | Reads (analysis outputs and data in `work/`) |
|---|---|---|
| `fix/gen_mmlu3.py` | `tab_frontier.tex` | `fix/mmlu_root3.json` |
| `fix/gen_mmlu_more.py` | `nums_m.tex` | `fix/mmlu_audit.json`, `fix/mmlu_consensus.json`, `fix/mmlu_frontier_lab.json`, `fix/mmlu_root3.json`, `fix/qa_mmlu_r6.json`, `fix/r6_calib.json` |
| `fix/gen_r5.py` | `tab_readings.tex`, `tab_ten.tex` | `fix/qa_root_r4.json`, `fix/qa_root_r5.json` |
| `mark2/swap2_tex.py` | `nums.tex`, `tab_sw2classes.tex`, `tab_sw2judges.tex`, `tab_sw2students.tex` | `mark2/jury12.json`, `mark2/kin2.json`, `mark2/swap2_an.json`, `mark2/swap2_kind.json` |
| `more/an/gen_v10.py` | `nums_v10.tex` | `mark2/kin2.json`, `more/an/v10_kim_removal.json`, `more/an/v10_rb_loop.json`, `more/an/v7_trend.json` |
| `more/an/gen_v10_app.py` | `nums_v10a.tex`, `tab_phi10.tex`, `tab_unan10.tex`, `tab_whose10.tex` | `mark2/kin2.json`, `more/an/v10_audit_experts.json`, `more/an/v10_rb_loop.json`, `more/an/v10_unan.json`, `more/an/v6_mmlu.json`, `more/an/v6_swap.json` |
| `more/an/gen_v11.py` | `nums_v11.tex`, `tab_graders11.tex`, `tab_matched11.tex` | `more/an/v11_dig.json`, `more/an/v11_mmlu.json`, `more/an/v6_swap.json` |
| `more/an/gen_v11b.py` | `nums_v11b.tex`, `tab_public11.tex` | `fix/ceiling.json`, `fix/mmlu_family.json`, `fix/plat_root2.json`, `fix/rb_evlevel.json`, `fix/rb_extra.json`, `fix/rb_price2.json`, `more/an/v11_amp.json`, `more/an/v11_dig.json` |
| `more/an/gen_v7.py` | `nums_v6.tex`, `tab_judges6.tex`, `tab_l8.tex`, `tab_reason.tex`, `tab_reasonacc.tex`, `tab_sources.tex`, `tab_trend.tex`, `tab_vc.tex`, `tab_w3api.tex`, `tab_w3bases.tex`, `tab_w3grader.tex`, `tab_w3two.tex` | `mark2/out2/L8_CS_s1.json`, `mark2/out2/L8_G8_s1.json`, `mark2/out2/L8_H_s1.json`, `mark2/out2/L8_MF_s1.json`, `mark2/out2/L8_OM_s1.json`, `mark2/out2/L8_P5_s1.json`, `mark2/out2/L8_Q7_s1.json`, `mark2/out2/L8_zCS_s1.json`, `mark2/out2/L8_zG8_s1.json`, `mark2/out2/L8_zMF_s1.json`, `mark2/out2/L8_zOM_s1.json`, `mark2/out2/L8_zP5_s1.json` and 144 more |
| `more/an/gen_v8.py` | `nums_v8.tex` | `more/an/v6_mmlu.json`, `more/an/v7_trend.json`, `more/an/v8_extra.json`, `more/an/v8_modelboot.json`, `more/an/v8_norm.json`, `more/an/v8_unan.json`, `more/reason/x6_an12_low.json` |
| `more/an/gen_v9.py` | `nums_v9.tex`, `tab_norm9.tex` | `more/an/v61_l8.json`, `more/an/v6_swap.json`, `more/an/v8_norm.json`, `more/an/v9_carry_tiers.json`, `more/an/v9_kin.json`, `more/an/v9_unan_cov.json` |
| `more/an/make_figs11.py` | `figs/fig3_v11.pdf` | `more/an/v11_dig.json`, `more/an/v6_mmlu.json`, `more/an/v6_swap.json`, `more/an/v9_kin.json`, `more/an/w3_an.json` |
| `more/an/make_figs11_root.py` | `figs/fig4_root.pdf` | `fix/ceiling.json`, `fix/mmlu_consensus.json`, `fix/mmlu_root3.json`, `fix/plat_root2.json`, `fix/qa_mmlu_r6.json`, `fix/qa_root_r4.json`, `fix/qa_root_r5.json`, `fix/r6_calib.json`, `fix/rb_evlevel.json`, `fix/rb_extra.json`, `fix/rb_price2_rows.csv`, `story/lineage_fit.json` and 1 more |
| `more/an/make_figs7.py` | `figs/fig3_teachers.pdf` | `fix/plat_root2.json`, `mark/data/pairs.jsonl`, `mark2/labels2/CS_0of1.jsonl`, `mark2/labels2/CSb_0of1.jsonl`, `mark2/labels2/C_0of1.jsonl`, `mark2/labels2/Cb_0of1.jsonl`, `mark2/labels2/G2_0of1.jsonl`, `mark2/labels2/G8_0of1.jsonl`, `mark2/labels2/L_0of1.jsonl`, `mark2/labels2/MF_0of1.jsonl`, `mark2/labels2/MFb_0of1.jsonl`, `mark2/labels2/ML_0of1.jsonl` and 201 more |
| `more/v12/gen_v12.py` | `nums_v12.tex`, `tab_recuse12.tex` | `fix/mmlu_root3.json`, `mark2/jury12.json`, `more/v12/v12_inherit.json`, `more/v12/v12_parity.json`, `more/v12/v12_recuse.json`, `more/v12/v12_recuse_pool.json`, `story/lineage_nn.json` |
| `more/v13/gen_v13.py` | `nums_v13.tex` | `more/v13/v13_fig1.json`, `more/v13/v13_fig1c_pool.json`, `more/v13/v13_within.json` |
| `more/v13/gen_v132.py` | `nums_v132.tex`, `tab_flip132.tex` | `more/v13/v13_aha_checks.json`, `more/v13/v13_amplify.json`, `more/v13/v13_flip.json`, `more/v13/v13_recuse_free.json` |
| `more/v13/gen_v133.py` | `nums_v133.tex`, `tab_recpub133.tex` | `more/v13/v13_pubrm.json` |
| `more/v13/gen_v13b.py` | `nums_v13b.tex` | `more/v13/v13_adaptive.json`, `more/v13/v13_ah.json`, `more/v13/v13_ah_crown.json`, `more/v13/v13_recuse_free.json`, `more/v13/v13_recuse_stress.json` |
| `more/v13/gen_v13b_tabs.py` | `tab_recfree13.tex` | `more/v12/v12_recuse.json`, `more/v13/v13_adaptive.json`, `more/v13/v13_ah_crown.json`, `more/v13/v13_recuse_free.json`, `more/v13/v13_recuse_stress.json` |
| `more/v13/make_figs13.py` | `figs/fig1_v13.pdf`, `figs/fig2_v13.pdf` | `more/an/v11_dig.json`, `more/an/v6_mmlu.json`, `more/an/v8_modelboot.json`, `more/an/v8_unan.json`, `more/an/v9_nag_bins.json`, `more/an/w3_an.json`, `more/v13/v13_fig1.json`, `more/v13/v13_fig1c_pool.json` |
| `more/v14/make_fig_law.py` | `figs/fig4_law.pdf` | `more/an/v10_kim_removal.json`, `more/an/v7_trend.json` |
| `reframe/gen_reframe.py` | `nums_r.tex` | `fix/ceiling.json`, `fix/mmlu_audit.json`, `fix/mmlu_consensus.json`, `fix/mmlu_family.json`, `fix/mmlu_root3.json`, `fix/plat_root2.json`, `fix/qa_mmlu_r6.json`, `fix/qa_root_r4.json`, `fix/qa_root_r5.json`, `fix/rb_evlevel.json`, `fix/rb_extra.json`, `fix/rb_price2.json` and 6 more |

Run order for a full regeneration: see `regenerate_paper.sh`. Tables `tab_examples8.tex` (Table 1) and `tab_ledger131.tex` (Table 3) are written by hand from macros and the sources; the appendix prose files are written by hand.

## Analysis scripts

| Script | What it computes | Writes |
|---|---|---|
| `fix/helm_models.py` | The 79 HELM models of the MMLU analyses with their lab and series, derived from the model names exactly as mmlu_family.py derives them, and their accuracy on the 5,406 qu | `helm_models.csv` |
| `fix/mmlu_consensus.py` | Where the frontier's shared error sits on MMLU-Redux: | `mmlu_consensus.json` |
| `fix/mmlu_root3.py` | The root on MMLU with frontier models of three labs. | `mmlu_root3.json` |
| `fix/plat_build.py` | Platinum benchmarks (Vendrow et al., 2025): |  |
| `fix/plat_root2.py` | The root across eight labs: | `plat_root2.json` |
| `fix/plat_safe.py` | Read the platinum-benchmark response caches (pickles) without executing anything from them: |  |
| `fix/qa_mmlu_r6.py` | Round 6 of the human check: | `qa_mmlu_r6.json` |
| `fix/qa_root_r4.py` | The root on answer grading without the circular step. | `qa_root_r4.json` |
| `fix/qa_root_r5.py` | Round 5 of the human check: | `qa_root_r5.json` |
| `fix/r6_calib.py` | A calibrated reading of Connect round 6 (the 35 MMLU-Redux questions with an unchanged key on which all twelve frontier models choose the same other option). | `r6_calib.json` |
| `fix/rank_flip.py` | What the key's errors do to a leaderboard. | `rank_flip.json` |
| `mark2/kin2.py` | Kinship correction of a judge-scored leaderboard, second wave: | `kin2.json` |
| `mark2/swap2_an.py` | The labeller-swap experiment, second wave: | `swap2_an.json` |
| `more/an/m2_an.py` | M2: | `an/m2_an.json` |
| `more/an/v10_audit.py` | Version 10: | `an/v10_audit_experts.json` |
| `more/an/v10_kim_removal.py` | Version 10 candidates. | `an/v10_kim_removal_draws_<seed>.json; v10_merge.py merges the draws` |
| `more/an/v10_merge.py` | Merges the bootstrap draws of v10_kim_removal.py (seeds 101-105, 200 draws each) into an/v10_kim_removal.json (estimate and 95% intervals over 1,000 draws th |  |
| `more/an/v10_unan.py` | Version 10: | `an/v10_unan.json` |
| `more/an/v11_dig.py` | Version 11: | `an/v11_dig.json` |
| `more/an/v11_mmlu.py` | Version 11, MMLU: | `an/v11_mmlu.json` |
| `more/an/v61_l8.py` | Version 6.1 of the paper: | `an/v61_l8.json` |
| `more/an/v61_vc.py` | Version 6.1 of the paper: | `an/v61_vc.json` |
| `more/an/v6_mmlu.py` | Version 6 of the paper: | `an/v6_mmlu.json` |
| `more/an/v6_swap.py` | Version 6 of the paper: | `an/v6_swap.json` |
| `more/an/v7_trend.py` | Version 7 of the paper: | `an/v7_trend.json` |
| `more/an/v8_modelboot.py` | Version 8.1: | `an/v8_modelboot.json` |
| `more/an/v8_norm.py` | Version 8.1: | `an/v8_norm.json` |
| `more/an/v8_unan.py` | Version 8: | `an/v8_unan.json` |
| `more/an/v9_carry_tiers.py` | Version 9: | `an/v9_carry_tiers.json` |
| `more/an/v9_kin.py` | Version 9: | `an/v9_kin.json` |
| `more/an/v9_nag_bins.py` | Version 9, Figure 1a: | `an/v9_nag_bins.json` |
| `more/an/v9_unan_cov.py` | Version 9: | `an/v9_unan_cov.json` |
| `more/an/w3_an.py` | Wave 3 of the labeller swap: | `an/w3_an.json` |
| `more/reason/v10_rerun_check.py` | Version 10: |  |
| `more/reason/x6_an.py` | X6: |  |
| `more/reason/x6_an12.py` | X6: |  |
| `more/v12/v12_recuse.py` | Version 12: | `v12/v12_recuse.json` |
| `more/v12/v12_recuse_pool.py` | Pooled interval for recusal (v12_recuse.py): | `v12/v12_recuse_pool.json` |
| `more/v13/ah_fetch.py` | Fetch Arena-Hard-Auto v0.1 judgments (public, lmarena-ai/arena-hard-auto on Hugging Face) for the models judged by at least three of its five judges, keep on |  |
| `more/v13/v13_adaptive.py` | Adaptive recusal, label-free and provenance-free, in three settings, with intervals that redo every step. | `v13/v13_adaptive.json` |
| `more/v13/v13_ah_crown.py` | The crown in public verdicts: | `v13/v13_ah_crown.json` |
| `more/v13/v13_aha_checks.py` | Two candidate 'aha' results checked on the stored swap data (CPU only), after Liang asked whether the paper lacks an aha. | `v13/v13_aha_checks.json` |
| `more/v13/v13_amplify.py` | Do students agree more than their teachers only because they share a base? For each pair of judges, the share of test pairs on which the two judges prefer th | `v13/v13_amplify.json` |
| `more/v13/v13_fig1.py` | Version 13, intervals for Figure 1 (b) and (c), CPU only, from the stored swap students. | `v13/v13_fig1.json` |
| `more/v13/v13_fig1c_pool.py` | Version 13, Figure 1(c): | `v13/v13_fig1c_pool.json` |
| `more/v13/v13_flip.py` | The rank flip for v13.2's Section 5: |  |
| `more/v13/v13_pubrm.py` | Recusal on public reward models (forecast: | `v13/v13_pubrm.json` |
