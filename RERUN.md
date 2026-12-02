# Rerun from a fresh copy

We copied this repository to a new folder and reran every analysis script from its own folder with `python3 -I`, one after the other, with the settings the stored outputs record (for example the number of bootstrap draws). After each run we compared every file it wrote with the file in the repository. JSON files are compared value by value, numbers to 1e-9.

Environment: Python 3.13.18, numpy 2.5.3, scipy 1.18.1, pandas 3.0.5, matplotlib 3.11.2, on Linux.

`check_paper.py` covers the next step: it regenerates the paper's macros, tables and figures from these outputs.

| Command (in its folder) | Seconds | Result | Files written |
|---|---|---|---|
| `python3 -I helm_models.py` (fix) | 0.2 | same files | `fix/helm_models.csv` |
| `python3 -I mmlu_root3.py` (fix) | 9.3 | same files | `fix/mmlu_root3.json` |
| `python3 -I plat_root2.py` (fix) | 5.8 | same files | `fix/plat_root2.json` |
| `python3 -I qa_root_r4.py` (fix) | 11.9 | same files | `fix/qa_root_r4.json` |
| `python3 -I qa_root_r5.py` (fix) | 8.3 | same files | `fix/qa_root_r5.json` |
| `python3 -I rank_flip.py` (fix) | 0.8 | same files | `fix/rank_flip.json` |
| `python3 -I mmlu_consensus.py` (fix) | 6.8 | same files | `fix/mmlu_consensus.json` |
| `python3 -I qa_mmlu_r6.py` (fix) | 5.3 | same files | `fix/qa_mmlu_r6.json` |
| `python3 -I r6_calib.py 20000` (fix) | 58.6 | same files | `fix/r6_calib.json` |
| `python3 -I v6_mmlu.py` (more/an) | 108.0 | same files | `more/an/v6_mmlu.json` |
| `python3 -I v8_unan.py` (more/an) | 0.5 | same files | `more/an/v8_unan.json` |
| `python3 -I v9_nag_bins.py` (more/an) | 0.4 | same files | `more/an/v9_nag_bins.json` |
| `python3 -I v9_unan_cov.py` (more/an) | 2.3 | same files | `more/an/v9_unan_cov.json` |
| `python3 -I v10_unan.py` (more/an) | 0.6 | same files | `more/an/v10_unan.json` |
| `python3 -I v11_mmlu.py` (more/an) | 3.6 | same files | `more/an/v11_mmlu.json` |
| `python3 -I v9_carry_tiers.py 1000` (more/an) | 5.2 | same files | `more/an/v9_carry_tiers.json` |
| `python3 -I v8_modelboot.py 1000` (more/an) | 8.0 | same files | `more/an/v8_modelboot.json` |
| `python3 -I v10_audit.py 1000` (more/an) | 84.6 | differs | `more/an/v10_audit.json` (DIFFERS : keys differ ['experts_only']) The current script also records `experts_only`, which the stored file predates; every other value is the same. |
| `python3 -I v10_audit.py 1000 --experts` (more/an) | 82.5 | same files | `more/an/v10_audit_experts.json` The current script also records `experts_only`, which the stored file predates; every other value is the same. |
| `python3 -I v10_kim_removal.py 200 101` (more/an) | 9.2 | same files | `more/an/v10_kim_removal_draws_101.json` |
| `python3 -I v10_kim_removal.py 200 102` (more/an) | 9.5 | same files | `more/an/v10_kim_removal_draws_102.json` |
| `python3 -I v10_kim_removal.py 200 103` (more/an) | 8.4 | same files | `more/an/v10_kim_removal_draws_103.json` |
| `python3 -I v10_kim_removal.py 200 104` (more/an) | 8.6 | same files | `more/an/v10_kim_removal_draws_104.json` |
| `python3 -I v10_kim_removal.py 200 105` (more/an) | 10.1 | same files | `more/an/v10_kim_removal_draws_105.json` |
| `python3 -I v10_merge.py` (more/an) | 0.1 | same files | `more/an/v10_kim_removal.json` |
| `python3 -I x6_an.py` (more/reason) | 70.7 | same files | `more/reason/x6_an.json` |
| `python3 -I x6_an12.py` (more/reason) | 74.3 | same files | `more/reason/x6_an12_low.json` |
| `python3 -I v10_rerun_check.py` (more/reason) | 1.0 | same files | `more/reason/v10_rerun_check.json` |
| `python3 -I w3_an.py 1000` (more/an) | 189.3 | same files | `more/an/w3_an.json` |
| `python3 -I m2_an.py` (more/an) | 2.1 | same files | `more/an/m2_an.json` |
| `python3 -I v6_swap.py 1000` (more/an) | 44.6 | same files | `more/an/v6_swap.json` |
| `python3 -I v61_l8.py 1000` (more/an) | 2.4 | same files | `more/an/v61_l8.json` |
| `python3 -I v61_vc.py` (more/an) | 20.3 | same files | `more/an/v61_vc.json` |
| `python3 -I v7_trend.py 1000` (more/an) | 7.9 | same files | `more/an/v7_trend.json` |
| `python3 -I v8_norm.py 1000` (more/an) | 2.3 | same files | `more/an/v8_norm.json` |
| `python3 -I v9_kin.py` (more/an) | 1.3 | same files | `more/an/v9_kin.json` |
| `python3 -I v11_dig.py 1000` (more/an) | 83.2 | same files | `more/an/v11_dig.json` |
| `python3 -I v12_recuse.py` (more/v12) | 35.8 | same files | `more/v12/v12_recuse.json` |
| `python3 -I v12_recuse_pool.py` (more/v12) | 27.5 | same files | `more/v12/v12_recuse_pool.json` |
| `python3 -I v13_aha_checks.py` (more/v13) | 1.6 | same files | `more/v13/v13_aha_checks.json` |
| `python3 -I v13_amplify.py` (more/v13) | 9.9 | same files | `more/v13/v13_amplify.json` |
| `python3 -I v13_ah_crown.py` (more/v13) | 2.8 | same files | `more/v13/v13_ah_crown.json` |
| `python3 -I v13_flip.py` (more/v13) | 1.8 | same files | `more/v13/v13_flip.json` |
| `python3 -I v13_fig1c_pool.py` (more/v13) | 23.1 | same files | `more/v13/v13_fig1c_pool.json` |
| `python3 -I v13_pubrm.py` (more/v13) | 9.8 | same files | `more/v13/v13_pubrm.json` |
| `python3 -I v13_adaptive.py` (more/v13) | 39.7 | same files | `more/v13/v13_adaptive.json` |
| `python3 -I v13_fig1.py 1000` (more/v13) | 28.3 | same files | `more/v13/v13_fig1.json` |
| `python3 -I swap2_an.py` (mark2) | 63.8 | same files | `mark2/swap2_an.json` Reads the 50 students of the second wave, listed in `mark2/wave2_students.json`, and the pilot's students; later waves added files to `out2/` that this analysis predates. |
| `python3 -I kin2.py` (mark2) | 67.6 | same files | `mark2/kin2.json` Reads the 39 students of the second wave on SmolLM2-1.7B, listed in `mark2/wave2_students.json`. |
| `python3 -I plat_build.py` (fix) | 23.2 | same files | `fix/plat_matrix.json` Downloads the Platinum Benchmarks release from the Hugging Face Hub into `fix/plat/` and `fix/plat_dl/` (not in the repository) and writes `plat_matrix.json`. |

49 of 50 runs wrote the same files as the repository holds. The notes in the table explain the others.

Not rerun: `more/v13/ah_fetch.py` downloads the public Arena-Hard-Auto verdicts; its compact copy is in `work/more/v13/pub/ah_compact/`.
