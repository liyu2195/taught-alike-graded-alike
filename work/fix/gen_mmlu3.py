"""(2026-11-23) Table of the twelve frontier models on MMLU-Redux (tab_frontier.tex) and the numbers the text quotes, from mmlu_root3.json.
usage: python3 -I gen_mmlu3.py"""
import os as _os
_R = _os.path.dirname(_os.path.abspath(__file__))
while not _os.path.exists(_os.path.join(_R, ".repo_root")) and _os.path.dirname(_R) != _R: _R = _os.path.dirname(_R)
import json
M = json.load(open((_R + "/work/fix/mmlu_root3.json"))); P = (_R + "/paper"); G = M["groups"]
t = "\\begin{tabular}{@{}llccccc@{}}\n\\toprule\nModel & Lab & Error (key) & Error (corrected) & $k$ & $q$ & $k/q$ \\\\\n\\midrule\n"; last = None
for name, v in M["models"].items():
    if last and v["lab"] != last: t += "\\addlinespace[2pt]\n"
    last = v["lab"]; t += f"{name} & {v['lab']} & {100 * (1 - v['acc_original']):.1f}\\% & {100 * (1 - v['acc_corrected']):.1f}\\% & {v['k']:.3f} & {v['q']:.3f} & {v['repeats_old_key']:.2f} \\\\\n"
t += f"\\midrule\nHELM models (median of {M['helm_n']}) & & -- & -- & -- & -- & {M['helm_median_repeat']:.2f} \\\\\n\\bottomrule\n\\end{{tabular}}\n"; open(f"{P}/tab_frontier.tex", "w").write(t); print(t)
for g, v in G.items(): print(f"{g:44s} {v['pairs']:5d}  observed {100 * v['observed'][0]:.1f} [{100 * v['observed'][1]:.1f}, {100 * v['observed'][2]:.1f}]  formula {100 * v['predicted'][0]:.1f}  two-class {100 * v['two_class']:.1f} | out of sample {100 * M['out_of_sample']['groups'][g]['observed']:.1f} vs {100 * M['out_of_sample']['groups'][g]['predicted']:.1f} | contested dropped {100 * M['contested_dropped'][g]:.1f}, old key right {100 * M['contested_old_key_right'][g]:.1f}")
for k, v in M["scalars"].items(): print(f"{k:40s} {v}")
print("out of sample r", M["out_of_sample"]["r"], "| sign", M["sign"], "| attractor", M["attractor_r"], "| opus-fable", M["opus_fable"], "| phase", {k: v for k, v in M["phase"].items() if k != "bins"}, "| models", M["n_models"], "pairs", M["n_pairs"], "| top", M["top_n"])
rep = [v["repeats_old_key"] for v in M["models"].values()]; print("repeat range frontier:", min(rep), max(rep), sorted(round(x, 2) for x in rep)); print("accuracy range (corrected):", min(v["acc_corrected"] for v in M["models"].values()), max(v["acc_corrected"] for v in M["models"].values()))
print("unparsed:", {k: v["n_unparsed"] for k, v in M["models"].items()})
