"""(2026-11-25) Figure 3 of version 11 (panels a and b as in version 9; panel c new), drawn at printed size (no text below 7 pt). Every plotted value is read from a stored analysis file.
fig1_v9  (one column)  (a) the twelve frontier models' MMLU error covariance by how many of them agree on one answer against the key, split by
                           what is known of the key (an/v9_nag_bins.json);
                       (b) questions two models both miss, per pair, by group of models: those whose key MMLU-Redux's experts corrected and the
                           others; models and questions resampled (an/v8_modelboot.json);
                       (c) error correlation of a student with its teacher and of the placebo's student with the same judge, by base (an/w3_an.json).
fig2_v9  (one column)  (a) share of the questions whose key the experts corrected, among those on which at least k frontier models agree against
                           the key (an/v8_unan.json; counts from an/v6_mmlu.json);
                       (b) the 35 unanimous questions the experts left unchanged, by the blind crowd check and by published sources (an/v6_mmlu.json).
fig3_v9  (two columns) (a) each judge: error correlation with its own student and with its placebo's student, on three bases (an/w3_an.json);
                       (b) a student's error correlation with each judge by the tie of its teacher to that judge, SmolLM2-1.7B (an/v9_kin.json);
                       (c) rank of each judge's students among the thirteen groups by the human vote and by the judge (an/v6_swap.json).
Colours as in version 7 (validated): blue #2a78d6, orange #eb6834, grays.   usage: python3 -I make_figs9.py [figs folder] [1 2 3]"""
import os as _os
_R = _os.path.dirname(_os.path.abspath(__file__))
while not _os.path.exists(_os.path.join(_R, ".repo_root")) and _os.path.dirname(_R) != _R: _R = _os.path.dirname(_R)
import sys, json, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
O = sys.argv[1] if len(sys.argv) > 1 else (_R + "/paper/figs"); A = (_R + "/work/more/an")
INK = "#0b0b0b"; INK2 = "#52514e"; GRID = "#dddcd8"; BLUE, ORANGE = "#2a78d6", "#eb6834"; LIGHT = "#c9c8c3"; BLUE2 = "#9cc3ee"; GRAY = "#8a8984"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7.5, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK,
                     "axes.linewidth": 0.6, "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.labelsize": 7.5, "axes.titlesize": 8, "legend.fontsize": 7,
                     "pdf.fonttype": 42, "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white"})
MM = json.load(open(f"{A}/v6_mmlu.json")); mn = MM["counts"]
W3 = json.load(open(f"{A}/w3_an.json")); we, wc = W3["est"], W3["ci"]; SW = json.load(open(f"{A}/v6_swap.json")); se = SW["est"]
J = ["C", "CS", "MF", "ML", "OM", "ON", "Q7", "Q3", "P5", "P3", "G8", "G2"]
def clean(ax, grid="y"):
    for s in ("top", "right"): ax.spines[s].set_visible(False)
    if grid: ax.grid(axis=grid, color=GRID, lw=0.5)
    ax.set_axisbelow(True); ax.tick_params(length=2, width=0.5)
def save(fig, name):
    fig.savefig(f"{O}/{name}.pdf"); fig.savefig(f"{O}/{name}.png", dpi=200); plt.close(fig); print("wrote", name)
def ebar(ax, x, v, c, **kw):
    ax.errorbar(x, v, yerr=[[a_ - c_[0] for a_, c_ in zip(v, c)], [c_[1] - a_ for a_, c_ in zip(v, c)]], fmt="none", ecolor=INK, elinewidth=0.7, **kw)
which = {"3"}
if "3" in which:
    Wd, Hd = 6.75, 2.20; fig = plt.figure(figsize=(Wd, Hd)); box = lambda x, y, w, h: fig.add_axes([x / Wd, y / Hd, w / Wd, h / Hd])
    # (a) per judge: own student against placebo's student, three bases
    ax = box(0.55, 0.50, 1.78, 1.30); bases = [("T", "SmolLM2-1.7B"), ("O", "OLMo-2-1B"), ("L8", "Llama-3.1-8B")]
    for i, (b, nm) in enumerate(bases):
        jj = [x_ for x_ in J if f"{b}|own|{x_}" in we and f"{b}|placebo|{x_}" in we]; off = np.linspace(-0.30, 0.30, len(jj))
        for o_, x_ in zip(off, jj):
            ax.plot([i + o_, i + o_], [we[f"{b}|placebo|{x_}"], we[f"{b}|own|{x_}"]], "-", color=GRID, lw=0.9, zorder=1)
            ax.plot(i + o_, we[f"{b}|placebo|{x_}"], "o", color=GRAY, ms=2.6, mew=0, zorder=2, label="the placebo's student" if (i == 0 and x_ == jj[0]) else None)
            ax.plot(i + o_, we[f"{b}|own|{x_}"], "o", color=BLUE, ms=2.8, mew=0, zorder=3, label="its own student" if (i == 0 and x_ == jj[0]) else None)
    ax.set_xticks(range(3)); ax.set_xticklabels(["SmolLM2\n1.7B", "OLMo-2\n1B", "Llama-3.1\n8B"]); ax.set_xlim(-0.5, 2.5); ax.set_ylim(-0.02, 0.82); ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8])
    ax.set_ylabel("error correlation\nwith the judge")
    ax.legend(frameon=False, loc="upper left", handlelength=0.8, handletextpad=0.3, borderpad=0.1, labelspacing=0.2, bbox_to_anchor=(-0.02, 1.04))
    ax.set_title("(a) Every judge passes on its errors", loc="left", x=-0.22, pad=6); clean(ax)
    # (b) by the tie of the teacher to the judge, SmolLM2-1.7B
    K = json.load(open(f"{A}/v9_kin.json")); ke, kp = K["est"], K["per_judge"]; C = [("own", "its\nteacher"), ("partner", "series\npartner"), ("kind", "same\ngroup"), ("otherkind", "other\ngroup")]
    ax = box(2.82, 0.50, 1.55, 1.30); x = np.arange(4); wb = 0.36
    for off, who, col, lab in ((-0.19, "judge", BLUE, "students of the judges"), (0.19, "placebo", LIGHT, "students of the placebos")):
        vv = [ke[f"T|{who}|{c}"] for c, _ in C]; ax.bar(x + off, vv, width=wb, color=col, label=lab, zorder=2)
        for xi, (c, _) in zip(x, C):
            pj = list(kp[f"T|{who}|{c}"].values()); ax.plot(xi + off + np.linspace(-0.10, 0.10, len(pj)), pj, "o", ms=1.6, mew=0, color=INK2, alpha=0.75, zorder=3)
    ax.set_xticks(x); ax.set_xticklabels([l for _, l in C]); ax.set_ylim(0, 0.82); ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8]); ax.set_ylabel("error correlation\nwith the judge")
    ax.legend(frameon=False, loc="upper right", handlelength=0.8, handletextpad=0.3, borderpad=0.1, labelspacing=0.2, bbox_to_anchor=(1.03, 1.04))
    ax.set_title("(b) By tie to the teacher", loc="left", x=-0.27, pad=6); clean(ax)
    # (c) thirteen graders rank thirteen groups of students (SmolLM2-1.7B); own students outlined
    from matplotlib.colors import LinearSegmentedColormap
    DG = json.load(open(f"{A}/v11_dig.json"))["T"]["graders"]["rank_matrix"]
    ORD = ["C", "CS", "MF", "ML", "OM", "ON", "Q7", "Q3", "P5", "P3", "G8", "G2", "H"]
    LBL = {"C": "Haiku", "CS": "Sonnet", "MF": "Flash", "ML": "F-Lite", "OM": "mini", "ON": "nano", "Q7": "Qwen7B", "Q3": "Qwen3B", "P5": "Phi3.5", "P3": "Phi3", "G8": "Gran8B", "G2": "Gran2B", "H": "people"}
    Mx = np.array([[DG[g][s_] for s_ in ORD] for g in ORD], float)
    cm = LinearSegmentedColormap.from_list("rank", ["#0d3a73", BLUE, "#9cc3ee", "#f3f7fc"])
    ax = box(5.02, 0.50, 1.30, 1.30); ax.imshow(Mx, cmap=cm, vmin=1, vmax=13, aspect="auto", interpolation="nearest")
    for i in range(13): ax.add_patch(Rectangle((i - 0.5, i - 0.5), 1, 1, fill=False, ec=ORANGE, lw=1.1))
    ax.set_xticks(range(13)); ax.set_xticklabels([LBL[x_] for x_ in ORD], rotation=90, fontsize=6.5); ax.set_yticks(range(13)); ax.set_yticklabels([LBL[x_] for x_ in ORD], fontsize=6.5)
    ax.tick_params(length=0, pad=1.5); [ax.spines[s_].set_visible(False) for s_ in ax.spines]
    ax.set_xlabel("students of", labelpad=1, fontsize=7); ax.set_ylabel("graded by", labelpad=1, fontsize=7)
    cax = box(6.40, 0.62, 0.07, 1.06); cb = fig.colorbar(plt.cm.ScalarMappable(cmap=cm, norm=plt.Normalize(1, 13)), cax=cax); cb.set_ticks([1, 7, 13]); cb.ax.invert_yaxis()
    cb.ax.tick_params(labelsize=6.5, length=1.5, width=0.4, pad=1); cb.outline.set_linewidth(0.4); cb.set_label("rank", fontsize=6.5, labelpad=1)
    ax.set_title("(c) Whoever grades, wins", loc="left", x=-0.42, pad=6)
    save(fig, "fig3_v11")
