"""(2026-11-25) Figure 4 of version 14.3: the law in one picture. Every plotted value is read from a stored analysis file, and each is checked
against the macro the text already prints.
  (a) keys:     share of two models' error covariance that correcting the experts' 85 keys removes, by group of models
                (an/v10_kim_removal.json; intervals resample models and questions; macros VremHelmLowD, VremHelmMidD, VremHelmTopD, VremFrontD);
  (b) teachers: of a student's errors, the share its teacher makes too, for the six judges with students on all four bases, bases in the
                order of their students' accuracy, with the students of human votes on the same bases (an/v7_trend.json; Table tab:trend;
                macros VtrShareS/T/O/L, VtrHshareT/O/L);
  (c) graders:  the teacher's grade of its own students minus the human vote's, same judges and bases (an/v7_trend.json; VgainSixT, VgainSixL).
Style and colours as Figures 1-3 (make_figs13.py): orange = the party's own part, gray = control.
usage: python3 -I make_fig_law.py <paper source folder>"""
import os as _os
_R = _os.path.dirname(_os.path.abspath(__file__))
while not _os.path.exists(_os.path.join(_R, ".repo_root")) and _os.path.dirname(_R) != _R: _R = _os.path.dirname(_R)
import sys, json, re, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
SRC = sys.argv[1]; O = f"{SRC}/figs"; A = (_R + "/work/more/an")
INK = "#0b0b0b"; INK2 = "#52514e"; GRID = "#dddcd8"; ORANGE = "#eb6834"; GRAY = "#8a8984"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK,
                     "axes.linewidth": 0.6, "xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "axes.labelsize": 7, "axes.titlesize": 7.5, "legend.fontsize": 6.5,
                     "pdf.fonttype": 42, "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white"})
mac = {}
for f in ("nums_v6", "nums_v10", "nums_v13", "nums_v13b", "nums_v132"):
    try:
        for k, v in re.findall(r"\\newcommand\{\\([A-Za-z]+)\}\{(.*)\}\s*$", open(f"{SRC}/{f}.tex").read(), re.M): mac[k] = v
    except FileNotFoundError: pass
def clean(ax):
    for s in ("top", "right"): ax.spines[s].set_visible(False)
    ax.grid(axis="y", color=GRID, lw=0.5); ax.set_axisbelow(True); ax.tick_params(length=2, width=0.5)
def ebar(ax, x, v, c, **kw):
    ax.errorbar(x, v, yerr=[[a - lo for a, (lo, hi) in zip(v, c)], [hi - a for a, (lo, hi) in zip(v, c)]], fmt="none", ecolor=INK, elinewidth=0.6, capsize=1.2, **kw)

K = json.load(open(f"{A}/v10_kim_removal.json")); ke, kc = K["est"], K["ci"]
G = [("helm70", "<70%", "VremHelmLowD"), ("helm7080", "70–80%", "VremHelmMidD"), ("helm80", ">80%", "VremHelmTopD"), ("frontier", "frontier", "VremFrontD")]
ka = [100 * ke[f"removed|{g}"] for g, _, _ in G]; kci = [[100 * v for v in kc[f"removed|{g}"]] for g, _, _ in G]
for v, (_, _, m) in zip(ka, G): assert f"{v:.1f}" == mac[m], (m, v, mac[m])
T = json.load(open(f"{A}/v7_trend.json")); te, tc = T["est"], T["ci"]
B = [("S", "Smol\n360M", "S"), ("T", "Smol\n1.7B", "T"), ("O", "OLMo\n1B", "O"), ("L8", "Llama\n8B", "L")]
acc = [te[f"acc|{b}|six"] for b, _, _ in B]; assert acc == sorted(acc), acc          # bases in the order of their students' accuracy
own = [te[f"share|{b}|six"] for b, _, _ in B]; ownc = [tc[f"share|{b}|six"] for b, _, _ in B]
hum = [te[f"hshare|{b}|six"] for b, _, _ in B[1:]]; humc = [tc[f"hshare|{b}|six"] for b, _, _ in B[1:]]
gain = [te[f"gain|{b}|six"] for b, _, _ in B]; gainc = [tc[f"gain|{b}|six"] for b, _, _ in B]
for v, (_, _, s) in zip(own, B): assert f"{v:.0f}" == mac[f"VtrShare{s}"], (s, v)
for v, (_, _, s) in zip(hum, B[1:]): assert f"{v:.0f}" == mac[f"VtrHshare{s}"], (s, v)
assert f"{gain[1]:.1f}" == mac["VgainSixT"] and f"{gain[3]:.1f}" == mac["VgainSixL"], (gain, mac["VgainSixT"], mac["VgainSixL"])

Wd, Hd = 3.25, 2.22; fig = plt.figure(figsize=(Wd, Hd)); box = lambda x, y, w, h: fig.add_axes([x / Wd, y / Hd, w / Wd, h / Hd])
# (a) keys: the three groups of earlier models joined, the frontier apart (as in Figure 1a)
ax = box(0.40, 1.44, 2.75, 0.56); x = np.arange(4)
ax.plot(x[:3], ka[:3], "o-", color=ORANGE, ms=3.4, lw=1.1, zorder=3); ax.plot(x[3:], ka[3:], "o", color=ORANGE, ms=3.4, zorder=3)
ebar(ax, x, ka, kci, zorder=4)
for xi, v, (lo, hi) in zip(x, ka, kci):
    if xi < 3: ax.text(xi, hi + 1.6, f"{v:.1f}", ha="center", va="bottom", fontsize=6.5, color=INK)
    else: ax.text(xi - 0.09, v, f"{v:.1f}", ha="right", va="center", fontsize=6.5, color=INK)
ax.axvline(2.5, color=GRID, lw=0.8, ls=(0, (2, 2)), zorder=1)
ax.set_xticks(x); ax.set_xticklabels([l for _, l, _ in G]); ax.set_xlim(-0.4, 3.4); ax.set_ylim(0, 36); ax.set_yticks([0, 10, 20, 30])
ax.set_yticklabels(["0", "10", "20", "30%"])
ax.text(1, -0.33, "earlier models (HELM), by accuracy", ha="center", va="top", fontsize=6.5, color=INK, transform=ax.get_xaxis_transform())
ax.set_title("(a) Keys: shared error removed by correcting the key (%)", loc="left", pad=3, x=-0.135, fontsize=7); clean(ax)
# (b) teachers
ax = box(0.36, 0.30, 1.14, 0.62); x = np.arange(4)
ax.plot(x, own, "o-", color=ORANGE, ms=3.2, lw=1.1, zorder=3, label="own student")
ax.plot(x[1:], hum, "s--", color=GRAY, ms=2.8, lw=1.0, zorder=2, label="student of\nhuman votes")
ebar(ax, x, own, ownc, zorder=4); ebar(ax, x[1:], hum, humc, zorder=4)
ax.text(0, ownc[0][1] + 1.2, f"{own[0]:.0f}", ha="center", va="bottom", fontsize=6.5, color=INK)
ax.text(3 - 0.14, own[3], f"{own[3]:.0f}", ha="right", va="center", fontsize=6.5, color=INK)
ax.set_xticks(x); ax.set_xticklabels([l for _, l, _ in B]); ax.set_xlim(-0.35, 3.35); ax.set_ylim(28, 72); ax.set_yticks([30, 40, 50, 60, 70])
ax.set_yticklabels(["30", "40", "50", "60", "70%"])
h = ax.get_legend_handles_labels()
l1 = ax.legend(h[0][:1], h[1][:1], frameon=False, loc="upper left", handlelength=1.5, handletextpad=0.35, borderpad=0.0, bbox_to_anchor=(-0.02, 1.04))
ax.add_artist(l1)
ax.legend(h[0][1:], h[1][1:], frameon=False, loc="lower right", handlelength=1.5, handletextpad=0.35, borderpad=0.0, bbox_to_anchor=(1.0, 0.0))
ax.set_title("(b) Teachers: % of a student's\nerrors the judge makes too", loc="left", pad=3, x=-0.29, fontsize=7); clean(ax)
# (c) graders
ax = box(2.01, 0.30, 1.14, 0.62)
ax.plot(x, gain, "o-", color=ORANGE, ms=3.2, lw=1.1, zorder=3); ebar(ax, x, gain, gainc, zorder=4)
ax.text(0, gainc[0][1] + 0.25, f"{gain[0]:.1f}", ha="center", va="bottom", fontsize=6.5, color=INK)
ax.text(3 - 0.14, gain[3], f"{gain[3]:.1f}", ha="right", va="center", fontsize=6.5, color=INK)
ax.set_xticks(x); ax.set_xticklabels([l for _, l, _ in B]); ax.set_xlim(-0.35, 3.35); ax.set_ylim(7, 15); ax.set_yticks([8, 10, 12, 14])
ax.set_title("(c) Graders: a judge's credit\nto its own students (points)", loc="left", pad=3, x=-0.25, fontsize=7); clean(ax)
fig.savefig(f"{O}/fig4_law.pdf"); fig.savefig(f"{O}/fig4_law.png", dpi=300); plt.close(fig)
print("wrote fig4_law; keys", [round(v, 1) for v in ka], "own", [round(v, 1) for v in own], "human", [round(v, 1) for v in hum], "gain", [round(v, 1) for v in gain])
