"""(2026-11-25) Main-text figures of version 13. Every plotted value is read from a stored analysis file.
fig1_v13  (one column)  one panel per party to a shared error:
                        (a) keys: mean error correlation of pairs of models by group, by MMLU's key and by the experts' key
                            (an/v6_mmlu.json; intervals resample questions);
                        (b) teachers: error correlation with a judge of its own student, of the student of the judge most like it, and of the
                            student of its placebo, by base (an/w3_an.json; most-like judge: an/v11_dig.json, intervals v13/v13_fig1.json);
                        (c) graders: rank correlation with the human vote's order of the groups of students, mean over the three bases with
                            human-vote students, for one judge (mean over judges), all judges averaged and judges recused by group, with each
                            base as a dot and the best single judge (picked with the human labels) as a dashed line (v13/v13_fig1c_pool.json).
fig2_v13  (one column)  (a) where the frontier models' shared errors lie (an/v9_nag_bins.json), (b) agreement against the key flags wrong keys
                            (an/v8_unan.json), (c) questions two models both miss, per pair, on the experts' wrong keys and on the other questions,
                            on a linear axis (an/v8_modelboot.json; intervals resample models and questions).
Colours, one meaning across Figure 1: orange = as measured (MMLU's key, a judge's own student, one judge), blue = corrected (the experts' key,
recused judges), grays = controls. Blue #2a78d6 and orange #eb6834 are the validated pair of version 12 (dataviz validator: all checks pass).
usage: python3 -I make_figs13.py [figs folder]"""
import os as _os
_R = _os.path.dirname(_os.path.abspath(__file__))
while not _os.path.exists(_os.path.join(_R, ".repo_root")) and _os.path.dirname(_R) != _R: _R = _os.path.dirname(_R)
import sys, json, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
O = sys.argv[1] if len(sys.argv) > 1 else (_R + "/paper/figs"); A = (_R + "/work/more/an"); V = (_R + "/work/more/v13")
INK = "#0b0b0b"; INK2 = "#52514e"; GRID = "#dddcd8"; BLUE, ORANGE = "#2a78d6", "#eb6834"; LIGHT = "#c9c8c3"; BLUE2 = "#9cc3ee"; GRAY = "#8a8984"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7.5, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK,
                     "axes.linewidth": 0.6, "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.labelsize": 7.5, "axes.titlesize": 8, "legend.fontsize": 7,
                     "pdf.fonttype": 42, "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white"})
def clean(ax, grid="y"):
    for s in ("top", "right"): ax.spines[s].set_visible(False)
    if grid: ax.grid(axis=grid, color=GRID, lw=0.5)
    ax.set_axisbelow(True); ax.tick_params(length=2, width=0.5)
def save(fig, name):
    fig.savefig(f"{O}/{name}.pdf"); fig.savefig(f"{O}/{name}.png", dpi=200); plt.close(fig); print("wrote", name)
def ebar(ax, x, v, c, **kw):
    ax.errorbar(x, v, yerr=[[a_ - c_[0] for a_, c_ in zip(v, c)], [c_[1] - a_ for a_, c_ in zip(v, c)]], fmt="none", ecolor=INK, elinewidth=0.7, **kw)
MM = json.load(open(f"{A}/v6_mmlu.json")); me, mc, mn = MM["est"], MM["ci"], MM["counts"]
W3 = json.load(open(f"{A}/w3_an.json")); we, wc = W3["est"], W3["ci"]; DG = json.load(open(f"{A}/v11_dig.json"))
F1 = json.load(open(f"{V}/v13_fig1.json")); RP = json.load(open(f"{V}/v13_fig1c_pool.json"))
GS = [("helm70", "<70%"), ("helm7080", "70–80%"), ("helm80", ">80%"), ("frontier", "frontier")]
BS = [("T", "SmolLM2-1.7B"), ("O", "OLMo-2-1B"), ("L8", "Llama-3.1-8B")]

# ---------------- Figure 1: one panel per party
Wd, Hd = 3.25, 4.94; fig = plt.figure(figsize=(Wd, Hd)); box = lambda x, y, w, h: fig.add_axes([x / Wd, y / Hd, w / Wd, h / Hd])
# (a) keys
ax = box(0.56, 3.58, 2.59, 1.05); x = np.arange(4)
vo = [me[f"phi_orig|{g}"] for g, _ in GS]; co = [mc[f"phi_orig|{g}"] for g, _ in GS]; vr = [me[f"phi_redux|{g}"] for g, _ in GS]; cr = [mc[f"phi_redux|{g}"] for g, _ in GS]
for xs, sl in ((x[:3], slice(0, 3)), (x[3:], slice(3, 4))):
    ax.plot(xs - 0.08, vo[sl], "o-", color=ORANGE, ms=3.6, lw=1.1, zorder=3, label="by MMLU's key" if sl.start == 0 else None)
    ax.plot(xs + 0.08, vr[sl], "s-", color=BLUE, ms=3.6, lw=1.1, zorder=4, label="by the experts' key" if sl.start == 0 else None)
ebar(ax, x - 0.08, vo, co, capsize=1.3); ebar(ax, x + 0.08, vr, cr, capsize=1.3)
ax.axvline(2.5, color=GRID, lw=0.8, ls=(0, (2, 2)), zorder=1)
ax.axhline(vr[2], color=BLUE, lw=0.6, ls=(0, (1, 2)), zorder=1)
# value labels: MMLU's key above-left, experts' key below-right, both clear of the dotted line
for xi, v_, col, dx, dy, ha in ((2, vo[2], ORANGE, -0.12, 0.034, "center"), (3, vo[3], ORANGE, -0.17, 0.0, "right"),
                                 (2, vr[2], BLUE, 0.20, -0.036, "center"), (3, vr[3], BLUE, 0.17, -0.034, "left")):
    ax.text(xi + dx, v_ + dy, f"{v_:.2f}", ha=ha, va="center", fontsize=7, color=INK)
ax.set_xticks(x); ax.set_xticklabels([l for _, l in GS]); ax.set_xlim(-0.45, 3.45); ax.set_ylim(0.30, 0.66); ax.set_yticks([0.3, 0.4, 0.5, 0.6])
ax.set_ylabel("error correlation\nof two models")
ax.text(1, -0.24, "earlier models (HELM), by accuracy", ha="center", va="top", fontsize=7, transform=ax.get_xaxis_transform())
ax.legend(frameon=False, loc="upper left", handlelength=1.4, handletextpad=0.4, borderpad=0.1, labelspacing=0.15, bbox_to_anchor=(0.0, 1.04))
ax.set_title("(a) Keys: the frontier's extra error correlation is the key's", loc="left", pad=4, x=-0.20); clean(ax)
# (b) teachers
ax = box(0.56, 1.92, 2.59, 0.98); wb = 0.24
own = [we[f"{b}|own"] for b, _ in BS]; ownc = [wc[f"{b}|own"] for b, _ in BS]; pla = [we[f"{b}|placebo"] for b, _ in BS]; plac = [wc[f"{b}|placebo"] for b, _ in BS]
mat = [DG[b]["matched_summary"]["matched"] for b, _ in BS]; matc = [F1["b"][b]["matched_ci"] for b, _ in BS]
for b, o_, m_ in zip([b for b, _ in BS], own, mat):
    assert abs(DG[b]["matched_summary"]["own"] - o_) < 0.002, (b, o_); assert abs(F1["b"][b]["matched"] - m_) < 1e-9, (b, m_)
for off, vv, cc, col, lab in ((-wb, own, ownc, ORANGE, "own student"), (0.0, mat, matc, GRAY, "most-like judge's"), (wb, pla, plac, LIGHT, "placebo's")):
    xx = np.arange(3) + off; ax.bar(xx, vv, width=wb * 0.92, color=col, label=lab)
    ebar(ax, xx, vv, cc, capsize=1.0)
    for xi, vi, c_ in zip(xx, vv, cc): ax.text(xi, c_[1] + 0.012, f"{vi:.2f}", ha="center", va="bottom", fontsize=6.5, color=INK)
ax.set_xticks(np.arange(3)); ax.set_xticklabels([f"{nm}" for _, nm in BS]); ax.set_ylim(0, 0.66); ax.set_yticks([0, 0.2, 0.4, 0.6])
ax.set_ylabel("error correlation\nwith the judge")
ax.legend(frameon=False, loc="lower left", handlelength=0.8, handletextpad=0.3, borderpad=0.0, columnspacing=0.8, ncol=3, bbox_to_anchor=(-0.02, 0.97))
ax.set_title("(b) Teachers: a student repeats its own teacher's errors", loc="left", pad=14, x=-0.20); clean(ax)
# (c) graders: mean over the three bases, each base a dot
ax = box(0.56, 0.30, 2.59, 0.98)
pt, ci, pb = RP["point"], RP["ci"], RP["per_base"]
meth = [("one", "one judge", ORANGE), ("all", "all judges", GRAY), ("rec", "recused judges", BLUE)]
xx = np.arange(3); vv = [pt[k] for k, _, _ in meth]; cc = [ci[k] for k, _, _ in meth]
ax.bar(xx, vv, width=0.52, color=[c for _, _, c in meth], zorder=2)
ebar(ax, xx, vv, cc, capsize=1.6, zorder=4)
mk = {"T": "o", "O": "s", "L8": "^"}
for i, (k, _, _) in enumerate(meth):
    for j, (b, nm) in enumerate(BS):
        ax.plot(xx[i] + 0.36, pb[b][k], mk[b], ms=3.0, mfc="white", mec=INK2, mew=0.7, zorder=5, label=nm if i == 0 else None)
for xi, v_ in zip(xx, vv): ax.text(xi - 0.07, v_ + 0.02, f"{v_:.2f}", ha="right", va="bottom", fontsize=6.5, color=INK)
ax.axhline(pt["best"], color=INK, lw=0.8, ls=(0, (3, 2)), zorder=3)
ax.text(-0.42, pt["best"] + 0.03, f"best single judge ({pt['best']:.2f})", ha="left", va="bottom", fontsize=6.5, color=INK)
ax.axhline(0, color=INK2, lw=0.5)
ax.set_xticks(xx); ax.set_xticklabels([l for _, l, _ in meth]); ax.set_xlim(-0.5, 2.6); ax.set_ylim(-0.12, 0.95); ax.set_yticks([0, 0.4, 0.8])
ax.set_ylabel("rank correlation\nwith the human order")
ax.legend(frameon=False, loc="lower left", handlelength=0.8, handletextpad=0.2, borderpad=0.0, columnspacing=0.8, ncol=3, bbox_to_anchor=(-0.02, 0.97), markerscale=1.1)
ax.set_title("(c) Graders: recusal comes close to the human order", loc="left", pad=14, x=-0.20); clean(ax)
save(fig, "fig1_v13")

# ---------------- Figure 2: graded alike, three panels
Wd, Hd = 3.25, 4.34; fig = plt.figure(figsize=(Wd, Hd)); box = lambda x, y, w, h: fig.add_axes([x / Wd, y / Hd, w / Wd, h / Hd])
NB_ = json.load(open(f"{A}/v9_nag_bins.json"))["est"]
bins = [("none", [0]), ("1–3", [1, 2, 3]), ("4–6", [4, 5, 6]), ("7–9", [7, 8, 9]), ("10–11", [10, 11]), ("all 12", [12])]
ax = box(0.56, 3.12, 2.59, 1.00); x = np.arange(len(bins))
sh = np.array([[100 * sum(NB_[f"s|{k}|{c}"] for k in ks) for c in range(3)] for _, ks in bins]); nq = [round(sum(NB_[f"n|{k}|{c}"] for k in ks for c in range(3))) for _, ks in bins]
assert nq[-1] == mn["unanimous"] and abs(sh.sum() - 100) < 1e-6
for c, col, edge, lab in ((0, BLUE, BLUE, "key corrected by experts"), (1, BLUE2, BLUE, "key wrong by a source"), (2, LIGHT, LIGHT, "other")):
    pos = np.clip(sh[:, c], 0, None); neg = np.clip(sh[:, c], None, 0)
    bot_p = np.clip(sh[:, :c], 0, None).sum(1); bot_n = np.clip(sh[:, :c], None, 0).sum(1)
    ax.bar(x, pos, bottom=bot_p, width=0.62, color=col, edgecolor=edge, lw=0.5, label=lab); ax.bar(x, neg, bottom=bot_n, width=0.62, color=col, edgecolor=edge, lw=0.5)
tot = sh.sum(1)
for xi, t_, n_ in zip(x, tot, nq): ax.text(xi, max(t_, 0) + 1.5, f"{n_:,}", ha="center", va="bottom", fontsize=7, color=INK2)
ax.text(5.42, tot[-1] / 2, f"{tot[-1]:.0f}%", ha="left", va="center", fontsize=7, color=INK, fontweight="bold")
ax.axhline(0, color=INK2, lw=0.5); ax.set_xticks(x); ax.set_xticklabels([b for b, _ in bins]); ax.set_xlim(-0.5, 5.9); ax.set_ylim(-4, 47); ax.set_yticks([0, 20, 40])
ax.set_ylabel("share of the error\ncovariance (%)"); ax.set_xlabel("frontier models that give one answer against the key", labelpad=1)
ax.legend(frameon=False, loc="upper left", handlelength=0.9, handletextpad=0.4, borderpad=0.1, labelspacing=0.15, bbox_to_anchor=(0.0, 1.02))
ax.set_title("(a) Where twelve frontier models' shared errors lie", loc="left", pad=4, x=-0.20); clean(ax)
UN = json.load(open(f"{A}/v8_unan.json")); ue, uc = UN["est"], UN["ci"]; ks = [2, 4, 6, 8, 10, 12]
ax = box(0.56, 1.66, 2.59, 0.86); v = [100 * ue[f"redux{k}"] for k in ks]; c = [[100 * z for z in uc[f"redux{k}"]] for k in ks]
ax.plot(ks, v, "s-", color=BLUE, ms=3.4, lw=1.1, zorder=3, label="key corrected by experts"); ebar(ax, ks, v, c, capsize=1.5)
sw = 100 * mn["unanimous_wrong"] / mn["unanimous"]; ax.plot([12], [sw], "D", color=BLUE, mfc="white", ms=3.8, mew=0.9, zorder=4, label="or wrong by a published source")
ax.set_xticks(ks); ax.set_xticklabels([(f"≥{k}" if k < 12 else "12") + f"\n({ue[f'n{k}']:.0f})" for k in ks]); ax.set_xlim(1.2, 12.8); ax.set_ylim(0, 100); ax.set_yticks([0, 25, 50, 75, 100])
ax.set_ylabel("key wrong (%)"); ax.set_xlabel("models agreeing against the key (questions)", labelpad=2)
ax.legend(frameon=False, loc="upper left", handlelength=1.2, handletextpad=0.4, borderpad=0.1, labelspacing=0.15, bbox_to_anchor=(0.0, 1.03))
ax.set_title("(b) Agreement against the key flags wrong keys", loc="left", x=-0.20, pad=4); clean(ax)
# (c) the base rate, linear axis
MB = json.load(open(f"{A}/v8_modelboot.json")); be, bc = MB["est"], MB["ci"]["both"]
ax = box(0.56, 0.27, 2.59, 0.66); x = np.arange(4); wb = 0.36
vR = [be[f"countR|{g}"] for g, _ in GS]; cR = [bc[f"countR|{g}"] for g, _ in GS]; vO = [be[f"countO|{g}"] for g, _ in GS]; cO = [bc[f"countO|{g}"] for g, _ in GS]
ax.bar(x - wb / 2, vO, width=wb * 0.92, color=LIGHT, label="other questions"); ebar(ax, x - wb / 2, vO, cO, capsize=1.2)
ax.bar(x + wb / 2, vR, width=wb * 0.92, color=BLUE, label="key corrected by experts"); ebar(ax, x + wb / 2, vR, cR, capsize=1.2)
for xi, v_, c_ in zip(x - wb / 2, vO, cO): ax.text(xi, c_[1] + 25, f"{v_:,.0f}", ha="center", va="bottom", fontsize=6.5, color=INK)
for xi, v_, c_ in zip(x + wb / 2, vR, cR): ax.text(xi, c_[1] + 25, f"{v_:.0f}", ha="center", va="bottom", fontsize=6.5, color=INK)
ax.axvline(2.5, color=GRID, lw=0.8, ls=(0, (2, 2)), zorder=1)
ax.set_xticks(x); ax.set_xticklabels(["<70%", "70–80%", ">80%", "frontier"]); ax.set_xlim(-0.5, 3.5); ax.set_ylim(0, 1650); ax.set_yticks([0, 500, 1000, 1500]); ax.set_yticklabels(["0", "500", "1000", "1500"])
ax.set_ylabel("count")
ax.legend(frameon=False, loc="upper right", handlelength=0.9, handletextpad=0.4, borderpad=0.1, labelspacing=0.15, bbox_to_anchor=(1.0, 1.05))
ax.set_title("(c) Questions two models both miss, per pair", loc="left", pad=4, x=-0.20); clean(ax)
save(fig, "fig2_v13")
