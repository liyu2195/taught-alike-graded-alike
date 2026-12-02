"""(2026-11-24) Figures of version 7 (Figure 1c: the share of a student's errors that its teacher makes too, by student base, from an/v7_trend.json), drawn at printed size (no text below 7 pt). Every plotted value is read from an analysis output.
fig1_whose    (one column)  (a) the 69 questions on which all twelve frontier models give one answer against the key, by what is known of the key;
                            (b) share of jointly missed questions whose key is wrong, by accuracy of the pair; (c) error correlation with a judge: its student,
                            its placebo's student, another judge's student, on two base models.
fig2_keys     (full width)  (a) key wrong when at least k of twelve agree against it; (b) the 35 disputed keys by the crowd check and by sources;
                            (c) error correlation of two models by accuracy: original key, corrected key, forced by wrong keys alone; (d) cleaned benchmarks.
fig3_teachers (full width)  (a) two judges against their students, two bases; (b) two teachers: labels and base; (c) API judges, all test pairs against
                            order-consistent pairs; (d) rank of each judge's students by the human vote and by the judge.
Colours: blue #2a78d6, orange #eb6834 (validated with the dataviz validator: CVD and normal-vision separation pass), grays; marker shapes differ too.
usage: python3 -I make_figs6.py [paper figs folder]"""
import os as _os
_R = _os.path.dirname(_os.path.abspath(__file__))
while not _os.path.exists(_os.path.join(_R, ".repo_root")) and _os.path.dirname(_R) != _R: _R = _os.path.dirname(_R)
import sys, json, itertools, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
O = sys.argv[1] if len(sys.argv) > 1 else (_R + "/paper/figs"); A = (_R + "/work/more/an"); FX = (_R + "/work/fix")
INK = "#0b0b0b"; INK2 = "#52514e"; GRID = "#dddcd8"; BLUE, ORANGE, GRAY, AQUA = "#2a78d6", "#eb6834", "#8a8984", "#1baf7a"; LIGHT = "#c9c8c3"; BLUE2 = "#9cc3ee"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7.5, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK, "axes.linewidth": 0.6,
                     "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.labelsize": 7.5, "axes.titlesize": 8, "legend.fontsize": 7, "pdf.fonttype": 42, "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white"})
W3 = json.load(open(f"{A}/w3_an.json")); we, wc = W3["est"], W3["ci"]; M2 = json.load(open(f"{A}/m2_an.json")); SW = json.load(open(f"{A}/v6_swap.json")); se, sc = SW["est"], SW["ci"]
MM = json.load(open(f"{A}/v6_mmlu.json")); me, mc, mn = MM["est"], MM["ci"], MM["counts"]; X12 = json.load(open((_R + "/work/more/reason/x6_an12_low.json")))["low"]
J = ["C", "CS", "MF", "ML", "OM", "ON", "Q7", "Q3", "P5", "P3", "G8", "G2"]; API = J[:6]
def clean(ax, grid="y"):
    for s in ("top", "right"): ax.spines[s].set_visible(False)
    if grid: ax.grid(axis=grid, color=GRID, lw=0.5)
    ax.set_axisbelow(True); ax.tick_params(length=2, width=0.5)
def save(fig, name, **kw):
    fig.savefig(f"{O}/{name}.pdf", **kw); fig.savefig(f"{O}/{name}.png", dpi=200); plt.close(fig); print("wrote", name)
which = set(a for a in sys.argv[2:]) or {"1", "2", "3"}
if "1" in which:
    Wd, Hd = 3.25, 4.30; fig = plt.figure(figsize=(Wd, Hd)); box = lambda x, y, w, h: fig.add_axes([x / Wd, y / Hd, w / Wd, h / Hd])
    # (a) waffle of the unanimous questions
    ax = box(0.10, 3.44, 3.05, 0.60); n1, n2, n3 = mn["unanimous_rekeyed"], mn["src_wrong"], mn["src_open"]; tot = n1 + n2 + n3; assert tot == mn["unanimous"]; rowsN = 3; colsN = int(np.ceil(tot / rowsN))
    cols_ = [BLUE] * n1 + [BLUE2] * n2 + [LIGHT] * n3
    for k, c in enumerate(cols_):
        cx, cy = k // rowsN, rowsN - 1 - k % rowsN; ax.add_patch(Rectangle((cx + 0.08, cy + 0.08), 0.84, 0.84, facecolor=c, edgecolor="none"))
        if c == BLUE2: ax.add_patch(Rectangle((cx + 0.08, cy + 0.08), 0.84, 0.84, facecolor="none", edgecolor=BLUE, lw=0.5))
    ax.set_xlim(0, colsN); ax.set_ylim(-0.05, rowsN + 0.05); ax.set_aspect("equal"); ax.axis("off")
    ax.set_title(f"(a) All twelve models against the key: {tot} questions", loc="left", pad=3, x=0.0)
    yb = 3.27 / Hd; sq = 0.085
    def chip(x, col, txt, edge=None):
        fig.patches.append(Rectangle((x / Wd, yb - 0.004), sq / Wd, sq / Hd, transform=fig.transFigure, facecolor=col, edgecolor=edge or "none", lw=0.5)); fig.text((x + sq + 0.04) / Wd, yb + 0.004, txt, fontsize=7, va="center", ha="left", color=INK)
    chip(0.10, BLUE, f"{n1} key corrected by experts"); chip(1.62, BLUE2, f"{n2} key wrong by source check", BLUE)
    yb = 3.11 / Hd; chip(0.10, LIGHT, f"{n3} open"); fig.text(1.62 / Wd, yb + 0.004, f"key upheld: {mn['src_upheld']}", fontsize=7, va="center", ha="left", color=INK, fontweight="bold")
    # (b) joint misses
    ax = box(0.62, 1.86, 2.53, 0.86); gs = [("helm70", "below 70%"), ("helm7080", "70–80%"), ("helm80", "above 80%"), ("frontier", "frontier\nmodels")]
    r = [100 * me[f"keywrong_redux|{g}"] for g, _ in gs]; s = [100 * me[f"keywrong_sources|{g}"] for g, _ in gs]; s[3] = 100 * X12["keywrong_sources"][0]; r[3] = 100 * X12["keywrong_redux"][0]
    lo = [100 * mc[f"keywrong_sources|{g}"][0] for g, _ in gs]; hi = [100 * mc[f"keywrong_sources|{g}"][1] for g, _ in gs]; lo[3] = 100 * X12["keywrong_sources"][1]; hi[3] = 100 * X12["keywrong_sources"][2]
    x = np.arange(4); ax.bar(x, r, width=0.56, color=BLUE, label="key corrected by experts"); ax.bar(x, [b_ - a_ for a_, b_ in zip(r, s)], bottom=r, width=0.56, color=BLUE2, edgecolor=BLUE, lw=0.5, label="key wrong by source check")
    ax.errorbar(x, s, yerr=[[a_ - b_ for a_, b_ in zip(s, lo)], [b_ - a_ for a_, b_ in zip(s, hi)]], fmt="none", ecolor=INK, elinewidth=0.7, capsize=1.5)
    for xi, vi, h_ in zip(x, s, hi): ax.text(xi, h_ + 2, f"{vi:.0f}%", ha="center", va="bottom", fontsize=7, color=INK)
    ax.legend(frameon=False, loc="upper left", handlelength=0.9, handletextpad=0.4, borderpad=0.1, labelspacing=0.2, bbox_to_anchor=(-0.01, 1.03)); ax.set_xticks(x); ax.set_xticklabels([l for _, l in gs]); ax.set_ylim(0, 72); ax.set_yticks([0, 20, 40, 60]); ax.set_ylabel("key is wrong (%)")
    ax.text(1, -0.30, "earlier models (HELM), by accuracy", ha="center", va="top", fontsize=7, transform=ax.get_xaxis_transform())
    ax.set_title("(b) Questions two models both miss: the key's mistake?", loc="left", pad=4, x=-0.225); clean(ax)
    # (c) the teacher: of a student's errors, the share its teacher makes too, by base (six judges with students on all four bases)
    TR = json.load(open(f"{A}/v7_trend.json")); te, tc = TR["est"], TR["ci"]; bs = [("S", "360M"), ("T", "1.7B"), ("O", "1B"), ("L8", "8B")]
    ax = box(0.62, 0.40, 2.53, 0.86); x = np.arange(4); wb = 0.25
    for off, key_, col, lab in ((-0.27, "share", BLUE, "judge's student"), (0.0, "zshare", LIGHT, "placebo's"), (0.27, "hshare", ORANGE, "people's")):
        ks = [k for k, (b, _) in enumerate(bs) if f"{key_}|{b}|six" in te]; v = [te[f"{key_}|{bs[k][0]}|six"] for k in ks]; cc = [tc[f"{key_}|{bs[k][0]}|six"] for k in ks]
        xx = [k + off for k in ks]
        if key_ == "share": xx[0] = 0.0
        ax.bar(xx, v, width=wb, color=col, label=lab); ax.errorbar(xx, v, yerr=[[a_ - c_[0] for a_, c_ in zip(v, cc)], [c_[1] - a_ for a_, c_ in zip(v, cc)]], fmt="none", ecolor=INK, elinewidth=0.7, capsize=1.0)
        for xi, vi, c_ in zip(xx, v, cc): ax.text(xi, c_[1] + 1.5, f"{vi:.0f}", ha="center", va="bottom", fontsize=7, color=INK)
    ax.set_xticks(x); ax.set_xticklabels([f"{nm}\n{te[f'acc|{b}|six']:.0f}%" for b, nm in bs]); ax.set_ylim(0, 100); ax.set_yticks([0, 20, 40, 60]); ax.set_ylabel("the judge errs\ntoo (%)")
    ax.text(-0.02, -0.115, "size:", ha="right", va="top", fontsize=7, transform=ax.transAxes); ax.text(-0.02, -0.285, "accuracy:", ha="right", va="top", fontsize=7, transform=ax.transAxes)
    ax.legend(frameon=False, loc="upper left", handlelength=0.9, handletextpad=0.4, borderpad=0.1, labelspacing=0.2, ncol=3, columnspacing=0.7, bbox_to_anchor=(-0.03, 1.06))
    ax.set_title("(c) Pairs a student gets wrong: a judge's mistake too?", loc="left", pad=4, x=-0.225); clean(ax)
    save(fig, "fig1_whose")
if "2" in which:
    PLT = json.load(open(f"{FX}/plat_root2.json"))["groups"]
    Wd, Hd = 6.75, 2.20; fig = plt.figure(figsize=(Wd, Hd)); box = lambda x, y, w, h: fig.add_axes([x / Wd, y / Hd, w / Wd, h / Hd])
    ax = box(0.44, 0.52, 1.20, 1.40); ks = (2, 4, 6, 8, 10, 12); v = [100 * me[f"unan{k}"] for k in ks]; lo = [100 * (me[f"unan{k}"] - mc[f"unan{k}"][0]) for k in ks]; hi = [100 * (mc[f"unan{k}"][1] - me[f"unan{k}"]) for k in ks]
    x = np.arange(len(ks)); ax.bar(x, v, width=0.6, color=BLUE); ax.errorbar(x[:-1], v[:-1], yerr=[lo[:-1], hi[:-1]], fmt="none", ecolor=INK, elinewidth=0.7, capsize=1.5)
    for xi, vi, h_ in zip(x, v, hi): ax.text(xi, vi + h_ + 3, f"{vi:.0f}", ha="center", va="bottom", fontsize=7, color=INK)
    ax.set_xticks(x); ax.set_xticklabels([f"{k}" for k in ks]); ax.set_ylim(0, 122); ax.set_yticks([0, 50, 100]); ax.set_ylabel("key is wrong (%)"); ax.set_xlabel("at least this many of 12\nagree against the key", labelpad=1)
    ax.set_title("(a) Agreement is the signal", loc="left", x=-0.33); clean(ax)
    # (b) two checks of the 35
    ax = box(2.36, 1.00, 0.90, 0.62); rowsB = [("blind\ncrowd check", mn["crowd_overturned"], mn["crowd_undecided"], mn["crowd_upheld"]), ("source\ncheck", mn["src_wrong"], mn["src_open"], mn["src_upheld"])]
    for i, (nm, a_, b_, c_) in enumerate(rowsB):
        y = 1 - i; left = 0
        for val, col, lab in ((a_, BLUE, "key wrong"), (b_, LIGHT, "undecided"), (c_, ORANGE, "key upheld")):
            if val: ax.barh([y], [val - 0.35], left=left + 0.175, height=0.56, color=col, label=lab if i == 0 else None)
            if val >= 5: ax.text(left + val / 2, y, f"{val}", ha="center", va="center", fontsize=7, color="white" if col == BLUE else INK)
            left += val
        if c_ and c_ < 5: ax.text(left + 0.8, y, f"{c_}", ha="left", va="center", fontsize=7, color=INK)
        if not c_: ax.text(left + 0.8, y, "0", ha="left", va="center", fontsize=7, color=INK)
    ax.set_yticks([1, 0]); ax.set_yticklabels([r_[0] for r_ in rowsB]); ax.set_xlim(0, 39); ax.set_ylim(-0.5, 1.5); ax.set_xticks([0, 35]); ax.set_xlabel("disputed keys", labelpad=1)
    for s_ in ("top", "right", "left"): ax.spines[s_].set_visible(False)
    ax.tick_params(axis="y", length=0); ax.tick_params(axis="x", length=2, width=0.5)
    ax.legend(frameon=False, loc="upper left", ncol=1, handlelength=0.9, handletextpad=0.4, borderpad=0, labelspacing=0.15, bbox_to_anchor=(-0.02, -0.62), columnspacing=0.8)
    ax.set_title("(b) Two checks of 35 keys", loc="left", x=-0.62, y=1.42)
    # (c) better models look more alike
    ax = box(3.88, 0.52, 1.36, 1.40); gs = ["helm70", "helm7080", "helm80", "frontier"]; x = np.arange(4)
    ax.plot(x, [me[f"phi_orig|{g}"] for g in gs], "o-", color=INK2, ms=3.6, lw=1.1, label="original key"); ax.plot(x, [me[f"phi_sources|{g}"] for g in gs], "s-", color=BLUE, ms=3.4, lw=1.1, label="corrected key")
    ax.plot(x, [me[f"forced_sources|{g}"] for g in gs], "^--", color=ORANGE, ms=3.6, lw=1.0, label="wrong keys alone")
    for k_ in ("phi_orig|frontier", "phi_sources|frontier", "forced_sources|frontier"): ax.text(3.2, me[k_], f"{me[k_]:.2f}", ha="left", va="center", fontsize=7, color=INK)
    ax.set_xticks(x); ax.set_xticklabels(["<70", "70–80", ">80", "frontier"]); ax.set_xlim(-0.4, 4.1); ax.set_ylim(0, 1.0); ax.set_yticks([0, 0.2, 0.4, 0.6]); ax.set_ylabel("error correlation\nof two models")
    ax.text(1, -0.155, "HELM, accuracy (%)", ha="center", va="top", fontsize=7, transform=ax.get_xaxis_transform())
    ax.legend(frameon=False, loc="upper left", handlelength=1.8, handletextpad=0.4, borderpad=0.1, labelspacing=0.15, bbox_to_anchor=(-0.04, 1.03)); ax.set_title("(c) Better models", loc="left", x=-0.36); clean(ax)
    ax = box(5.80, 0.52, 0.90, 1.40); gp = [("arithmetic", "arith."), ("logic and tables", "logic"), ("11 sets with one answer", "all")]; x = np.arange(3); sh = np.array([[100 * t_ for t_ in PLT[g]["share"]] for g, _ in gp])
    ax.bar(x, sh[:, 0], width=0.5, color=BLUE); ax.errorbar(x, sh[:, 0], yerr=[sh[:, 0] - sh[:, 1], sh[:, 2] - sh[:, 0]], fmt="none", ecolor=INK, elinewidth=0.7, capsize=1.5)
    for xi, vi, h_ in zip(x, sh[:, 0], sh[:, 2]): ax.text(xi, h_ + 2, f"{vi:.1f}", ha="center", va="bottom", fontsize=7)
    ax.set_xticks(x); ax.set_xticklabels([l for _, l in gp], fontsize=7); ax.set_xlim(-0.6, 2.6); ax.set_ylim(0, 112); ax.set_yticks([0, 50, 100]); ax.set_ylabel("flawed questions' share\nof error covariance (%)"); ax.set_title("(d) Cleaned sets", loc="left", x=-0.52); clean(ax)
    save(fig, "fig2_keys")
if "3" in which:
    # per-pair points of teachers and students are recomputed here from the stored test scores (the same definitions as w3_an.py), without the 8B students
    import glob, os
    D2 = (_R + "/work/mark2"); D1 = (_R + "/work/mark"); rows = [json.loads(l) for l in open(f"{D1}/data/pairs.jsonl")]; test = [r_ for r_ in rows if r_["split"] == "test"]; tid = [r_["id"] for r_ in test]; hum = np.array([r_["human"] == "A" for r_ in test])
    def rdl(f):
        o = {}
        for l in open(f): x_ = json.loads(l); o[x_["id"]] = x_["label"] == "A"
        return np.array([o.get(i, np.nan) for i in tid], float)
    LAB = {t: rdl(f"{D2}/labels2/{t}_0of1.jsonl") for t in J + ["L"] + [t + "b" for t in API]}; cols = np.flatnonzero(np.all([np.isfinite(LAB[t]) for t in LAB], 0)); EJ = {t: (LAB[t][cols] != hum[cols]).astype(float) for t in J}
    ERR = {}
    for f in sorted(glob.glob(f"{D2}/out2/*.json")):
        b, l, s_ = os.path.basename(f)[:-5].rsplit("_", 2)
        if b in ("T", "O", "L8") and l in J: x_ = json.load(open(f)); sc_ = np.array([x_["test"][i] for i in tid]); ERR.setdefault((b, l), []).append(((sc_[:, 0] > sc_[:, 1]) != hum)[cols].astype(float))
    Wd, Hd = 6.75, 2.20; fig = plt.figure(figsize=(Wd, Hd)); box = lambda x, y, w, h: fig.add_axes([x / Wd, y / Hd, w / Wd, h / Hd])
    ax = box(0.40, 0.44, 1.42, 1.42); ax.plot([0, 0.9], [0, 0.9], "-", color=INK2, lw=0.6)
    for b, col, mk, nm in (("T", BLUE, "o", "SmolLM2-1.7B"), ("O", ORANGE, "s", "OLMo-2-1B"), ("L8", AQUA, "^", "Llama-3.1-8B")):
        tp, sp = [], []
        for x_, y_ in itertools.combinations([j_ for j_ in J if (b, j_) in ERR], 2): tp.append(np.corrcoef(EJ[x_], EJ[y_])[0, 1]); sp.append(np.mean([np.corrcoef(u, v)[0, 1] for u in ERR[(b, x_)] for v in ERR[(b, y_)]]))
        assert abs(np.mean(sp) - we[f"{b}|pairs|students"]) < 1e-9 and abs(np.polyfit(tp, sp, 1)[0] - we[f"{b}|pairs|slope"]) < 1e-9
        ax.plot(tp, sp, mk, color=col, ms=2.7 if b != "L8" else 3.4, mew=0, alpha=0.85, label=nm, zorder=3 if b != "L8" else 4)
    ax.set_xlim(0, 0.9); ax.set_ylim(0, 0.9); ax.set_xticks([0, 0.4, 0.8]); ax.set_yticks([0, 0.4, 0.8]); ax.set_xlabel("error correlation of two judges", labelpad=1); ax.set_ylabel("error corr. of their students"); ax.set_aspect("equal", adjustable="box")
    ax.text(0.86, 0.79, "equal", fontsize=7, ha="right", va="top", color=INK2, rotation=45, rotation_mode="anchor"); ax.set_title("(a) Resemblance is passed on", loc="left", x=-0.24); clean(ax, "both")
    ax.legend(frameon=False, loc="lower right", handletextpad=0.1, borderpad=0.1, labelspacing=0.2, fontsize=7, bbox_to_anchor=(1.05, -0.03), title="students' base", title_fontsize=7)
    # (b) two teachers
    ax = box(2.30, 0.52, 1.50, 1.38); tv = we["T|pairs|teachers"]; vals = [tv, M2["DD|O-T"]["est"], M2["DS|T"]["est"], M2["SD|O-T"]["est"], M2["SS|T"]["est"]]; cis = [wc["T|pairs|teachers"], M2["DD|O-T"]["judges"], M2["DS|T"]["judges"], M2["SD|O-T"]["judges"], M2["SS|T"]["judges"]]
    x = np.array([0, 1.25, 2.25, 3.25, 4.25]); ax.bar(x, vals, width=0.62, color=[LIGHT, BLUE, BLUE, BLUE, BLUE]); ax.errorbar(x[1:], vals[1:], yerr=[[v - c[0] for v, c in zip(vals[1:], cis[1:])], [c[1] - v for v, c in zip(vals[1:], cis[1:])]], fmt="none", ecolor=INK, elinewidth=0.7, capsize=1.5); cis[0] = [vals[0], vals[0]]
    for xi, vi, c in zip(x, vals, cis): ax.text(xi, c[1] + 0.02, f"{vi:.2f}", ha="center", va="bottom", fontsize=7, color=INK)
    ax.set_xticks(x); ax.set_xticklabels(["two\njudges", "none", "base", "labels", "both"]); ax.set_ylim(0, 0.98); ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8]); ax.set_ylabel("error correlation"); ax.text(2.75, -0.20, "two students that share", ha="center", va="top", fontsize=7, transform=ax.get_xaxis_transform())
    ax.set_title("(b) Two teachers", loc="left", x=-0.26); clean(ax)
    # (c) API judges: all pairs against order-consistent pairs
    ax = box(4.36, 0.52, 0.80, 1.38)
    for x_ in API:
        a_ = we[f"T|own|{x_}"] - we[f"T|other|{x_}"]; b_ = we[f"T|cons_own_stored|{x_}"] - we[f"T|cons_other_stored|{x_}"]; ax.plot([0, 1], [a_, b_], "-", color=BLUE, lw=0.8, alpha=0.75, marker="o", ms=2.6, mew=0)
    a_, b_ = we["T|gap_other|API"], we["T|cons_gap_stored|API"]; ax.plot([0, 1], [a_, b_], "-", color=INK, lw=1.6, marker="s", ms=3.6, mew=0, zorder=5)
    ax.text(-0.12, a_ + 0.004, f"{a_:.3f}", fontsize=7, ha="right", va="center"); ax.text(1.12, b_, f"{b_:.3f}", fontsize=7, ha="left", va="center")
    ax.set_xlim(-0.95, 1.95); ax.set_ylim(-0.01, 0.185); ax.set_yticks([0, 0.05, 0.10, 0.15]); ax.set_xticks([0, 1]); ax.set_xticklabels(["all\npairs", "orders\nagree"]); ax.set_ylabel("error corr.: own teacher\nminus another judge")
    ax.set_title("(c) API judges", loc="left", x=-0.62); clean(ax); ax.tick_params(axis="x", length=0)
    # (d) ranks
    ax = box(5.54, 0.52, 1.14, 1.38)
    for x_ in J: ax.plot([0, 1], [se[f"T|rank_by_human|{x_}"], se[f"T|rank_by_own|{x_}"]], "-", color=BLUE, lw=0.9, alpha=0.85, marker="o", ms=2.6, mew=0)
    hm = se["T|rank_H_by_judge"]; hv = [se[f"T|rank_H_by|{x_}"] for x_ in J]; ax.plot([0, 1], [1, hm], "-", color=ORANGE, lw=1.6, marker="s", ms=3.6, mew=0, zorder=5); ax.plot([1.06, 1.06], [min(hv), max(hv)], "-", color=ORANGE, lw=0.9)
    ax.set_xlim(-0.2, 2.05); ax.set_ylim(13.9, 0.2); ax.set_yticks([1, 5, 9, 13]); ax.set_ylabel("rank among 13", labelpad=1); ax.set_xticks([0, 1]); ax.set_xticklabels(["graded\nby people", "graded by\na judge"])
    ax.text(1.14, hm + 0.9, "students\ntaught by\npeople", fontsize=7, va="center", ha="left", color=INK); ax.text(1.14, 1.9, "the judge's\nown\nstudents", fontsize=7, va="center", ha="left", color=INK)
    ax.set_title("(d) The teacher as grader", loc="left", x=-0.33); clean(ax, None); ax.spines["bottom"].set_visible(False); ax.tick_params(axis="x", length=0)
    save(fig, "fig3_teachers")
