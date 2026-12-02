"""(2026-11-25) Version 11 copy of fix/make_figs3.py for fig4_root only, axes relabelled "covariance removed". Figures of the rewritten paper, drawn at their printed size so that no text is below 7 pt.
fig1_error_tree (full width), fig2_rewardbench (full width), fig4_root (full width). fig3_swap is drawn by swap_fig.py.
Colours: blue #2a78d6, orange #eb6834, aqua #1baf7a (validated earlier: all-pairs CVD dE 9.2), gray, ink; marker shapes differ too.
usage: python3 -I make_figs3.py [1] [2] [4]"""
import os as _os
_R = _os.path.dirname(_os.path.abspath(__file__))
while not _os.path.exists(_os.path.join(_R, ".repo_root")) and _os.path.dirname(_R) != _R: _R = _os.path.dirname(_R)
import sys, json, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.cluster.hierarchy import dendrogram
sys.path.insert(0, (_R + "/work/story"))
O = sys.argv[2] if len(sys.argv) > 2 else (_R + "/paper/figs"); FX = (_R + "/work/fix"); INK = "#0b0b0b"; INK2 = "#52514e"; GRID = "#dddcd8"; BLUE, ORANGE, AQUA, GRAY = "#2a78d6", "#eb6834", "#1baf7a", "#8a8984"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7.5, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK, "axes.linewidth": 0.6,
                     "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.labelsize": 7.5, "axes.titlesize": 8, "legend.fontsize": 7, "pdf.fonttype": 42, "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white"})
which = {sys.argv[1]} if len(sys.argv) > 1 else {"4"}
def clean(ax, grid="x"):
    for s in ("top", "right"): ax.spines[s].set_visible(False)
    ax.grid(axis=grid, color=GRID, lw=0.5); ax.set_axisbelow(True); ax.tick_params(length=2, width=0.5)
if "1" in which:
    import lineage_fit as LF
    PAR = {"LLM judge": (BLUE, "o"), "classifier": (ORANGE, "s"), "reward model": (AQUA, "^"), "NLI": (GRAY, "D"), "string key": (INK, "X")}
    DISP = {"olmo2": "OLMo-2 7B", "llama": "Llama-3.1 8B", "granite": "Granite-3.1 8B", "qwen": "Qwen2.5 7B", "gemma": "Gemma", "haiku": "Claude Haiku", "sonnet": "Claude Sonnet", "detoxify_original": "Detoxify original",
            "detoxify_unbiased": "Detoxify unbiased", "imsypp": "IMSyPP", "ims": "IMSyPP", "sn_rob": "s-nlp RoBERTa", "mh_dist": "Martin-Ha DistilBERT", "fb_hate": "Facebook hate", "cn_off": "Cardiff offensive",
            "rm:skyv02": "Skywork v0.2 (Llama)", "rm:skyv2l": "Skywork V2 (Llama)", "rm:skyv2q": "Skywork V2 (Qwen3)", "rm:fsfair": "FsfairX (Llama-3)", "rm:mistral": "RM-Mistral-7B", "rm:gemma": "RM-Gemma-7B",
            "rm:tulu3": "Tulu-3 RM (Llama)", "rm:olmo2rm": "OLMo-2 RM", "rm:offset": "OffsetBias RM", "rm:oadeb": "OpenAssistant RM", "nli:nli_dbl": "DeBERTa-v3 NLI (multi)", "nli:nli_ce": "DeBERTa-v3 NLI (cross)",
            "nli:nli_bart": "BART-MNLI", "nli:nli_rob": "RoBERTa-MNLI", "J_Q": "Qwen3.5-9B", "J_M": "Mistral-Nemo-12B", "J_G": "Gemma-4-12B", "J_O": "OLMo-2-13B", "J_R": "Granite-3.3-8B", "opus": "Claude Opus 5.5", "fable": "Claude Fable 5.2", "key": "Answer key"}
    def label(n):
        p, s, _ = LF.lineage(n); d = DISP.get(n, n)
        if p == "LLM judge": return f"{d} · {s}"
        if p == "classifier": return f"{d} · {s}"
        if p == "reward model": return f"{d} · {'Skywork' if n == 'rm:skyv02' else s} data"
        if p == "NLI": return f"{d} · {s}"
        return d
    M = np.load((_R + "/work/story/lineage_mats.npz"), allow_pickle=True); F = json.load(open((_R + "/work/story/lineage_fit.json")))
    W, Hh = 6.75, 3.80; fig = plt.figure(figsize=(W, Hh)); box = lambda x, y, w, h: fig.add_axes([x / W, y / Hh, w / W, h / Hh])
    axes = {"civil": box(0.12, 0.40, 1.0, 2.92), "wk20": box(3.62, 1.76, 1.0, 1.56), "qa": box(3.62, 0.40, 1.0, 1.04)}
    for key, title in (("civil", "(a) Civil Comments: 28 evaluators"), ("wk20", "(b) Wikipedia comments: 15 evaluators"), ("qa", "(c) Answer grading: 10 graders")):
        ax = axes[key]; names = list(M[key + "_names"]); Z = np.array(F[key]["tree"]["linkage"])
        D = dendrogram(Z, orientation="left", no_labels=True, ax=ax, color_threshold=0, above_threshold_color=INK2, link_color_func=lambda k: INK2)
        for coll in ax.collections: coll.set_linewidth(0.8)
        order = D["leaves"]; ys = 5 + 10 * np.arange(len(order)); ax.set_yticks(ys); ax.set_yticklabels([label(names[i]) for i in order], fontsize=7); ax.tick_params(axis="y", length=0, pad=7)
        for y, i in zip(ys, order):
            c, mk = PAR[LF.lineage(names[i])[0]]; ax.plot([0], [y], marker=mk, ms=4.2, color=c, mec="white", mew=0.5, clip_on=False, zorder=5)
        ax.set_xlim(1.0, 0); ax.grid(axis="x", color=GRID, lw=0.5); ax.set_axisbelow(True); ax.tick_params(axis="x", length=2, width=0.5)
        for s in ("top", "right", "left"): ax.spines[s].set_visible(False)
        if key != "wk20": ax.set_xlabel("1 − error correlation")
        ax.set_title(title, loc="left", color=INK, pad=4); ax.yaxis.tick_right()
    h = [plt.Line2D([], [], marker=mk, ls="", color=c, mec="white", ms=5, label=p) for p, (c, mk) in PAR.items()]
    fig.legend(handles=h, loc="upper center", ncol=5, frameon=False, fontsize=7.5, bbox_to_anchor=(0.5, 1.0), handletextpad=0.2, columnspacing=1.4)
    fig.savefig(f"{O}/fig1_error_tree.pdf"); fig.savefig(f"{O}/fig1_error_tree.png", dpi=200); plt.close(fig)
if "2" in which:
    A = json.load(open(f"{FX}/rb_evlevel.json")); C = json.load(open(f"{FX}/ceiling.json")); R = pd.read_csv(f"{FX}/rb_price2_rows.csv")
    W, Hh = 6.75, 2.35; fig = plt.figure(figsize=(W, Hh)); box = lambda x, y, w, h: fig.add_axes([x / W, y / Hh, w / W, h / Hh]); axs = [box(1.52, 0.55, 1.4, 1.53), box(3.50, 0.55, 1.2, 1.53), box(5.76, 0.55, 0.9, 1.53)]
    ax = axs[0]; cats = ["seed", "hp", "data", "base same pretrain", "base other pretrain", "base+data", "other family"]; labs = ["only the seed", "learning rate or epochs", "preference data", "base (same pretraining)", "base (other pretraining)", "base and data", "another developer"]
    y = np.arange(len(cats))[::-1]
    for k, col, mk, off, nm in (("phi", BLUE, "o", 0.14, "error correlation"), ("partial", ORANGE, "s", -0.14, "given common difficulty")):
        v = np.array([A["A"]["ladder"][f"{k}|{c}"][:3] for c in cats]); ax.errorbar(v[:, 0], y + off, xerr=[v[:, 0] - v[:, 1], v[:, 2] - v[:, 0]], fmt=mk, ms=3.6, color=col, ecolor=col, elinewidth=0.9, capsize=0, label=nm, mec="white", mew=0.4)
    ax.set_yticks(y); ax.set_yticklabels(labs); ax.set_xlim(-0.03, 0.9); ax.set_xlabel("similarity of two models' errors"); fig.text(0.05 / W, 2.16 / Hh, "(a) What differs between two recipes", fontsize=8, ha="left", va="bottom"); clean(ax); hh, ll = ax.get_legend_handles_labels(); fig.legend(hh, ll, frameon=False, loc="lower left", bbox_to_anchor=(0.0, -0.01), handletextpad=0.1, borderpad=0.2, labelspacing=0.2)
    ax = axs[1]; lim = [0.62, 1.0]; ax.plot(lim, lim, color=INK2, lw=0.6, zorder=1)
    ax.scatter(R["errors average out"], R.obs, s=2.2, color=ORANGE, alpha=0.35, lw=0, marker="s", zorder=2, rasterized=True); ax.scatter(R["lineage"], R.obs, s=2.2, color=BLUE, alpha=0.35, lw=0, zorder=3, rasterized=True)
    h = [plt.Line2D([], [], marker="s", ls="", color=ORANGE, ms=3.5, label="errors average out"), plt.Line2D([], [], marker="o", ls="", color=BLUE, ms=3.5, label="lineage")]
    ax.legend(handles=h, frameon=False, loc="upper left", handletextpad=0.1, borderpad=0.1, labelspacing=0.25); ax.set_xlim(lim); ax.set_ylim(0.62, 1.0); ax.set_xlabel("predicted accuracy of the ensemble"); ax.set_ylabel("observed, held-out models"); fig.text(3.05 / W, 2.16 / Hh, "(b) Pricing 4,000 ensembles", fontsize=8, ha="left", va="bottom"); clean(ax, "both")
    ax = axs[2]; rows = [("142 reward models", json.load(open(f"{FX}/rb_extra.json"))["neff"]["142 reward models|phi|equal"][0], AQUA), ("79 LLMs on MMLU", C["MMLU: 79 HELM models (corrected key)"]["equal"], BLUE), ("28 toxicity judges,\n4 paradigms", C["Civil Comments: 28 evaluators, 4 paradigms"]["equal"], GRAY),
                         ("17 LLMs, 8 labs:\noriginal keys", C["14 cleaned benchmarks: 17 models, original keys"]["equal"], ORANGE), ("17 LLMs, 8 labs:\ncleaned keys", C["14 cleaned benchmarks: 17 models, cleaned keys"]["equal"], BLUE)]
    yy = np.arange(len(rows))[::-1]; ax.barh(yy, [r[1] for r in rows], color=[r[2] for r in rows], height=0.56)
    for yv, r in zip(yy, rows): ax.text(r[1] + 0.07, yv, f"{r[1]:.1f}", va="center", ha="left", fontsize=7.5, color=INK)
    ax.set_yticks(yy); ax.set_yticklabels([r[0] for r in rows]); ax.set_xlim(0, 4.3); ax.set_xlabel("effective number\nof evaluators"); fig.text(4.86 / W, 2.16 / Hh, "(c) What a pool is worth", fontsize=8, ha="left", va="bottom"); clean(ax)
    fig.savefig(f"{O}/fig2_rewardbench.pdf", dpi=300); fig.savefig(f"{O}/fig2_rewardbench.png", dpi=200); plt.close(fig)
if "4" in which:
    Mx = json.load(open(f"{FX}/mmlu_root3.json")); P = json.load(open(f"{FX}/plat_root2.json")); Q = json.load(open(f"{FX}/qa_root_r4.json")); Q5 = json.load(open(f"{FX}/qa_root_r5.json")); Q = dict(Q, **{"adj jury": Q5["adjudicated, hidden only where the jury dissents"], "adj all": Q5["adjudicated"]})
    W, Hh = 6.75, 2.3; fig = plt.figure(figsize=(W, Hh)); box = lambda x, y, w, h: fig.add_axes([x / W, y / Hh, w / W, h / Hh]); axs = [box(0.42, 0.62, 1.62, 1.38), box(2.62, 0.62, 1.72, 1.38), box(4.92, 0.62, 1.76, 1.38)]
    ax = axs[0]; b = np.array(Mx["phase"]["bins"]); ax.plot(b[:, 0], 100 * b[:, 1], "o-", color=BLUE, ms=3.2, lw=0.9, label="observed"); ax.plot(b[:, 0], 100 * b[:, 2], "s--", color=ORANGE, ms=3, lw=0.9, mfc="white", label="formula")
    for g, mk, x in (("HELM, both at least 80% right", "D", Mx["group_x"]["HELM, both at least 80% right"]), ("frontier x HELM top", "^", Mx["group_x"]["frontier x HELM top"]), ("frontier x frontier", "*", Mx["group_x"]["frontier x frontier"])):
        o = Mx["groups"][g]["observed"]; ax.errorbar([x], [100 * o[0]], yerr=[[100 * (o[0] - o[1])], [100 * (o[2] - o[0])]], fmt=mk, color=INK, ms=4.5 if mk != "*" else 6.5, elinewidth=0.8, zorder=6)
    gx = Mx["group_x"]; go = lambda g: 100 * Mx["groups"][g]["observed"][0]
    xf = gx["frontier x frontier"]; import os
    ax.text(gx["frontier x HELM top"] * 1.1, go("frontier x HELM top") - 3.4, "frontier ×\nHELM top", fontsize=7, va="center"); ax.text(11.3, 10.6, "HELM top pairs", fontsize=7, va="center")
    CQ = json.load(open(f"{FX}/mmlu_consensus.json"))["bound|12+"]
    if os.path.exists(f"{FX}/qa_mmlu_r6.json") and os.path.exists(f"{FX}/r6_calib.json"):
        s6 = json.load(open(f"{FX}/qa_mmlu_r6.json"))["share"]["overturned, all labels"]["frontier"]; c6 = json.load(open(f"{FX}/r6_calib.json"))["share"]["calibrated"]
        for (bv, blo, bhi), dx, lab_ in ((s6, 1.07, "+ overturned keys"), (c6, 1.145, "calibrated")):
            ax.errorbar([xf * dx], [100 * bv], yerr=[[100 * (bv - blo)], [100 * (bhi - bv)]], fmt="*", color=INK, mfc="white", ms=6.5, elinewidth=0.8, zorder=6); ax.text(xf * 1.25, 100 * bv + (0.6 if dx < 1.1 else 2.2), lab_, fontsize=7, va="center")
        ax.text(2.62, 12.0, "frontier\npairs", fontsize=7, va="center", ha="left"); R6LEG = True
    else:
        bv, blo, bhi, blab = CQ["frontier"], CQ["frontier_ci"][0], CQ["frontier_ci"][1], "if their unanimous\nanswers are right"
        ax.errorbar([xf], [100 * bv], yerr=[[100 * (bv - blo)], [100 * (bhi - bv)]], fmt="*", color=INK, mfc="white", ms=6.5, elinewidth=0.8, zorder=6); ax.text(xf * 1.1, 100 * bv + 1.5, blab, fontsize=7, va="center")
        ax.text(gx["frontier x frontier"] * 1.09, go("frontier x frontier") + 0.3, "frontier\npairs", fontsize=7, va="center")
    ax.set_xscale("log"); ax.set_xlim(2.5, 27); ax.set_xticks([3, 5, 10, 20]); ax.set_xticklabels(["3", "5", "10", "20"]); ax.minorticks_off(); ax.set_ylim(0, 57); ax.set_xlabel("models' error rate ÷ key's (log scale)"); ax.set_ylabel("covariance removed (%)"); ax.set_title(f"(a) MMLU: {Mx['n_models']} models", loc="left"); clean(ax, "both"); ax.legend(frameon=False, loc="upper right", handletextpad=0.3, borderpad=0.1, labelspacing=0.25, bbox_to_anchor=(1.02, 1.02))
    ax = axs[1]; gs_ = [("arithmetic", "arith-\nmetic\n(5 sets)"), ("logic and tables", "logic,\ntables\n(6 sets)"), ("11 sets with one answer", "these\n11\nsets"), ("reading (answer strings)", "reading,\nstrings\n(3 sets)")]; x = np.arange(len(gs_))
    bt = np.array([100 * P["groups"][g]["between"][0] for g, _ in gs_]); wt = np.array([100 * P["groups"][g]["within"][0] for g, _ in gs_]); sh = np.array([[100 * v for v in P["groups"][g]["share"]] for g, _ in gs_])
    ax.bar(x, bt, color=BLUE, width=0.6, label="from single-model rates"); ax.bar(x, wt, bottom=bt, color=AQUA, width=0.6, label="flawed items differ"); ax.errorbar(x, sh[:, 0], yerr=[sh[:, 0] - sh[:, 1], sh[:, 2] - sh[:, 0]], fmt="none", ecolor=INK, elinewidth=0.9, capsize=2)
    ax.set_xticks(x); ax.set_xticklabels([l for _, l in gs_], fontsize=7); ax.set_ylim(0, 132); ax.set_yticks([0, 25, 50, 75, 100]); ax.set_ylabel("covariance removed (%)"); ax.set_title("(b) 17 models, 8 labs, cleaned sets", loc="left"); clean(ax, "y"); ax.legend(frameon=False, loc="upper left", ncol=1, handletextpad=0.3, borderpad=0.1, labelspacing=0.2, handlelength=1.0)
    ax = axs[2]; rd = [("circular", "nothing\nhidden"), ("adj jury", "hidden in\njury cell"), ("adj all", "hidden in\nall cells")]; x = np.arange(len(rd))
    infl = [100 * Q[k]["inflating"][0] for k, _ in rd]; hid = [100 * Q[k]["hidden"][0] for k, _ in rd]; hl = [[100 * (Q[k]["hidden"][0] - Q[k]["hidden"][1]) for k, _ in rd], [100 * (Q[k]["hidden"][2] - Q[k]["hidden"][0]) for k, _ in rd]]
    il = [[100 * (Q[k]["inflating"][0] - Q[k]["inflating"][1]) for k, _ in rd], [100 * (Q[k]["inflating"][2] - Q[k]["inflating"][0]) for k, _ in rd]]
    ax.bar(x - 0.19, infl, width=0.36, color=ORANGE, label="inflating"); ax.bar(x + 0.19, hid, width=0.36, color=BLUE, label="hidden")
    ax.errorbar(x - 0.19, infl, yerr=il, fmt="none", ecolor=INK, elinewidth=0.8, capsize=1.5); ax.errorbar(x + 0.19, hid, yerr=hl, fmt="none", ecolor=INK, elinewidth=0.8, capsize=1.5)
    ax.set_xticks(x); ax.set_xticklabels([l for _, l in rd], fontsize=7); ax.set_ylim(0, 8.4); ax.set_ylabel("share of answers (%)"); ax.set_title("(c) Answer grading: both sides", loc="left"); clean(ax, "y"); ax.legend(frameon=False, loc="upper left", handletextpad=0.3, borderpad=0.1, labelspacing=0.2, handlelength=1.0, fontsize=7)
    fig.savefig(f"{O}/fig4_root.pdf"); fig.savefig(f"{O}/fig4_root.png", dpi=200); plt.close(fig)
print("done", sorted(which))
