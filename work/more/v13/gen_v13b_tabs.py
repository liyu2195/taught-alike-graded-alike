"""(2026-11-25) Appendix tables of version 13.1: recusal without labels or provenance on the swap students (tab_recfree13.tex) and on public
verdicts (tab_recpub13.tex). Reads v13/v13_recuse_free.json, v13_recuse_stress.json, v13_adaptive.json, v13_ah_crown.json,
v12/v12_recuse.json. usage: python3 -I gen_v13b_tabs.py <paper source folder>"""
import os as _os
_R = _os.path.dirname(_os.path.abspath(__file__))
while not _os.path.exists(_os.path.join(_R, ".repo_root")) and _os.path.dirname(_R) != _R: _R = _os.path.dirname(_R)
import sys, json
from decimal import Decimal, ROUND_HALF_UP
O = sys.argv[1]; V = (_R + "/work/more/v13")
FR = json.load(open(f"{V}/v13_recuse_free.json")); ST = json.load(open(f"{V}/v13_recuse_stress.json")); AD = json.load(open(f"{V}/v13_adaptive.json"))
CR = json.load(open(f"{V}/v13_ah_crown.json")); R12 = json.load(open((_R + "/work/more/v12/v12_recuse.json")))
def r(x, d=2):
    s = str(Decimal(repr(float(x))).quantize(Decimal(1).scaleb(-d), rounding=ROUND_HALF_UP))
    if s.startswith("-") and float(s) == 0: s = s[1:]
    return s.replace("-", "$-$")
B = ("T", "O", "L8")
rows = [("Judge groups found: API / open-weight", ["yes"] * 3),
        ("Models given their teacher's group", [FR[b]["kin_correct"] for b in B]),
        ("One judge (mean over judges)", [r(AD["swap"]["per_base"][b]["one"]) for b in B]),
        ("All judges", [r(AD["swap"]["per_base"][b]["all"]) for b in B]),
        ("Recusal by known teacher", [r(R12[b]["M2"]["rho_all"]) for b in B]),
        ("Recusal found from agreement", [r(FR[b]["rho_free_raw"]) for b in B]),
        ("\\quad mixed with all judges ($w$)", [f"{r(AD['swap']['per_base'][b]['adaptive'])} ({r(AD['swap']['per_base'][b]['w'])})" for b in B]),
        ("\\quad cross-half (ceiling)", [f"{r(ST['half'][b])} ({r(R12[b]['cross_half']['ceiling'])})" for b in B]),
        ("\\quad any judge left out: min / mean", [f"{r(ST['loo'][b]['min'])} / {r(ST['loo'][b]['mean'])}" for b in B]),
        ("\\quad one judge of each group", [r(ST["panel"][b]["1"]["free"]) for b in B]),
        ("\\quad 1 / 2 / 3 judges in the wrong group", [" / ".join(r(ST["mis"][b][k]["mean"]) for k in ("1", "2", "3")) for b in B]),
        ("\\quad three / four groups", [f"{r(ST['k'][b]['3'])} / {r(ST['k'][b]['4'])}" for b in B])]
t = ["\\begin{tabular}{@{}lccc@{}}", "\\toprule", " & SmolLM2-1.7B & OLMo-2-1B & Llama-3.1-8B \\\\", "\\midrule"]
t += [f"{a} & " + " & ".join(v) + " \\\\" for a, v in rows]
t += ["\\bottomrule", "\\end{tabular}"]
open(f"{O}/tab_recfree13.tex", "w").write("\n".join(t) + "\n")
cols = [("ah_core", "Arena-Hard, 4 judges"), ("ah_full", "Arena-Hard, 5 judges"), ("wild", "Arena battles, our judges")]
def cell(k, m):
    p, c = AD[k]["point"], AD[k]["ci"]
    return f"{r(p[m])} [{r(c[m][0])}, {r(c[m][1])}]"
rows2 = [("Chatbots", [str(AD[k]["models"]) for k, _ in cols]),
         ("One judge (mean over judges)", [cell(k, "one") for k, _ in cols]), ("Best single judge (picked with labels)", [cell(k, "best") for k, _ in cols]),
         ("All judges", [cell(k, "all") for k, _ in cols]), ("Recusal found from agreement", [cell(k, "recuse") for k, _ in cols]),
         ("\\quad mixed with all judges", [cell(k, "adaptive") for k, _ in cols]),
         ("Rank correlation of the two groups ($\\rho$)", [r(AD[k]["point"]["polar"]) for k, _ in cols]), ("Weight of recusal ($w$)", [r(AD[k]["point"]["w"]) for k, _ in cols]),
         ("Mixed minus one judge", [f"{r(AD[k]['adaptive-one']['point'])} [{r(AD[k]['adaptive-one']['ci'][0])}, {r(AD[k]['adaptive-one']['ci'][1])}]" for k, _ in cols]),
         ("Mixed minus all judges", [f"{r(AD[k]['adaptive-all']['point'], 3)} [{r(AD[k]['adaptive-all']['ci'][0], 3)}, {r(AD[k]['adaptive-all']['ci'][1], 3)}]" for k, _ in cols])]
t = ["\\begin{tabular}{@{}lccc@{}}", "\\toprule", " & " + " & ".join(n for _, n in cols) + " \\\\", "\\midrule"]
t += [f"{a} & " + " & ".join(v) + " \\\\" for a, v in rows2]
t += ["\\bottomrule", "\\end{tabular}"]
open(f"{O}/tab_recpub13.tex", "w").write("\n".join(t) + "\n")
print(open(f"{O}/tab_recfree13.tex").read()); print(open(f"{O}/tab_recpub13.tex").read())
