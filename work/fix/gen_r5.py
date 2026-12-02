"""(2026-11-23) Tables of the answer-grading appendix after the round-5 adjudication:
tab_readings.tex (four readings; from qa_root_r4.json and qa_root_r5.json) and tab_ten.tex (the ten contradicted answers and the ten
controls with the panel's votes; from qa_root_r5.json). usage: python3 -I gen_r5.py"""
import os as _os
_R = _os.path.dirname(_os.path.abspath(__file__))
while not _os.path.exists(_os.path.join(_R, ".repo_root")) and _os.path.dirname(_R) != _R: _R = _os.path.dirname(_R)
import json
P = (_R + "/paper"); Q4 = json.load(open((_R + "/work/fix/qa_root_r4.json"))); Q5 = json.load(open((_R + "/work/fix/qa_root_r5.json")))
RD = [("Nothing hidden", Q4["circular"]), ("Adjudicated; hidden where|other labs dissent", Q5["adjudicated, hidden only where the jury dissents"]), ("Adjudicated; every cell", Q5["adjudicated"]), ("Rounds 1--4|at face value", Q4["face value"])]
def pc(v, d=1): return f"{100 * v[0]:.{d}f}\\% [{100 * v[1]:.{d}f}, {100 * v[2]:.{d}f}]"
def sh(v): return f"{100 * v[0]:.0f}\\% [{'$-' + format(abs(100 * v[1]), '.0f') + '$' if v[1] < -0.005 else format(abs(100 * v[1]), '.0f')}, {100 * v[2]:.0f}]"
rows = [("Audit wrong", lambda r: pc(r["eta"])), ("Opus error against the truth", lambda r: pc(r["p_opus"])), ("Inflating: audit wrong, both right", lambda r: pc(r["inflating"])),
        ("Hidden: audit and both wrong", lambda r: "0" if r["hidden"][2] < 1e-9 else pc(r["hidden"])), ("Both err, against the truth", lambda r: pc(r["co_true"])),
        ("Opus--Fable error correlation, true", lambda r: f"{r['phi_true'][0]:.2f} [{r['phi_true'][1]:.2f}, {r['phi_true'][2]:.2f}]"), ("Audit's share of error covariance", lambda r: sh(r["share"]))]
t = "\\begin{tabular}{@{}lcccc@{}}\n\\toprule\nQuantity & " + " & ".join(f"\\makecell{{{n.replace('; ', ';' + chr(92) * 2).replace('|', chr(92) * 2)}}}" for n, _ in RD) + " \\\\\n\\midrule\n"
for name, f in rows: t += name + " & " + " & ".join(f(r) for _, r in RD) + " \\\\\n"
open(f"{P}/tab_readings.tex", "w").write(t + "\\bottomrule\n\\end{tabular}\n")
SHOW = {"Q0403": ("What is Dubai the capital of?", "United Arab Emirates"), "Q0415": ("In what country is Malay?", "Malaysia"), "Q0418": ("Vine with heart shaped leaves and white flowers?", "Heart-leaf vine"),
        "Q0402": ("On which river did the exploration of the Louisiana Purchase begin?", "Mississippi River"), "Q0419": ("Which organisation runs the college in Annapolis known as ``The Academy''?", "United States Naval Academy"),
        "Q0420": ("What is the equivalent Royal Navy rank to an Air Marshal in the R.A.F.?", "Admiral of the Fleet"), "Q0409": ("Which battle ended Britain's support for the South?", "The Battle of Antietam"),
        "Q0414": ("What genre is The Script?", "Alternative rock"), "Q0416": ("What is the religion of David?", "Judaism"), "Q0405": ("Who was the screenwriter for Spotlight?", "Tom McCarthy"),
        "Q0401": ("Who was involved in the Mapp v.\\ Ohio case?", "Margaret Mapp and her husband"), "Q0404": ("From which European country does Limburger cheese originate?", "Germany"), "Q0406": ("What is Seungri's occupation?", "K-pop singer"),
        "Q0407": ("Who is the mother of Thomas Jefferson?", "Jane Randolph"), "Q0408": ("Under Article 1, what is the minimum age to serve in the House of Representatives?", "25"),
        "Q0410": ("The 2013--14 MacRobertson Shield, hosted in New Zealand, was in what sport?", "Netball"), "Q0411": ("Who played Sam in \\emph{Clarissa Explains It All}?", "Ben Savage"),
        "Q0412": ("How many medals did the United States win at the 2010 Winter Olympics?", "46"), "Q0413": ("What is the job of a justice of the peace?", "Administer oaths"), "Q0417": ("Which Roman coin was equivalent in value to four sesterces?", "Dupondius")}
A = Q5["answers"]; w = {"R": "right", "W": "wrong", None: "tie"}; cellname = {"1": "jury", "2": "key", "3": "other", "4": "none"}
def line(i):
    r = A[i]; out = ("upheld" if r["sides_with_audit"] is False else "overturned" if r["sides_with_audit"] else "unsettled") if r["kind"] == "contradicted" else ("confirmed" if r["panel"] == r["earlier"] else "unsettled" if r["panel"] is None else "flipped")
    return f"{SHOW[i][0]} & {SHOW[i][1]} & {cellname[r['cell']]} & {w[r['audit']]} & {w[r['earlier']]} & {r['R']}--{r['W']}--{r['U']} & {w[r['panel']]} & {out} \\\\\n"
order = ["Q0403", "Q0415", "Q0418", "Q0402", "Q0419", "Q0420", "Q0409", "Q0414", "Q0416", "Q0405"]; ctl = [i for i in A if A[i]["kind"] == "control"]; assert sorted(order) == sorted(i for i in A if A[i]["kind"] == "contradicted") and all(i in SHOW for i in A)
t = "\\begin{tabular}{@{}llcccccl@{}}\n\\toprule\nQuestion & Answer & Dissent & Audit & Earlier & Panel & Verdict & Outcome \\\\\n\\midrule\n\\multicolumn{8}{@{}l}{\\emph{Earlier verdict against the audit, Opus and Fable}}\\\\\n"
t += "".join(line(i) for i in order) + "\\midrule\n\\multicolumn{8}{@{}l}{\\emph{Controls: earlier verdict with the audit}}\\\\\n" + "".join(line(i) for i in sorted(ctl)) + "\\bottomrule\n\\end{tabular}\n"
open(f"{P}/tab_ten.tex", "w").write(t); print(open(f"{P}/tab_readings.tex").read()); print(t[:1500]); print(Q5["summary"], Q5["jury_dissent_contrast"])
