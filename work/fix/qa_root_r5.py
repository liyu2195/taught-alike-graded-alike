"""(2026-11-23) Round 5 of the human check: an outside adjudication of the ten answers on which settled human verdicts
contradict the audit, Opus and Fable together. Each of the ten, and ten control answers from the same cells on which the settled verdict
agrees with the audit, was judged by five workers who took part in no earlier round (one task per worker). The adjudicated verdict of an
answer is the majority of its five NEW labels among Right / Wrong (at least three such labels and a strict majority; otherwise unsettled).
Then the root of answer grading is recomputed with the adjudicated verdicts in place of the earlier ones for the twenty re-examined
answers ("adjudicated" reading), next to the three earlier readings.
usage: python3 -I qa_root_r5.py   (reads human/rounds/R5.jsonl; writes qa_root_r5.json)"""
import os as _os
_R = _os.path.dirname(_os.path.abspath(__file__))
while not _os.path.exists(_os.path.join(_R, ".repo_root")) and _os.path.dirname(_R) != _R: _R = _os.path.dirname(_R)
import json, collections, numpy as np, pandas as pd
from scipy.stats import fisher_exact
src = open((_R + "/work/fix/qa_root_r4.py")).read(); exec(src[src.index("import json"):src.index('OUT = {"pool": N}')])       # P, a, O, F, hv, pat, strata, run of the round-4 analysis
K = pd.read_csv((_R + "/work/fix/tasks_key_r5_private.csv")).set_index("item"); TRUE = {"C01": "R", "C02": "R", "C03": "R", "C04": "R", "C05": "R", "C06": "W", "C07": "W", "C08": "W", "C09": "W", "C10": "W"}
rows = [json.loads(l) for l in open((_R + "/work/human/rounds/R5.jsonl"))]; lab = collections.defaultdict(list); chk = []; workers = set()
for item, l, host, note, sec, status, appr, wk in rows:
    workers.add(wk)
    if item.startswith("C"): chk.append((item, l, l == TRUE[item]))
    else: lab[item.split("-")[0]].append((l, host, note, sec, wk))
OUT = {"labels": len(rows), "workers": len(workers), "checks": dict(n=len(chk), right=int(sum(c[2] for c in chk)), wrong=[c[:2] for c in chk if not c[2]]), "answers": {}}
print(f"{len(rows)} labels from {len(workers)} workers; attention checks right {OUT['checks']['right']} of {len(chk)} {OUT['checks']['wrong']}; median seconds {np.median([r[4] for r in rows]):.0f}")
SLIPS = {"Q0403": "Dubai", "Q0402": "Louisiana Purchase", "Q0420": "Air Marshal", "Q0405": "Spotlight"}; res = {}
for item in K.index:
    L = [x[0] for x in lab.get(item, [])]; nR, nW, nU = L.count("R"), L.count("W"), L.count("U"); v = ("R" if nR > nW else "W") if (nR + nW >= 3 and nR != nW) else None
    k = K.loc[item]; aud = "R" if k.audit else "W"
    res[item] = dict(kind=k.kind, cell=k.cell[:1], audit=aud, earlier=k.human, n=len(L), R=nR, W=nW, U=nU, panel=v, sides_with_audit=(None if v is None else v == aud), question=k.question[:90], answer=k.answer[:40], dup_workers=len(L) - len({x[4] for x in lab.get(item, [])}))
OUT["answers"] = res; con = {i: r for i, r in res.items() if r["kind"] == "contradicted"}; ctl = {i: r for i, r in res.items() if r["kind"] == "control"}
print("the ten contradicted answers (audit / earlier humans / panel R-W-U / panel verdict):")
for i, r in con.items(): print(f"   {i} {'*' if i in SLIPS else ' '} {r['question'][:62]:62s} | {r['answer'][:24]:24s} | {r['audit']} / {r['earlier']} / {r['R']}-{r['W']}-{r['U']} / {r['panel']} -> {'sides with the audit' if r['sides_with_audit'] else 'unsettled' if r['panel'] is None else 'upholds the contradiction'}")
print("the ten controls:")
for i, r in ctl.items(): print(f"   {i}   {r['question'][:62]:62s} | {r['answer'][:24]:24s} | {r['audit']} / {r['earlier']} / {r['R']}-{r['W']}-{r['U']} / {r['panel']}")
over = sum(r["sides_with_audit"] is True for r in con.values()); uph = sum(r["sides_with_audit"] is False for r in con.values()); uns = sum(r["panel"] is None for r in con.values())
slip_over = sum(con[i]["sides_with_audit"] is True for i in SLIPS); ctl_ok = sum(r["panel"] == r["earlier"] for r in ctl.values()); ctl_flip = sum(r["panel"] is not None and r["panel"] != r["earlier"] for r in ctl.values())
OUT["summary"] = dict(overturned=over, upheld=uph, unsettled=uns, slips_overturned=slip_over, controls_confirmed=ctl_ok, controls_flipped=ctl_flip, controls_unsettled=10 - ctl_ok - ctl_flip)
print(f"panel sides with the audit, Opus and Fable on {over} of 10 contradicted answers, upholds the contradiction on {uph}, unsettled {uns}; of my four 'slips' it overturns {slip_over}; controls confirmed {ctl_ok} of 10 (flipped {ctl_flip})")
# the adjudicated reading: the panel's verdict replaces the earlier one for the twenty re-examined answers (unsettled: left out)
h0 = hv(["r4", "icml", "acl"]); h = h0.copy()
for i, r in res.items():
    j = int(K.loc[i, "pool_row"]); h[j] = np.nan if r["panel"] is None else float(r["panel"] == "R")
OUT["adjudicated"] = run(h, label="adjudicated: the panel's verdicts replace the earlier ones for the twenty re-examined answers")
OUT["adjudicated, hidden only where the jury dissents"] = run(h, zero_cells=("2", "3", "4"), label="adjudicated; cells where every grader and the audit agree set to zero")
t = OUT["adjudicated"]["strata"]; x1 = sum(t[k]["humans_against_audit"] for k in t if k[0] == "1"); n1 = sum(t[k]["human_items"] for k in t if k[0] == "1"); x2 = sum(t[k]["humans_against_audit"] for k in t if k[0] in "234"); n2 = sum(t[k]["human_items"] for k in t if k[0] in "234")
p = fisher_exact([[x1, n1 - x1], [x2, n2 - x2]])[1]; OUT["jury_dissent_contrast"] = dict(jury_dissents=[int(x1), int(n1)], others=[int(x2), int(n2)], fisher_p=float(p))
print(f"after adjudication, humans contradict the audit, Opus and Fable together on {x1} of {n1} answers where the five-lab jury dissents and on {x2} of {n2} where it does not (Fisher p = {p:.3f})")
agree3 = (O == a) & (F == a); st = np.isfinite(h) & agree3; OUT["settled_agree3"] = int(st.sum()); OUT["contradictions_agree3"] = int(((h == 1) != a)[st].sum())
print(f"settled answers where audit = Opus = Fable: {int(st.sum())}; contradicted after adjudication: {OUT['contradictions_agree3']}")
json.dump(OUT, open((_R + "/work/fix/qa_root_r5.json"), "w"), indent=1, default=lambda x: None if x is None else (bool(x) if isinstance(x, np.bool_) else float(x)))
