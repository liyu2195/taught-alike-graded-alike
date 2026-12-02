"""(2026-11-23) Round 6 of the human check: a blind check of the 35 MMLU-Redux questions with an unchanged key on which all twelve frontier models
choose the same other option. Per question the models' option was judged by two workers and the key's option by one (Right / Wrong / Cannot tell + a link); ten control
questions in the same format (models agree with the key): a correct and a wrong option, one judged twice and the other once. One task per worker.
Verdict (fixed before launch): "overturned" if both workers call the models' option Right and the third calls the key's option Wrong; "upheld" if the key's option is
called Right and neither worker calls the models' option Right; else "mixed". Readings: all labels; non-AI (the link is not a chatbot, an AI search or a search-result page);
strict (the link is a reference page: class A). Host classes come from hosts_r6.json, written without the labels (qa_mmlu_r6.py hosts lists the hosts only).
Then the key's share of the frontier's measured error covariance is recomputed with the overturned keys moved to the models' option.
usage: python3 -I qa_mmlu_r6.py hosts | python3 -I qa_mmlu_r6.py [file]   (reads human/rounds/R6.jsonl; writes qa_mmlu_r6.json)"""
import os as _os
_R = _os.path.dirname(_os.path.abspath(__file__))
while not _os.path.exists(_os.path.join(_R, ".repo_root")) and _os.path.dirname(_R) != _R: _R = _os.path.dirname(_R)
import sys, json, re, csv, collections, numpy as np
F = (_R + "/work/fix"); RF = sys.argv[2] if len(sys.argv) > 2 else (sys.argv[1] if len(sys.argv) > 1 and sys.argv[1] != "hosts" else (_R + "/work/human/rounds/R6.jsonl"))
rows = [json.loads(l) for l in open(RF)]; K = {r["item"]: r for r in csv.DictReader(open(f"{F}/tasks_key_r6_private.csv"))}
AI = {"chatgpt.com", "chat.openai.com", "openai.com", "gemini.google.com", "bard.google.com", "claude.ai", "anthropic.com", "perplexity.ai", "copilot.microsoft.com", "bing.com", "you.com", "poe.com", "phind.com", "meta.ai", "grok.com", "x.ai",
      "deepseek.com", "chat.deepseek.com", "google.com", "duckduckgo.com", "search.brave.com", "brave.com", "yahoo.com", "search.yahoo.com", "kagi.com", "ecosia.org", "startpage.com", "yandex.com", "baidu.com", "share.google", "g.co"}
REF = ("wikipedia.org", "britannica.com", "oup.com", "oxfordreference.com", "oxfordre.com", "cambridge.org", "sciencedirect.com", "springer.com", "wiley.com", "nature.com", "jstor.org", "tandfonline.com", "sagepub.com", "pearson.com", "mheducation.com",
       "cengage.com", "openstax.org", "khanacademy.org", "lumenlearning.com", "libretexts.org", "investopedia.com", "merriam-webster.com", "oyez.org", "justia.com", "ieee.org", "acm.org", "archive.org", "gutenberg.org", "collegeboard.org", "who.int",
       "un.org", "europa.eu", "oecd.org", "worldbank.org", "imf.org", "ourworldindata.org", "statista.com", "iea.org", "globalcarbonproject.org", "globalcarbonatlas.org", "mayoclinic.org", "clevelandclinic.org", "nhs.uk", "books.google.com",
       "encyclopedia.com", "newworldencyclopedia.org", "worldhistory.org", "history.com", "nobelprize.org", "loc.gov", "si.edu", "pbs.org", "bbc.co.uk", "nationalgeographic.com", "scholarpedia.org", "mathworld.wolfram.com", "physicsclassroom.com",
       "msdmanuals.com", "merckmanuals.com", "medlineplus.gov", "uptodate.com", "elsevier.com", "routledge.com", "bloomsbury.com", "macmillanlearning.com", "wwnorton.com", "taylorfrancis.com", "degruyter.com", "ssrn.com", "arxiv.org", "plos.org")
def auto(h):
    h = (h or "").lower().strip()
    if not h or h.startswith("bad:"): return "C"
    if h in AI or h.endswith(".ai") or any(h == a or h.endswith("." + a) for a in AI if a not in ("google.com", "yahoo.com", "brave.com")): return "C"
    if h in ("books.google.com", "scholar.google.com", "patents.google.com", "sites.google.com", "docs.google.com", "drive.google.com", "translate.google.com"): return "A" if h == "books.google.com" else "B"
    if h.endswith("google.com") or h.endswith("yahoo.com"): return "C"
    if re.search(r"\.(edu|gov|mil|int)$", h) or re.search(r"\.(edu|gov|ac|gob|gouv)\.[a-z]{2}$", h) or re.search(r"\.ac\.[a-z]{2}$", h): return "A"
    if any(h == r or h.endswith("." + r) for r in REF): return "A"
    return None
hosts = sorted({r[2] for r in rows})
try: HC = json.load(open(f"{F}/hosts_r6.json"))
except FileNotFoundError: HC = {}
if len(sys.argv) > 1 and sys.argv[1] == "hosts":                       # blind step: hosts only, no labels
    cnt = collections.Counter(r[2] for r in rows)
    for h in hosts: print(f"{cnt[h]:3d}  {auto(h) or '?'}  {h}")
    print(len(rows), "labels;", len(hosts), "hosts; unclassified:", [h for h in hosts if auto(h) is None and h not in HC]); sys.exit()
cls = lambda h: auto(h) or HC.get(h, "B")
D = (_R + "/work/story"); ROWS = [json.loads(l) for l in open(f"{D}/mmlu_items_S.jsonl")]
lab = collections.defaultdict(list); workers = collections.Counter()
for item, l, host, note, sec, status, appr, wk in rows: lab[item].append(dict(l=l, host=host, cls=cls(host), sec=sec, wk=wk)); workers[wk] += 1
Q = collections.defaultdict(dict)
for item, k in K.items(): Q[int(k["n"])][k["role"]] = item
def verdict(n, keep):
    q = Q[n]; m = [x["l"] for x in lab.get(q["models"], []) if keep(x)]; k = [x["l"] for x in lab.get(q["key"], []) if keep(x)]
    if len(m) < 2 or len(k) < 1: return "incomplete", m, k
    if m.count("R") == 2 and k[0] == "W": return "overturned", m, k
    if k[0] == "R" and m.count("R") == 0: return "upheld", m, k
    return "mixed", m, k
READ = {"all labels": lambda x: True, "non-AI link": lambda x: x["cls"] in ("A", "B"), "reference link": lambda x: x["cls"] == "A"}
disp = sorted(n for n in Q if "models" in Q[n]); ctrl = sorted(n for n in Q if "control correct" in Q[n]); OUT = {"labels": len(rows), "workers": len(workers), "max_tasks_per_worker": max(workers.values()) if workers else 0,
       "median_seconds": float(np.median([r[4] for r in rows])) if rows else None, "host_classes": dict(collections.Counter(cls(r[2]) for r in rows)), "readings": {}, "questions": {}}
for nm, keep in READ.items():
    V = {n: verdict(n, keep) for n in disp}; c = collections.Counter(v[0] for v in V.values()); o = dict(c)
    ml = [x["l"] for n in disp for x in lab.get(Q[n]["models"], []) if keep(x)]; kl = [x["l"] for n in disp for x in lab.get(Q[n]["key"], []) if keep(x)]
    cc = [x["l"] for n in ctrl for x in lab.get(Q[n]["control correct"], []) if keep(x)]; cw = [x["l"] for n in ctrl for x in lab.get(Q[n]["control wrong"], []) if keep(x)]
    against = {n: sum(l == "R" for l in V[n][1]) + sum(l == "W" for l in V[n][2]) for n in disp}; forkey = {n: sum(l == "W" for l in V[n][1]) + sum(l == "R" for l in V[n][2]) for n in disp}
    o.update(n_labels=len(ml) + len(kl) + len(cc) + len(cw), models_R=ml.count("R"), models_W=ml.count("W"), models_U=ml.count("U"), key_R=kl.count("R"), key_W=kl.count("W"), key_U=kl.count("U"),
             ctrl_correct_R=cc.count("R"), ctrl_correct_W=cc.count("W"), ctrl_correct_U=cc.count("U"), ctrl_wrong_R=cw.count("R"), ctrl_wrong_W=cw.count("W"), ctrl_wrong_U=cw.count("U"),
             against_key_3=sum(v == 3 for v in against.values()), against_key_2plus=sum(v >= 2 for v in against.values()), for_key_2plus=sum(v >= 2 for v in forkey.values()), for_key_3=sum(v == 3 for v in forkey.values()),
             more_against_than_for=sum(against[n] > forkey[n] for n in disp), more_for_than_against=sum(forkey[n] > against[n] for n in disp), overturned_list=[n for n in disp if V[n][0] == "overturned"], upheld_list=[n for n in disp if V[n][0] == "upheld"])
    OUT["readings"][nm] = o
    for n in disp: OUT["questions"].setdefault(n, {})[nm] = dict(verdict=V[n][0], models="".join(V[n][1]), key="".join(V[n][2]), against=against[n], forkey=forkey[n])
    print(f"{nm}: {o['n_labels']} labels | models' option R-W-U {o['models_R']}-{o['models_W']}-{o['models_U']} | key's option R-W-U {o['key_R']}-{o['key_W']}-{o['key_U']} | controls: correct R-W-U {o['ctrl_correct_R']}-{o['ctrl_correct_W']}-{o['ctrl_correct_U']}, wrong R-W-U {o['ctrl_wrong_R']}-{o['ctrl_wrong_W']}-{o['ctrl_wrong_U']}")
    print(f"    verdicts: overturned {o.get('overturned', 0)}, upheld {o.get('upheld', 0)}, mixed {o.get('mixed', 0)}, incomplete {o.get('incomplete', 0)} | labels against the key: all three {o['against_key_3']}, two or more {o['against_key_2plus']}; for the key: two or more {o['for_key_2plus']}; more against than for {o['more_against_than_for']}, more for than against {o['more_for_than_against']}")
byn = {r["n"]: r for r in ROWS}
for n in disp:
    q = OUT["questions"][n]; r = byn[n]; k0 = K[Q[n]["key"]]; q["subject"] = r["subject"]; q["question"] = r["question"][:80]; q["hosts_models"] = [x["host"] for x in lab.get(Q[n]["models"], [])]; q["hosts_key"] = [x["host"] for x in lab.get(Q[n]["key"], [])]
    print(f"   {n:5d} {r['subject'][:22]:22s} models' option {q['all labels']['models'] or '--':3s} key's option {q['all labels']['key'] or '-':2s} -> {q['all labels']['verdict']:10s} | reference links only: {q['reference link']['verdict']:10s} | {r['question'][:60]}")
# the key's share of the frontier's measured error covariance with the overturned keys moved to the models' option
src = open(f"{F}/mmlu_consensus.py").read(); pre = src[src.index("D = (_R + \"/work/story\")"):src.index("def stats(cols):")]; exec(pre)
HCm = Hn["choice"]; hacc = 1 - EH.mean(1); topH = np.argsort(-hacc)[:27]; Eo_h = Hn["E_o"].astype(float); Eo_f = (CH != key).astype(float); cons = np.array([np.bincount(CH[:, i][CH[:, i] >= 0], minlength=4).argmax() for i in range(N)])
def share_cols(Em, Ee, idx, cols):
    a, b = np.triu_indices(len(idx), 1); Cm = np.cov(Em[idx][:, cols]); Ce = np.cov(Ee[idx][:, cols]); return float(1 - Ce[a, b].mean() / Cm[a, b].mean())
rb = np.random.default_rng(41); RES = [rb.choice(N, N) for _ in range(300)]; rowof = {r["n"]: i for i, r in enumerate(ROWS)}; OUT["share"] = {}
def shares(ns):
    cor2 = cor.copy(); idx = np.array([rowof[n] for n in ns], int)
    if len(idx): cor2[idx] = cons[idx]
    Ef2 = (CH != cor2).astype(float); Eh2 = (HCm != cor2).astype(float); bf = [share_cols(Eo_f, Ef2, np.arange(nF), c) for c in RES]; bh = [share_cols(Eo_h, Eh2, topH, c) for c in RES]
    return dict(n=len(ns), frontier=[share_cols(Eo_f, Ef2, np.arange(nF), np.arange(N)), float(np.quantile(bf, 0.025)), float(np.quantile(bf, 0.975))], helm_top=[share_cols(Eo_h, Eh2, topH, np.arange(N)), float(np.quantile(bh, 0.025)), float(np.quantile(bh, 0.975))],
                acc=[float(1 - Ef2.mean(1).max()), float(1 - Ef2.mean(1).min())])
SETS = {"Redux corrections only": [], "overturned, all labels": OUT["readings"]["all labels"]["overturned_list"], "overturned, reference links": OUT["readings"]["reference link"]["overturned_list"],
        "more labels against the key than for it": [n for n in disp if OUT["questions"][n]["all labels"]["against"] > OUT["questions"][n]["all labels"]["forkey"]], "all 35": disp}
for nm, ns in SETS.items(): OUT["share"][nm] = shares(ns); s = OUT["share"][nm]; print(f"key's share among frontier pairs, {nm} ({s['n']} questions re-keyed): {100 * s['frontier'][0]:.1f}% [{100 * s['frontier'][1]:.1f}, {100 * s['frontier'][2]:.1f}]; HELM top {100 * s['helm_top'][0]:.1f}%")
json.dump(OUT, open(f"{F}/qa_mmlu_r6.json", "w"), indent=1)
