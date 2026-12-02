"""(2026-11-24; copy of mark2/mark_api2.py for wave 3: subsets all, test or train) Gemini and GPT judges for the swap experiment: the same prompt as every other judge,
one letter back, reasoning off (or the lowest setting the API accepts). An answer that is not a letter is asked again
with the same prompt and the answer constrained to A or B. Direct calls in threads; a run can be repeated and only asks
for what is missing. Keys come from the environment only.
usage: python3 -I mark_api3.py pilot <judge> N | run <judge> <o|w> <all|test|train> [workers] | write <judge> | cost
  judges: MF gemini-3.5-flash, ML gemini-3.5-flash-lite (the 2.5 pair is not served to new keys), OM gpt-5.4-mini, ON gpt-5.4-nano
  o = responses in the stored order, w = swapped (the pair's b is shown as "Response A")."""
import os as _os
_R = _os.path.dirname(_os.path.abspath(__file__))
while not _os.path.exists(_os.path.join(_R, ".repo_root")) and _os.path.dirname(_R) != _R: _R = _os.path.dirname(_R)
import sys, os, re, json, threading
sys.path.insert(0, (_R + "/work/mark2")); from mark_common import judge_prompt; import api_llm
D = (_R + "/work/more"); R = f"{D}/api_raw"; os.makedirs(R, exist_ok=True)
J = {"MF": ("gemini", "gemini-3.5-flash", 0, 8, (1.50, 9.00)), "ML": ("gemini", "gemini-3.5-flash-lite", "minimal", 8, (0.50, 3.00)),
     "OM": ("openai", "gpt-5.4-mini", "none", 16, (0.75, 4.50)), "ON": ("openai", "gpt-5.4-nano", "none", 16, (0.20, 1.25))}   # provider, model, reasoning, max tokens, $ per million (in, out)
ALL = [json.loads(l) for l in open((_R + "/work/mark/data/pairs.jsonl"))]
def letter(t):                                   # strict: the answer must BE the letter ("A", "**B**", "Response A", "Response B is ..."), not merely contain one
    t = (t or "").strip()
    if t.startswith("{"):
        try: t = str(json.loads(t).get("choice", ""))
        except Exception: return None
    m = re.match(r"^[\s\*\"'`(\[]*(?:Response\s+)?([AB])(?![A-Za-z])(.*)$", t, re.S)
    if not m: return None
    after = m.group(2)[:1]; rest = m.group(2).strip(" \t\n*.\"'`)]:")
    ok = rest == "" or after in ("*", ".", ",", ":", ")", "\n") or m.group(0).lstrip(" *\"'`([").startswith("Response") or rest[:2] == "is"
    return m.group(1) if ok else None
def ask(tag, r, order, forced=False):
    prov, model, think, mtok, _ = J[tag]; s = dict(r, a=r["b"], b=r["a"]) if order == "w" else r
    kw = {"temperature": 0} if prov == "gemini" else {}
    if forced: kw["enum"] = ("A", "B")                                              # same prompt; the answer is constrained to A or B
    x = api_llm.call(prov, model, judge_prompt(s), 20 if forced else mtok, think, **kw)
    return dict(id=r["id"], text=x["text"], label=letter(x["text"]), forced=forced, tin=x["tin"], tout=x["tout"], tth=x["tth"], finish=x["finish"], err=x["err"])
def load(tag, order):
    o = {}; f = f"{R}/{tag}{order}.jsonl"
    if os.path.exists(f):
        for l in open(f):
            x = json.loads(l); x["label"] = letter(x.get("text"))                    # always re-read the text with the strict rule
            if x["label"] or x["id"] not in o: o[x["id"]] = x
    return o
cmd = sys.argv[1]
if cmd == "pilot":
    tag, n = sys.argv[2], int(sys.argv[3]); rows = [r for r in ALL if r["split"] == "test"][:n]; res = [ask(tag, r, "o") for r in rows]
    ok = sum(x["label"] is not None for x in res); ag = sum(x["label"] == r["human"] for x, r in zip(res, rows)); pi, po = J[tag][4]
    ti = sum(x["tin"] for x in res) / n; to = sum(x["tout"] + 0 for x in res) / n; th = sum(x["tth"] for x in res) / n
    print(f"pilot {tag} {J[tag][1]} (reasoning {J[tag][2]}): parsed {ok}/{n}, agrees with the human vote {ag}; mean tokens in {ti:.0f}, out {to:.1f}, thinking {th:.1f}; errors {[x['err'] for x in res if x['err']][:2]}")
    print(f"  texts {[x['text'] for x in res][:8]}; finish {sorted(set(str(x['finish']) for x in res))}")
    print(f"  cost at standard prices: 15,000 pairs ${(ti * pi + max(to, to + 0) * po) * 15000 / 1e6:.2f}; 3,000 swapped test pairs ${(ti * pi + to * po) * 3000 / 1e6:.2f}")
elif cmd == "run":
    tag, order, subset = sys.argv[2:5]; W = int(sys.argv[5]) if len(sys.argv) > 5 else 12
    rows = [r for r in ALL if subset == "all" or r["split"] == subset]; have = load(tag, order); todo = [r for r in rows if not (have.get(r["id"]) or {}).get("label")]
    print(f"{tag}{order}: {len(rows)} pairs, {len(rows) - len(todo)} done, {len(todo)} to ask", flush=True); lock = threading.Lock(); k = bad = 0
    again = {i for i, x in have.items() if not x.get("label")}                      # an answer that was not a letter is asked again with the answer constrained to A or B
    with open(f"{R}/{tag}{order}.jsonl", "a") as f:
        for r, x in api_llm.run_many(lambda r: ask(tag, r, order, r["id"] in again), todo, W):
            with lock:
                f.write(json.dumps(x) + "\n"); f.flush(); k += 1; bad += x["label"] is None
                if k % 1000 == 0: print(f"  {k}/{len(todo)}, without a label {bad}", flush=True)
    have = load(tag, order); print(f"{tag}{order}: labels {sum(1 for r in rows if (have.get(r['id']) or {}).get('label'))}/{len(rows)}; last errors {[x['err'] for x in have.values() if x.get('err')][-2:]}")
elif cmd == "write":
    tag = sys.argv[2]; os.makedirs(f"{D}/labels2", exist_ok=True); o = load(tag, "o"); w = load(tag, "w"); flip = {"A": "B", "B": "A"}
    with open(f"{D}/api_{tag}_stored.jsonl", "w") as f:
        for i, x in o.items():
            if x.get("label"): f.write(json.dumps(dict(id=i, label=x["label"])) + "\n")
    with open(f"{D}/labels2/{tag}w_train.jsonl", "w") as f:                             # swapped order, written for the stored order
        for i, x in w.items():
            if x.get("label"): f.write(json.dumps(dict(id=i, shown=x["label"], label=flip[x["label"]])) + "\n")
    both = [i for i in w if w[i].get("label") and (o.get(i) or {}).get("label")]
    print(f"{tag}: stored order {sum(1 for x in o.values() if x.get('label'))} labels, swapped {sum(1 for x in w.values() if x.get('label'))}; same response preferred in both orders {sum(o[i]['label'] == flip[w[i]['label']] for i in both)}/{len(both)}; picks the letter A: stored {sum(x.get('label') == 'A' for x in o.values()) / max(1, len(o)):.3f}, swapped {sum(x.get('label') == 'A' for x in w.values()) / max(1, len(w)):.3f}")
elif cmd == "cost":
    tot = {}
    for tag in J:
        for order in "ow":
            x = load(tag, order).values(); f = f"{R}/{tag}{order}.jsonl"
            if not os.path.exists(f): continue
            allx = [json.loads(l) for l in open(f)]; pi, po = J[tag][4]; c = sum(y["tin"] * pi + y["tout"] * po for y in allx) / 1e6
            tot[J[tag][0]] = tot.get(J[tag][0], 0) + c; print(f"{tag}{order}: {len(allx)} calls, ${c:.2f}")
    print({k: round(v, 2) for k, v in tot.items()})
