"""(2026-11-23) The root's phase diagram, frontier point: Claude Haiku 5.5, Sonnet 5.5, Opus 5.5 and Fable 5.2 answer the
5,406 MMLU-Redux questions that mmlu_root.py compares (5,321 'ok' + 85 re-keyed), zero-shot, one letter. Batch API, lowest effort (thinking
cannot be turned off), max_tokens 256; answers cut off by thinking are sent again with room. The key comes from the environment only.
usage: python3 -I mmlu_frontier.py pilot N | submit | status | fetch | rescue | cost"""
import os as _os
_R = _os.path.dirname(_os.path.abspath(__file__))
while not _os.path.exists(_os.path.join(_R, ".repo_root")) and _os.path.dirname(_R) != _R: _R = _os.path.dirname(_R)
import sys, os, re, json, time, random
D = (_R + "/work/story/frontier"); os.makedirs(D, exist_ok=True); BF = f"{D}/batches.json"
MODELS = {"haiku": "claude-haiku-5-5", "sonnet": "claude-sonnet-5-5", "opus": "claude-opus-5-5", "fable": "claude-fable-5-2"}
PRICE = {"haiku": (0.05, 0.25), "sonnet": (1.0, 5.0), "opus": (2.0, 10.0), "fable": (4.0, 20.0)}     # batch $ per million tokens, as in api_run.py
ROWS = [json.loads(l) for l in open((_R + "/work/story/mmlu_items_S.jsonl"))]
def user(r):
    opts = "\n".join(f"{'ABCD'[k]}) {c}" for k, c in enumerate(r["choices"]))
    return f"The following is a multiple-choice question about {r['subject'].replace('_', ' ')}.\n\n{r['question']}\n\n{opts}\n\nReply with the letter of the correct answer only."
def params(r, model, mt=256): return dict(model=model, max_tokens=mt, output_config={"effort": "low"}, messages=[{"role": "user", "content": user(r)}])
def letter(t):
    t = (t or "").strip()
    if len(t) == 1 and t in "ABCD": return t
    m = re.findall(r"\b([ABCD])\b", t); return m[-1] if m else None
cmd = sys.argv[1]
if cmd in ("pilot", "submit", "status", "fetch", "rescue"):
    import anthropic; cl = anthropic.Anthropic(max_retries=4)
if cmd == "pilot":
    n = int(sys.argv[2]); random.seed(7); pick = random.sample([r for r in ROWS if r["error_type"] == "ok"], n - 5) + [r for r in ROWS if r["error_type"] != "ok"][:5]
    for lab, model in MODELS.items():
        ti = to = bad = 0; right = 0
        for r in pick:
            m = cl.messages.create(**params(r, model)); t = "".join(b.text for b in m.content if b.type == "text"); L = letter(t)
            ti += m.usage.input_tokens; to += m.usage.output_tokens; bad += L is None; right += L is not None and "ABCD".index(L) == r["corrected"]
        pi, po = PRICE[lab]; per = (ti / n * pi + to / n * po) / 1e6
        print(f"{lab}: mean in {ti / n:.0f}, mean out {to / n:.0f}, unparsed {bad}/{n}, right (corrected key) {right}/{n}; batch cost for {len(ROWS)} items ~${per * len(ROWS):.2f}", flush=True)
elif cmd == "submit":
    B = json.load(open(BF)) if os.path.exists(BF) else {}
    for lab in sys.argv[2:] or list(MODELS):
        if lab in B: print(lab, "already submitted"); continue
        reqs = [{"custom_id": f"m{r['n']}", "params": params(r, MODELS[lab])} for r in ROWS]
        b = cl.messages.batches.create(requests=reqs); B[lab] = dict(id=b.id, model=MODELS[lab], n=len(reqs), created=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
        json.dump(B, open(BF, "w"), indent=1); print(lab, b.id, len(reqs), b.processing_status, flush=True)
elif cmd == "status":
    for lab, x in json.load(open(BF)).items():
        b = cl.messages.batches.retrieve(x["id"]); c = b.request_counts
        print(f"{lab:9s} {b.processing_status:12s} processing {c.processing} succeeded {c.succeeded} errored {c.errored} expired {c.expired}")
elif cmd == "fetch":
    for lab, x in json.load(open(BF)).items():
        out = f"{D}/{lab}.jsonl"
        if os.path.exists(out) and sum(1 for _ in open(out)) == x["n"]: continue
        b = cl.messages.batches.retrieve(x["id"])
        if b.processing_status != "ended": print(lab, "not ended"); continue
        with open(out, "w") as f:
            for r in cl.messages.batches.results(x["id"]):
                o = dict(custom_id=r.custom_id, type=r.result.type)
                if r.result.type == "succeeded":
                    m = r.result.message; o.update(text="".join(bl.text for bl in m.content if bl.type == "text"), stop=m.stop_reason, tin=m.usage.input_tokens, tout=m.usage.output_tokens)
                f.write(json.dumps(o) + "\n")
        print(lab, "fetched", x["n"], flush=True)
elif cmd == "rescue":
    B = json.load(open(BF)); byn = {f"m{r['n']}": r for r in ROWS}
    for lab in [l for l in list(B) if "_" not in l]:
        if f"{lab}_r" in B or not os.path.exists(f"{D}/{lab}.jsonl"): continue
        bad = [o["custom_id"] for o in map(json.loads, open(f"{D}/{lab}.jsonl")) if o["type"] != "succeeded" or letter(o.get("text")) is None]
        if not bad: print(lab, "nothing to rescue"); continue
        reqs = [{"custom_id": c, "params": params(byn[c], B[lab]["model"], 1500)} for c in bad]
        b = cl.messages.batches.create(requests=reqs); B[f"{lab}_r"] = dict(id=b.id, model=B[lab]["model"], n=len(reqs), created=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
        json.dump(B, open(BF, "w"), indent=1); print(lab, "rescue", b.id, len(reqs), flush=True)
elif cmd == "cost":
    tot = 0
    for lab in json.load(open(BF)):
        f = f"{D}/{lab}.jsonl"
        if not os.path.exists(f): continue
        ti = sum(json.loads(l).get("tin", 0) for l in open(f)); to = sum(json.loads(l).get("tout", 0) for l in open(f))
        pi, po = PRICE[lab.split("_")[0]]; c = (ti * pi + to * po) / 1e6; tot += c; print(f"{lab}: ${c:.2f}")
    print(f"total ${tot:.2f}")
