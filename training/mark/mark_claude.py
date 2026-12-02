"""(2026-11-23) Labeller C: Claude Haiku 5.5 picks the better of two responses for all 15,000 pairs (Batch API, lowest
effort, max_tokens 256; answers cut off by thinking are sent again with room). The key comes from the environment only.
usage: python3 -I mark_claude.py pilot N | submit | status | fetch | rescue | write"""
import os as _os
_R = _os.path.dirname(_os.path.abspath(__file__))
while not _os.path.exists(_os.path.join(_R, ".repo_root")) and _os.path.dirname(_R) != _R: _R = _os.path.dirname(_R)
import sys, os, re, json, time
sys.path.insert(0, (_R + "/work/mark")); from mark_common import judge_prompt
D = (_R + "/work/mark"); BF = f"{D}/claude_batches.json"; MODEL = "claude-haiku-5-5"
ROWS = [json.loads(l) for l in open(f"{D}/data/pairs.jsonl")]
def params(r, mt=700): return dict(model=MODEL, max_tokens=mt, output_config={"effort": "low"}, messages=[{"role": "user", "content": judge_prompt(r)}])
def letter(t):
    t = (t or "").strip()
    if t[:1] in ("A", "B") and (len(t) == 1 or not t[1].isalpha()): return t[0]
    m = re.findall(r"\b([AB])\b", t); return m[-1] if m else None
cmd = sys.argv[1]
if cmd in ("pilot", "submit", "status", "fetch", "rescue"):
    import anthropic; cl = anthropic.Anthropic(max_retries=4)
if cmd == "pilot":
    n = int(sys.argv[2]); ti = to = ok = agree = 0
    for r in ROWS[:n]:
        m = cl.messages.create(**params(r)); t = "".join(b.text for b in m.content if b.type == "text"); L = letter(t)
        ti += m.usage.input_tokens; to += m.usage.output_tokens; ok += L is not None; agree += L == r["human"]
    print(f"pilot {n}: parsed {ok}, agrees with the human vote {agree}; mean in {ti / n:.0f}, out {to / n:.0f}; batch cost for {len(ROWS)}: ${(ti / n * 0.05 + to / n * 0.25) * len(ROWS) / 1e6:.2f}")
elif cmd == "submit":
    B = json.load(open(BF)) if os.path.exists(BF) else {}
    if "main" not in B:
        b = cl.messages.batches.create(requests=[{"custom_id": r["id"], "params": params(r)} for r in ROWS])
        B["main"] = dict(id=b.id, n=len(ROWS), created=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())); json.dump(B, open(BF, "w"), indent=1)
    print(B["main"])
elif cmd == "status":
    for k, x in json.load(open(BF)).items():
        b = cl.messages.batches.retrieve(x["id"]); c = b.request_counts; print(k, b.processing_status, "processing", c.processing, "succeeded", c.succeeded, "errored", c.errored)
elif cmd == "fetch":
    for k, x in json.load(open(BF)).items():
        out = f"{D}/claude_{k}.jsonl"
        if os.path.exists(out) and sum(1 for _ in open(out)) == x["n"]: continue
        b = cl.messages.batches.retrieve(x["id"])
        if b.processing_status != "ended": print(k, "not ended"); continue
        with open(out, "w") as f:
            for r in cl.messages.batches.results(x["id"]):
                o = dict(custom_id=r.custom_id, type=r.result.type)
                if r.result.type == "succeeded":
                    m = r.result.message; o.update(text="".join(bl.text for bl in m.content if bl.type == "text"), stop=m.stop_reason, tin=m.usage.input_tokens, tout=m.usage.output_tokens)
                f.write(json.dumps(o) + "\n")
        print(k, "fetched", x["n"])
elif cmd == "rescue":
    B = json.load(open(BF)); byid = {r["id"]: r for r in ROWS}
    if "rescue" not in B:
        bad = [o["custom_id"] for o in map(json.loads, open(f"{D}/claude_main.jsonl")) if o["type"] != "succeeded" or letter(o.get("text")) is None]
        if bad:
            b = cl.messages.batches.create(requests=[{"custom_id": c, "params": params(byid[c], 2500)} for c in bad])
            B["rescue"] = dict(id=b.id, n=len(bad), created=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())); json.dump(B, open(BF, "w"), indent=1)
        print("to rescue", len(bad))
elif cmd == "write":
    L = {}; ti = to = 0
    for k in ("main", "rescue"):
        try:
            for o in map(json.loads, open(f"{D}/claude_{k}.jsonl")):
                ti += o.get("tin", 0); to += o.get("tout", 0); x = letter(o.get("text"))
                if x: L[o["custom_id"]] = x
        except FileNotFoundError: pass
    with open(f"{D}/labels_C.jsonl", "w") as f:
        for r in ROWS:
            if r["id"] in L: f.write(json.dumps(dict(id=r["id"], label=L[r["id"]])) + "\n")
    hum = {r["id"]: r["human"] for r in ROWS}
    print(f"labels {len(L)} of {len(ROWS)}; picks A {sum(v == 'A' for v in L.values()) / len(L):.3f}; agrees with the human vote {sum(v == hum[k] for k, v in L.items()) / len(L):.3f}; cost ${(ti * 0.05 + to * 0.25) / 1e6:.2f}")
