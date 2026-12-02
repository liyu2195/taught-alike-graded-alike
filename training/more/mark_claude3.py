"""(2026-11-24; copy of mark2/mark_claude2.py for wave 3: subsets all, test or train) Claude judges for the swap experiment (Batch API, lowest effort; answers cut off by
thinking are sent again with room). The key comes from the environment only.
usage: python3 -I mark_claude2.py <pilot N | submit | status | fetch | rescue | write> <haiku|sonnet> <o|w> <all|test|train>
  o = responses in the stored order, w = swapped (the pair's b is shown as "Response A"); labels are written both as shown and for the stored order."""
import os as _os
_R = _os.path.dirname(_os.path.abspath(__file__))
while not _os.path.exists(_os.path.join(_R, ".repo_root")) and _os.path.dirname(_R) != _R: _R = _os.path.dirname(_R)
import sys, os, re, json, time
sys.path.insert(0, (_R + "/work/mark2")); from mark_common import judge_prompt
D = (_R + "/work/more"); BF = f"{D}/claude3_batches.json"; MODELS = {"haiku": "claude-haiku-5-5", "sonnet": "claude-sonnet-5-5"}; TAG = {"haiku": "C", "sonnet": "CS"}
PRICE = {"haiku": (0.05, 0.25), "sonnet": (1.0, 5.0)}            # batch $ per million tokens, as used for the earlier runs of this project
cmd = sys.argv[1]; off = 1 if cmd == "pilot" else 0; mk, order, subset = sys.argv[2 + off], sys.argv[3 + off], sys.argv[4 + off]; KEY = f"{mk}_{order}_{subset}"
ROWS = [json.loads(l) for l in open((_R + "/work/mark/data/pairs.jsonl"))]; ROWS = [r for r in ROWS if subset == "all" or r["split"] == subset]
def shown(r): return dict(r, a=r["b"], b=r["a"]) if order == "w" else r
def params(r, mt=700): return dict(model=MODELS[mk], max_tokens=mt, output_config={"effort": "low"}, messages=[{"role": "user", "content": judge_prompt(shown(r))}])
def letter(t):
    t = (t or "").strip()
    if t[:1] in ("A", "B") and (len(t) == 1 or not t[1].isalpha()): return t[0]
    m = re.findall(r"\b([AB])\b", t); return m[-1] if m else None
if cmd in ("pilot", "submit", "status", "fetch", "rescue"):
    import anthropic; cl = anthropic.Anthropic(max_retries=4)
B = json.load(open(BF)) if os.path.exists(BF) else {}
if cmd == "pilot":
    n = int(sys.argv[2]); ti = to = ok = agree = 0
    for r in ROWS[:n]:
        m = cl.messages.create(**params(r)); t = "".join(b.text for b in m.content if b.type == "text"); L = letter(t)
        ti += m.usage.input_tokens; to += m.usage.output_tokens; ok += L is not None; agree += (L == r["human"]) if order == "o" else (L is not None and L != r["human"])
    pi, po = PRICE[mk]; print(f"pilot {mk} {order} {n}: parsed {ok}, agrees with the human vote {agree}; mean in {ti / n:.0f}, out {to / n:.0f}; batch cost for {len(ROWS)} requests: ${(ti / n * pi + to / n * po) * len(ROWS) / 1e6:.2f}")
elif cmd == "submit":
    if KEY not in B:
        b = cl.messages.batches.create(requests=[{"custom_id": r["id"], "params": params(r)} for r in ROWS])
        B[KEY] = dict(main=dict(id=b.id, n=len(ROWS), created=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))); json.dump(B, open(BF, "w"), indent=1)
    print(KEY, B[KEY])
elif cmd == "status":
    for k, x in B.get(KEY, {}).items():
        b = cl.messages.batches.retrieve(x["id"]); c = b.request_counts; print(KEY, k, b.processing_status, "processing", c.processing, "succeeded", c.succeeded, "errored", c.errored)
elif cmd == "fetch":
    for k, x in B.get(KEY, {}).items():
        out = f"{D}/claude3_{KEY}_{k}.jsonl"
        if os.path.exists(out) and sum(1 for _ in open(out)) == x["n"]: continue
        b = cl.messages.batches.retrieve(x["id"])
        if b.processing_status != "ended": print(KEY, k, "not ended"); continue
        with open(out, "w") as f:
            for r in cl.messages.batches.results(x["id"]):
                o = dict(custom_id=r.custom_id, type=r.result.type)
                if r.result.type == "succeeded":
                    m = r.result.message; o.update(text="".join(bl.text for bl in m.content if bl.type == "text"), stop=m.stop_reason, tin=m.usage.input_tokens, tout=m.usage.output_tokens)
                f.write(json.dumps(o) + "\n")
        print(KEY, k, "fetched", x["n"])
elif cmd == "rescue":
    byid = {r["id"]: r for r in ROWS}
    if "rescue" not in B[KEY]:
        bad = [o["custom_id"] for o in map(json.loads, open(f"{D}/claude3_{KEY}_main.jsonl")) if o["type"] != "succeeded" or letter(o.get("text")) is None]
        if bad:
            b = cl.messages.batches.create(requests=[{"custom_id": c, "params": params(byid[c], 2500)} for c in bad])
            B[KEY]["rescue"] = dict(id=b.id, n=len(bad), created=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())); json.dump(B, open(BF, "w"), indent=1)
        print(KEY, "to rescue", len(bad))
elif cmd == "write":
    L = {}; ti = to = 0
    for k in ("main", "rescue"):
        try:
            for o in map(json.loads, open(f"{D}/claude3_{KEY}_{k}.jsonl")):
                ti += o.get("tin", 0); to += o.get("tout", 0); x = letter(o.get("text"))
                if x: L[o["custom_id"]] = x
        except FileNotFoundError: pass
    os.makedirs(f"{D}/labels2", exist_ok=True); flip = {"A": "B", "B": "A"}
    with open(f"{D}/labels2/{TAG[mk]}{order}_{subset}.jsonl", "w") as f:
        for r in ROWS:
            if r["id"] in L: f.write(json.dumps(dict(id=r["id"], shown=L[r["id"]], label=L[r["id"]] if order == "o" else flip[L[r["id"]]])) + "\n")
    hum = {r["id"]: r["human"] for r in ROWS}; lab = {k: (v if order == "o" else flip[v]) for k, v in L.items()}; pi, po = PRICE[mk]
    print(f"{KEY}: labels {len(L)} of {len(ROWS)}; picks the first shown {sum(v == 'A' for v in L.values()) / len(L):.3f}; agrees with the human vote {sum(v == hum[k] for k, v in lab.items()) / len(L):.3f}; cost ${(ti * pi + to * po) / 1e6:.2f}")
