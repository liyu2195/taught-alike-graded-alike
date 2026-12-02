"""(2026-11-24) X6: the twelve frontier models answer MMLU-Redux questions again WITH reasoning on (same prompt as
story/mmlu_api.py and story/mmlu_frontier.py, one letter). Settings: Claude effort "medium" (max_tokens 6000); OpenAI reasoning_effort
"medium" (max_completion_tokens 6000); Gemini dynamic thinking (thinkingBudget -1, maxOutputTokens 6000). Keys come from the environment only.
Question set (fixed before any answer is seen): every question that at least one model missed against the original key with the lowest reasoning
setting (1,229), plus a random 400 of the other 4,177 (seed 20261124).
usage: python3 -I mmlu_reason.py pilot <name> N | run <name> [workers] | submit_claude <name> | fetch_claude <name> | cost"""
import os as _os
_R = _os.path.dirname(_os.path.abspath(__file__))
while not _os.path.exists(_os.path.join(_R, ".repo_root")) and _os.path.dirname(_R) != _R: _R = _os.path.dirname(_R)
import sys, os, re, json, random, threading, time
sys.path.insert(0, (_R + "/work/mark2")); import api_llm
D = (_R + "/work/more/reason"); S = (_R + "/work/story"); os.makedirs(D, exist_ok=True)
M = {"haiku": ("anthropic", "claude-haiku-5-5", "medium", 6000, (0.05, 0.25)), "sonnet": ("anthropic", "claude-sonnet-5-5", "medium", 6000, (1.0, 5.0)),
     "opus": ("anthropic", "claude-opus-5-5", "medium", 6000, (2.0, 10.0)), "fable": ("anthropic", "claude-fable-5-2", "medium", 6000, (4.0, 20.0)),
     "g_carbon": ("gemini", "gemini-4-carbon", -1, 6000, (2.0, 10.0)), "g_argon": ("gemini", "gemini-4-argon", -1, 6000, (2.0, 10.0)),
     "g_hydrogen": ("gemini", "gemini-4-hydrogen", -1, 6000, (1.5, 7.5)), "g_flash38": ("gemini", "gemini-3.8-flash", -1, 6000, (0.75, 3.75)),
     "o_astra": ("openai", "gpt-6.2-astra", "medium", 6000, (8.0, 40.0)), "o_sol": ("openai", "gpt-6.2-sol", "medium", 6000, (2.0, 10.0)),
     "o_terra": ("openai", "gpt-6.1-terra", "medium", 6000, (1.0, 5.0)), "o_luna": ("openai", "gpt-6-luna", "medium", 6000, (0.1, 0.5))}
# prices: Claude batch prices as used by story/mmlu_frontier.py (direct calls cost twice that); Gemini and OpenAI standard prices as in story/mmlu_api.py
ROWS = [json.loads(l) for l in open(f"{S}/mmlu_items_S.jsonl")]
def user(r):
    opts = "\n".join(f"{'ABCD'[k]}) {c}" for k, c in enumerate(r["choices"]))
    return f"The following is a multiple-choice question about {r['subject'].replace('_', ' ')}.\n\n{r['question']}\n\n{opts}\n\nReply with the letter of the correct answer only."
def letter(t):
    t = (t or "").strip()
    if len(t) == 1 and t in "ABCD": return t
    m = re.findall(r"\b([ABCD])\b", t); return m[-1] if m else None
def qset():
    f = f"{D}/qset.json"
    if os.path.exists(f): return json.load(open(f))
    pos = {f"m{r['n']}": k for k, r in enumerate(ROWS)}; key = [r["key"] for r in ROWS]; miss = set()
    for lab in M:
        ans = {o["custom_id"]: o for o in map(json.loads, open(f"{S}/frontier/{lab}.jsonl"))}
        if os.path.exists(f"{S}/frontier/{lab}_r.jsonl"): ans.update({o["custom_id"]: o for o in map(json.loads, open(f"{S}/frontier/{lab}_r.jsonl")) if letter(o.get("text"))})
        for r in ROWS:
            L = letter((ans.get(f"m{r['n']}") or {}).get("text"))
            if L is None or "ABCD".index(L) != r["key"]: miss.add(r["n"])
    rest = sorted(r["n"] for r in ROWS if r["n"] not in miss); random.Random(20261124).shuffle(rest)
    q = dict(missed=sorted(miss), sample=sorted(rest[:400]), n_rest=len(rest)); json.dump(q, open(f, "w")); return q
def ask(name, r):
    prov, model, think, mt, _ = M[name]; t0 = time.time()
    if prov == "anthropic":
        import anthropic; cl = anthropic.Anthropic(max_retries=4)
        try:
            m = cl.messages.create(model=model, max_tokens=mt, output_config={"effort": think}, messages=[{"role": "user", "content": user(r)}])
            return dict(custom_id=f"m{r['n']}", text="".join(b.text for b in m.content if b.type == "text"), stop=m.stop_reason, tin=m.usage.input_tokens, tout=m.usage.output_tokens, tth=0, err=None, sec=round(time.time() - t0, 1))
        except Exception as e: return dict(custom_id=f"m{r['n']}", text=None, stop=None, tin=0, tout=0, tth=0, err=f"{type(e).__name__}: {str(e)[:200]}")
    x = api_llm.call(prov, model, user(r), mt, think, **({"temperature": 0} if prov == "gemini" else {}))
    return dict(custom_id=f"m{r['n']}", text=x["text"], stop=x["finish"], tin=x["tin"], tout=x["tout"], tth=x["tth"], err=x["err"], sec=round(time.time() - t0, 1))
def cost_of(name, xs):
    prov, _, _, _, (pi, po) = M[name]
    if prov == "anthropic": pi, po = 2 * pi, 2 * po                                   # direct calls: twice the batch price
    return sum(x["tin"] * pi + (x["tout"] + (x["tth"] if prov == "gemini" else 0)) * po for x in xs) / 1e6
cmd = sys.argv[1]
if cmd == "qset": q = qset(); print(len(q["missed"]), "missed by at least one model,", len(q["sample"]), "of the other", q["n_rest"])
elif cmd == "pilot":
    name, n = sys.argv[2], int(sys.argv[3]); q = qset(); rng = random.Random(7); byn = {r["n"]: r for r in ROWS}
    pick = [byn[i] for i in rng.sample(q["missed"], n - n // 4) + rng.sample(q["sample"], n // 4)]
    res = [x for _, x in api_llm.run_many(lambda r: ask(name, r), pick, 6)]
    with open(f"{D}/pilot_{name}.jsonl", "w") as f:
        for x in res: f.write(json.dumps(x) + "\n")
    c = cost_of(name, res); nq = len(q["missed"]) + len(q["sample"]); bad = sum(letter(x["text"]) is None for x in res)
    print(f"{name:10s} {M[name][1]:18s}: mean in {sum(x['tin'] for x in res) / n:.0f}, out {sum(x['tout'] for x in res) / n:.0f}, thinking (Gemini) {sum(x['tth'] for x in res) / n:.0f}; unparsed {bad}/{n}; errors {[x['err'][:60] for x in res if x['err']][:1]}; "
          f"pilot ${c:.2f}; all {nq} questions ~${c / n * nq:.0f} direct" + (f" (~${c / n * nq / 2:.0f} by batch)" if M[name][0] == "anthropic" else ""), flush=True)
def todo_rows():
    q = qset(); want = set(q["missed"]) | set(q["sample"]); return [r for r in ROWS if r["n"] in want]
def load(name):
    o = {}; f = f"{D}/{name}.jsonl"
    if os.path.exists(f):
        for l in open(f):
            x = json.loads(l)
            if letter(x.get("text")) or x["custom_id"] not in o: o[x["custom_id"]] = x
    return o
if cmd == "run":                                                    # direct calls (OpenAI); repeatable, asks only what is missing
    name = sys.argv[2]; W = int(sys.argv[3]) if len(sys.argv) > 3 else 8; have = load(name)
    todo = [r for r in todo_rows() if not letter((have.get(f"m{r['n']}") or {}).get("text"))]
    print(f"{name}: {len(todo)} to ask", flush=True); lock = threading.Lock(); k = 0
    with open(f"{D}/{name}.jsonl", "a") as f:
        for r, x in api_llm.run_many(lambda r: ask(name, r), todo, W):
            with lock:
                f.write(json.dumps(x) + "\n"); f.flush(); k += 1
                if k % 200 == 0: print(f"  {k}/{len(todo)}", flush=True)
    have = load(name); print(f"{name}: answers {sum(1 for x in have.values() if letter(x.get('text')))} of {len(todo_rows())}; cost ${cost_of(name, list(have.values())):.2f}")
elif cmd in ("submit_claude", "fetch_claude"):
    import anthropic; cl = anthropic.Anthropic(max_retries=4); name = sys.argv[2]; BF = f"{D}/claude_batches.json"; B = json.load(open(BF)) if os.path.exists(BF) else {}
    prov, model, think, mt, _ = M[name]
    if cmd == "submit_claude":
        assert name not in B, "already submitted"
        reqs = [{"custom_id": f"m{r['n']}", "params": dict(model=model, max_tokens=mt, output_config={"effort": think}, messages=[{"role": "user", "content": user(r)}])} for r in todo_rows()]
        b = cl.messages.batches.create(requests=reqs); B[name] = dict(id=b.id, n=len(reqs), created=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())); json.dump(B, open(BF, "w"), indent=1); print(name, b.id, len(reqs))
    else:
        b = cl.messages.batches.retrieve(B[name]["id"]); print(name, b.processing_status, b.request_counts)
        if b.processing_status == "ended":
            with open(f"{D}/{name}.jsonl", "w") as f:
                for r in cl.messages.batches.results(B[name]["id"]):
                    o = dict(custom_id=r.custom_id, text=None, stop=None, tin=0, tout=0, tth=0, err=r.result.type if r.result.type != "succeeded" else None, batch=True)
                    if r.result.type == "succeeded":
                        m = r.result.message; o.update(text="".join(bl.text for bl in m.content if bl.type == "text"), stop=m.stop_reason, tin=m.usage.input_tokens, tout=m.usage.output_tokens)
                    f.write(json.dumps(o) + "\n")
            xs = list(load(name).values()); print(name, "written", len(xs), "answers", sum(1 for x in xs if letter(x.get("text"))), f"batch cost ${cost_of(name, xs) / 2:.2f}")
elif cmd in ("submit_gem", "fetch_gem"):
    import urllib.request, urllib.error
    H = {"x-goog-api-key": os.environ["GEMINI_API_KEY"], "Content-Type": "application/json"}; BF = f"{D}/gem_batches.json"; B = json.load(open(BF)) if os.path.exists(BF) else {}; name = sys.argv[2]
    def http(method, url, body=None):
        req = urllib.request.Request(url, data=json.dumps(body).encode() if body is not None else None, headers=H, method=method)
        try: return 200, json.loads(urllib.request.urlopen(req, timeout=300).read().decode())
        except urllib.error.HTTPError as e:
            try: return e.code, json.loads(e.read().decode())
            except Exception: return e.code, {}
    prov, model, think, mt, _ = M[name]
    if cmd == "submit_gem":
        assert name not in B, "already submitted"
        reqs = [{"request": {"contents": [{"role": "user", "parts": [{"text": user(r)}]}], "generationConfig": {"maxOutputTokens": mt, "temperature": 0, "thinkingConfig": {"thinkingBudget": think}}, "safetySettings": api_llm.SAFETY}, "metadata": {"key": f"m{r['n']}"}} for r in todo_rows()]
        st, d = http("POST", f"https://generativelanguage.googleapis.com/v1beta/models/{model}:batchGenerateContent", {"batch": {"display_name": f"claude-x6-{name}", "input_config": {"requests": {"requests": reqs}}}})
        print(name, st, d.get("name"), str(d.get("error", ""))[:300])
        if st == 200: B[name] = dict(id=d["name"], n=len(reqs), created=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())); json.dump(B, open(BF, "w"), indent=1)
    else:
        st, d = http("GET", f"https://generativelanguage.googleapis.com/v1beta/{B[name]['id']}"); m = d.get("metadata", {}); print(name, m.get("state"), m.get("batchStats"))
        if d.get("done"):
            def find(d):
                if isinstance(d, list):
                    if d and isinstance(d[0], dict) and "metadata" in d[0] and ("response" in d[0] or "error" in d[0]): return d
                    for x in d:
                        r = find(x)
                        if r: return r
                elif isinstance(d, dict):
                    for v in d.values():
                        r = find(v)
                        if r: return r
                return None
            rs = find(d.get("response", d)) or []
            with open(f"{D}/{name}.jsonl", "w") as f:
                for x in rs:
                    rr = x.get("response") or {}; u = rr.get("usageMetadata", {}); c = (rr.get("candidates") or [{}])[0]
                    t = "".join(p.get("text", "") for p in c.get("content", {}).get("parts", []) if not p.get("thought"))
                    f.write(json.dumps(dict(custom_id=x["metadata"]["key"], text=t, stop=c.get("finishReason"), tin=u.get("promptTokenCount", 0), tout=u.get("candidatesTokenCount", 0), tth=u.get("thoughtsTokenCount", 0), err=(str(x["error"])[:200] if x.get("error") else None), batch=True)) + "\n")
            xs = list(load(name).values()); print(name, "written", len(xs), "answers", sum(1 for x in xs if letter(x.get("text"))), f"batch cost ${cost_of(name, xs) / 2:.2f}")
elif cmd == "rescue_gem":                                           # Gemini answers that failed in the batch or ran out of room: asked again directly with 12,000 tokens
    name = sys.argv[2]; W = int(sys.argv[3]) if len(sys.argv) > 3 else 6; have = load(name); prov, model, think, mt, _ = M[name]
    todo = [r for r in todo_rows() if not letter((have.get(f"m{r['n']}") or {}).get("text"))]; print(f"{name}: {len(todo)} to ask again", flush=True); lock = threading.Lock()
    def ask2(r):
        t0 = time.time(); x = api_llm.call(prov, model, user(r), 12000, think, temperature=0)
        return dict(custom_id=f"m{r['n']}", text=x["text"], stop=x["finish"], tin=x["tin"], tout=x["tout"], tth=x["tth"], err=x["err"], sec=round(time.time() - t0, 1), rescue=True)
    with open(f"{D}/{name}.jsonl", "a") as f:
        for r, x in api_llm.run_many(ask2, todo, W):
            with lock: f.write(json.dumps(x) + "\n"); f.flush()
    have = load(name); print(f"{name}: answers {sum(1 for x in have.values() if letter(x.get('text')))} of {len(todo_rows())}")
elif cmd in ("submit_gem_rescue", "fetch_gem_rescue"):              # Liang, 2026-11-24: re-ask Gemini 4 Carbon's failed answers by batch if it fits under about $10-15
    import urllib.request, urllib.error
    H = {"x-goog-api-key": os.environ["GEMINI_API_KEY"], "Content-Type": "application/json"}; BF = f"{D}/gem_batches.json"; B = json.load(open(BF)); name = sys.argv[2]; RK = name + "_rescue"
    MT = int(sys.argv[3]) if len(sys.argv) > 3 else 9000
    def http(method, url, body=None):
        req = urllib.request.Request(url, data=json.dumps(body).encode() if body is not None else None, headers=H, method=method)
        try: return 200, json.loads(urllib.request.urlopen(req, timeout=300).read().decode())
        except urllib.error.HTTPError as e:
            try: return e.code, json.loads(e.read().decode())
            except Exception: return e.code, {}
    prov, model, think, mt, _ = M[name]
    if cmd == "submit_gem_rescue":
        assert RK not in B, "already submitted"; have = load(name); todo = [r for r in todo_rows() if not letter((have.get(f"m{r['n']}") or {}).get("text"))]
        reqs = [{"request": {"contents": [{"role": "user", "parts": [{"text": user(r)}]}], "generationConfig": {"maxOutputTokens": MT, "temperature": 0, "thinkingConfig": {"thinkingBudget": think}}, "safetySettings": api_llm.SAFETY}, "metadata": {"key": f"m{r['n']}"}} for r in todo]
        st, d = http("POST", f"https://generativelanguage.googleapis.com/v1beta/models/{model}:batchGenerateContent", {"batch": {"display_name": f"claude-x6-{name}-rescue", "input_config": {"requests": {"requests": reqs}}}})
        print(name, "rescue of", len(reqs), "with", MT, "tokens:", st, d.get("name"), str(d.get("error", ""))[:300])
        if st == 200: B[RK] = dict(id=d["name"], n=len(reqs), max_tokens=MT, created=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())); json.dump(B, open(BF, "w"), indent=1)
    else:
        st, d = http("GET", f"https://generativelanguage.googleapis.com/v1beta/{B[RK]['id']}"); m = d.get("metadata", {}); print(RK, m.get("state"), m.get("batchStats"))
        if d.get("done"):
            def find(d):
                if isinstance(d, list):
                    if d and isinstance(d[0], dict) and "metadata" in d[0] and ("response" in d[0] or "error" in d[0]): return d
                    for x in d:
                        r = find(x)
                        if r: return r
                elif isinstance(d, dict):
                    for v in d.values():
                        r = find(v)
                        if r: return r
                return None
            rs = find(d.get("response", d)) or []; new = []
            with open(f"{D}/{name}.jsonl", "a") as f:
                for x in rs:
                    rr = x.get("response") or {}; u = rr.get("usageMetadata", {}); c = (rr.get("candidates") or [{}])[0]
                    t = "".join(p.get("text", "") for p in c.get("content", {}).get("parts", []) if not p.get("thought"))
                    o = dict(custom_id=x["metadata"]["key"], text=t, stop=c.get("finishReason"), tin=u.get("promptTokenCount", 0), tout=u.get("candidatesTokenCount", 0), tth=u.get("thoughtsTokenCount", 0), err=(str(x["error"])[:200] if x.get("error") else None), batch=True, rescue=True)
                    f.write(json.dumps(o) + "\n"); new.append(o)
            xs = list(load(name).values()); print(name, "answers now", sum(1 for x in xs if letter(x.get("text"))), "of", len(todo_rows()), f"; rescue batch cost ${cost_of(name, new) / 2:.2f}")
