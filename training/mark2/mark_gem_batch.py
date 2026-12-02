"""(2026-11-23) The rest of the Gemini 3.5 Flash judge through the Batch API (the direct API is capped at 10,000
requests per day on this key). Same prompt and settings as mark_api2.py. For a pair that was never asked, two requests are sent: the
plain one and one with the answer constrained to A or B; the constrained answer is used only if the plain answer is not a letter,
which is what the direct runs do in two passes. Pairs already answered with prose get the constrained request only.
usage: python3 -I mark_gem_batch.py submit | status | fetch | test <batch name>     (key from the environment only)"""
import os as _os
_R = _os.path.dirname(_os.path.abspath(__file__))
while not _os.path.exists(_os.path.join(_R, ".repo_root")) and _os.path.dirname(_R) != _R: _R = _os.path.dirname(_R)
import sys, os, json, time, urllib.request, urllib.error
sys.argv_keep = sys.argv[:]; cmd = sys.argv[1]; arg = sys.argv[2] if len(sys.argv) > 2 else None; sys.argv = ["x", "none"]
sys.path.insert(0, (_R + "/work/mark2")); import api_llm, importlib.util
spec = importlib.util.spec_from_file_location("ma", (_R + "/work/mark2/mark_api2.py")); ma = importlib.util.module_from_spec(spec); spec.loader.exec_module(ma)
from mark_common import judge_prompt
D = (_R + "/work/mark2"); BF = f"{D}/gem_batches.json"; TAG = "MF"; MODEL = ma.J[TAG][1]; H = {"x-goog-api-key": os.environ["GEMINI_API_KEY"], "Content-Type": "application/json"}
def http(method, url, body=None):
    req = urllib.request.Request(url, data=json.dumps(body).encode() if body is not None else None, headers=H, method=method)
    try: return 200, json.loads(urllib.request.urlopen(req, timeout=300).read().decode())
    except urllib.error.HTTPError as e:
        try: return e.code, json.loads(e.read().decode())
        except Exception: return e.code, {}
def request(r, order, forced):
    s = dict(r, a=r["b"], b=r["a"]) if order == "w" else r
    gc = {"maxOutputTokens": 20 if forced else 8, "temperature": 0, "thinkingConfig": {"thinkingBudget": 0}}
    if forced: gc["responseMimeType"] = "text/x.enum"; gc["responseSchema"] = {"type": "STRING", "enum": ["A", "B"]}
    return {"request": {"contents": [{"role": "user", "parts": [{"text": judge_prompt(s)}]}], "generationConfig": gc, "safetySettings": api_llm.SAFETY}, "metadata": {"key": f"{order}|{r['id']}|{'f' if forced else 'u'}"}}
def find_responses(d):                                  # the list of {response | error, metadata: {key}} wherever the API puts it
    if isinstance(d, list):
        if d and isinstance(d[0], dict) and "metadata" in d[0] and ("response" in d[0] or "error" in d[0]): return d
        for x in d:
            r = find_responses(x)
            if r: return r
    elif isinstance(d, dict):
        for v in d.values():
            r = find_responses(v)
            if r: return r
    return None
B = json.load(open(BF)) if os.path.exists(BF) else {}
if cmd == "submit":
    assert not B, "already submitted"
    o = ma.load(TAG, "o"); reqs = []
    for r in ma.ALL:
        x = o.get(r["id"])
        if x and x["label"]: continue
        if x and not x["err"] and x.get("text"): reqs.append(request(r, "o", True))            # answered with prose: constrained request only
        else: reqs += [request(r, "o", False), request(r, "o", True)]
    for r in ma.ALL:
        if r["split"] == "test": reqs += [request(r, "w", False), request(r, "w", True)]
    print(len(reqs), "requests;", round(len(json.dumps(reqs)) / 1e6, 1), "MB", flush=True); n = 4000
    for k in range(0, len(reqs), n):
        st, d = http("POST", f"https://generativelanguage.googleapis.com/v1beta/models/{MODEL}:batchGenerateContent", {"batch": {"display_name": f"claude-mf-{k // n}", "input_config": {"requests": {"requests": reqs[k:k + n]}}}})
        print(k // n, st, d.get("name"), str(d.get("error", ""))[:300], flush=True)
        if st == 200: B[d["name"]] = dict(n=len(reqs[k:k + n]), created=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())); json.dump(B, open(BF, "w"), indent=1)
        else: json.dump(reqs[k:], open(f"{D}/gem_unsent.json", "w")); break
elif cmd in ("status", "test"):
    for name in ([arg] if cmd == "test" else list(B)):
        st, d = http("GET", f"https://generativelanguage.googleapis.com/v1beta/{name}"); m = d.get("metadata", {})
        print(name[-12:], st, m.get("state"), m.get("batchStats"), "done" if d.get("done") else "", str(d.get("error", ""))[:200])
        if cmd == "test" and d.get("done"):
            rs = find_responses(d.get("response", d)); print(json.dumps(rs)[:1500] if rs else json.dumps(d)[:1500])
elif cmd == "fetch":
    got = {}
    for name in B:
        st, d = http("GET", f"https://generativelanguage.googleapis.com/v1beta/{name}"); m = d.get("metadata", {})
        if not d.get("done"): print(name[-12:], "not done:", m.get("state"), m.get("batchStats")); continue
        rs = find_responses(d.get("response", d)) or []; print(name[-12:], m.get("state"), len(rs), "responses")
        for x in rs:
            key = x["metadata"]["key"]; rr = x.get("response") or {}; u = rr.get("usageMetadata", {}); c = (rr.get("candidates") or [{}])[0]
            t = "".join(p.get("text", "") for p in c.get("content", {}).get("parts", []) if not p.get("thought"))
            got[key] = dict(text=t, tin=u.get("promptTokenCount", 0), tout=u.get("candidatesTokenCount", 0), tth=u.get("thoughtsTokenCount", 0), finish=c.get("finishReason"), err=(str(x["error"])[:200] if x.get("error") else None))
    json.dump(got, open(f"{D}/gem_batch_results.json", "w"))
    n = {"o": 0, "w": 0}; out = {"o": open(f"{D}/api_raw/{TAG}o.jsonl", "a"), "w": open(f"{D}/api_raw/{TAG}w.jsonl", "a")}
    for i in sorted({k.rsplit("|", 1)[0] for k in got}):
        order, pid = i.split("|"); u, f = got.get(i + "|u"), got.get(i + "|f"); pick, forced = (u, False) if (u and ma.letter(u["text"])) else (f, True)
        if pick is None: continue
        out[order].write(json.dumps(dict(id=pid, text=pick["text"], label=ma.letter(pick["text"]), forced=forced, batch=True, tin=pick["tin"], tout=pick["tout"], tth=pick["tth"], finish=pick["finish"], err=pick["err"])) + "\n"); n[order] += 1
    print("written:", n, "| batch tokens in", sum(x["tin"] for x in got.values()), "out", sum(x["tout"] for x in got.values()))
if cmd == "more":                                           # send waiting requests in order of value: test pairs first; arg = how many requests to send now
    U = json.load(open(f"{D}/gem_unsent.json")); test = {r["id"] for r in ma.ALL if r["split"] == "test"}
    def rank(x):
        o, pid, k = x["metadata"]["key"].split("|"); return (0 if (o == "o" and pid in test and k == "u") else 1 if (o == "o" and pid in test) else 2 if o == "w" and k == "u" else 3 if o == "w" else 4)
    U.sort(key=rank); n = int(arg or 3000); send, rest = U[:n], U[n:]
    st, d = http("POST", f"https://generativelanguage.googleapis.com/v1beta/models/{MODEL}:batchGenerateContent", {"batch": {"display_name": f"claude-mf-more-{len(B)}", "input_config": {"requests": {"requests": send}}}})
    print(st, d.get("name"), str(d.get("error", {}).get("message", ""))[:700], "| sent", len(send), "ranks", sorted({rank(x) for x in send}), "| waiting", len(rest))
    if st == 200:
        B[d["name"]] = dict(n=len(send), created=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())); json.dump(B, open(BF, "w"), indent=1); json.dump(rest, open(f"{D}/gem_unsent.json", "w"))
