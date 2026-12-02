"""(2026-11-24) Wave 3: the two Gemini judges (MF gemini-3.5-flash, ML gemini-3.5-flash-lite) on the 12,000 TRAINING pairs
in the swapped order (the pair's b shown as "Response A"), through the Batch API. Same prompt and settings as mark2/mark_api2.py (temperature 0,
the judge's thinking setting, 8 output tokens). As in wave 2, each pair gets two requests: the plain one and one with the answer constrained
to A or B; the constrained answer is used only if the plain answer is not a letter. Results are appended to more/api_raw/<tag>w.jsonl.
usage: python3 -I mark_gem_batch3.py submit <MF|ML> | more <MF|ML> [n] | status | fetch      (key from the environment only)"""
import os as _os
_R = _os.path.dirname(_os.path.abspath(__file__))
while not _os.path.exists(_os.path.join(_R, ".repo_root")) and _os.path.dirname(_R) != _R: _R = _os.path.dirname(_R)
import sys, os, json, time, urllib.request, urllib.error
cmd = sys.argv[1]; TAGARG = sys.argv[2] if len(sys.argv) > 2 else None; NARG = sys.argv[3] if len(sys.argv) > 3 else None; sys.argv = ["x", "none"]
sys.path.insert(0, (_R + "/work/mark2")); import api_llm, importlib.util
spec = importlib.util.spec_from_file_location("ma", (_R + "/work/more/mark_api3.py")); ma = importlib.util.module_from_spec(spec); spec.loader.exec_module(ma)
from mark_common import judge_prompt
D = (_R + "/work/more"); BF = f"{D}/gem3_batches.json"; H = {"x-goog-api-key": os.environ["GEMINI_API_KEY"], "Content-Type": "application/json"}
def http(method, url, body=None):
    req = urllib.request.Request(url, data=json.dumps(body).encode() if body is not None else None, headers=H, method=method)
    try: return 200, json.loads(urllib.request.urlopen(req, timeout=300).read().decode())
    except urllib.error.HTTPError as e:
        try: return e.code, json.loads(e.read().decode())
        except Exception: return e.code, {}
def request(tag, r, forced):
    _, model, think, mtok, _ = ma.J[tag]; s = dict(r, a=r["b"], b=r["a"])          # swapped order
    gc = {"maxOutputTokens": 20 if forced else mtok, "temperature": 0}
    if isinstance(think, int): gc["thinkingConfig"] = {"thinkingBudget": think}
    elif isinstance(think, str): gc["thinkingConfig"] = {"thinkingLevel": think}
    if forced: gc["responseMimeType"] = "text/x.enum"; gc["responseSchema"] = {"type": "STRING", "enum": ["A", "B"]}
    return {"request": {"contents": [{"role": "user", "parts": [{"text": judge_prompt(s)}]}], "generationConfig": gc, "safetySettings": api_llm.SAFETY},
            "metadata": {"key": f"{tag}|w|{r['id']}|{'f' if forced else 'u'}"}}
def find_responses(d):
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
def send(tag, reqs, label):
    model = ma.J[tag][1]; n = 4000; sent = 0
    for k in range(0, len(reqs), n):
        st, d = http("POST", f"https://generativelanguage.googleapis.com/v1beta/models/{model}:batchGenerateContent", {"batch": {"display_name": f"claude-{tag.lower()}-w3-{label}-{k // n}", "input_config": {"requests": {"requests": reqs[k:k + n]}}}})
        print(tag, k // n, st, d.get("name"), str(d.get("error", ""))[:300], flush=True)
        if st == 200: B[d["name"]] = dict(tag=tag, n=len(reqs[k:k + n]), created=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())); json.dump(B, open(BF, "w"), indent=1); sent += len(reqs[k:k + n])
        else: json.dump(reqs[k:], open(f"{D}/gem3_unsent_{tag}.json", "w")); break
    print(tag, "sent", sent, "of", len(reqs))
if cmd == "submit":
    tag = TAGARG; assert tag in ("MF", "ML") and not any(v["tag"] == tag for v in B.values()), "already submitted"
    reqs = []
    for r in ma.ALL:
        if r["split"] == "train": reqs += [request(tag, r, False), request(tag, r, True)]
    print(tag, len(reqs), "requests,", round(len(json.dumps(reqs)) / 1e6, 1), "MB", flush=True); send(tag, reqs, "a")
elif cmd == "more":
    tag = TAGARG; U = json.load(open(f"{D}/gem3_unsent_{tag}.json")); n = int(NARG or len(U)); os.remove(f"{D}/gem3_unsent_{tag}.json"); send(tag, U[:n], f"m{len(B)}")
    if U[n:]: json.dump(U[n:] + (json.load(open(f"{D}/gem3_unsent_{tag}.json")) if os.path.exists(f"{D}/gem3_unsent_{tag}.json") else []), open(f"{D}/gem3_unsent_{tag}.json", "w"))
elif cmd == "status":
    for name, v in B.items():
        st, d = http("GET", f"https://generativelanguage.googleapis.com/v1beta/{name}"); m = d.get("metadata", {})
        print(v["tag"], name[-12:], st, m.get("state"), m.get("batchStats"), "done" if d.get("done") else "", str(d.get("error", ""))[:200])
elif cmd == "fetch":
    got = {}; pending = set()
    for name in B:
        st, d = http("GET", f"https://generativelanguage.googleapis.com/v1beta/{name}"); m = d.get("metadata", {})
        if not d.get("done"): print(name[-12:], "not done:", m.get("state"), m.get("batchStats")); pending.add(B[name]["tag"]); continue
        rs = find_responses(d.get("response", d)) or []; print(B[name]["tag"], name[-12:], m.get("state"), len(rs), "responses")
        for x in rs:
            key = x["metadata"]["key"]; rr = x.get("response") or {}; u = rr.get("usageMetadata", {}); c = (rr.get("candidates") or [{}])[0]
            t = "".join(p.get("text", "") for p in c.get("content", {}).get("parts", []) if not p.get("thought"))
            got[key] = dict(text=t, tin=u.get("promptTokenCount", 0), tout=u.get("candidatesTokenCount", 0), tth=u.get("thoughtsTokenCount", 0), finish=c.get("finishReason"), err=(str(x["error"])[:200] if x.get("error") else None))
    json.dump(got, open(f"{D}/gem3_batch_results.json", "w"))
    n = {}
    for tag in ("MF", "ML"):
        if tag in pending or (tag == "MF" and os.path.exists(f"{D}/gem3_unsent_MF.json")) or (tag == "ML" and os.path.exists(f"{D}/gem3_unsent_ML.json")): print(tag, "not complete: nothing written"); continue
        os.makedirs(f"{D}/api_raw", exist_ok=True); have = ma.load(tag, "w") if os.path.exists(f"{D}/api_raw/{tag}w.jsonl") else {}
        with open(f"{D}/api_raw/{tag}w.jsonl", "a") as out:
            for i in sorted({k.rsplit("|", 1)[0] for k in got if k.startswith(tag + "|")}):
                _, _, pid = i.split("|"); u, f = got.get(i + "|u"), got.get(i + "|f"); pick, forced = (u, False) if (u and ma.letter(u["text"])) else (f, True)
                if pick is None or (have.get(pid) or {}).get("label"): continue
                out.write(json.dumps(dict(id=pid, text=pick["text"], label=ma.letter(pick["text"]), forced=forced, batch=True, tin=pick["tin"], tout=pick["tout"], tth=pick["tth"], finish=pick["finish"], err=pick["err"])) + "\n"); n[tag] = n.get(tag, 0) + 1
    print("written:", n, "| batch tokens in", sum(x["tin"] for x in got.values()), "out", sum(x["tout"] for x in got.values()))
