"""(2026-11-23) The root on MMLU-Redux with three labs: four current Gemini models and four current GPT models answer the
same 5,406 questions as the Claude models of mmlu_frontier.py (same prompt, one letter), each with the lowest reasoning setting its API
accepts. Direct calls in threads; a run can be repeated and only asks for what is missing; an answer cut off by reasoning is asked again
with room. Keys come from the environment only. Output: frontier/<name>.jsonl in the format of mmlu_frontier.py.
usage: python3 -I mmlu_api.py pilot [names] | run <name> [workers] | cost"""
import os as _os
_R = _os.path.dirname(_os.path.abspath(__file__))
while not _os.path.exists(_os.path.join(_R, ".repo_root")) and _os.path.dirname(_R) != _R: _R = _os.path.dirname(_R)
import sys, os, re, json, random, threading
sys.path.insert(0, (_R + "/work/mark2")); import api_llm
D = (_R + "/work/story/frontier"); os.makedirs(D, exist_ok=True)
# name: provider, model, reasoning setting, max tokens, $ per million tokens (input, output); prices marked ? are not from an official page
M = {"g_carbon": ("gemini", "gemini-4-carbon", 0, 600, (2.0, 10.0)), "g_argon": ("gemini", "gemini-4-argon", 0, 600, (2.0, 10.0)),
     "g_hydrogen": ("gemini", "gemini-4-hydrogen", 0, 1000, (1.5, 7.5)), "g_flash38": ("gemini", "gemini-3.8-flash", 0, 600, (0.75, 3.75)),
     "o_astra": ("openai", "gpt-6.2-astra", "low", 1200, (8.0, 40.0)), "o_sol": ("openai", "gpt-6.2-sol", "low", 1200, (2.0, 10.0)),
     "o_terra": ("openai", "gpt-6.1-terra", "none", 16, (1.0, 5.0)), "o_luna": ("openai", "gpt-6-luna", "none", 16, (0.1, 0.5))}
ROWS = [json.loads(l) for l in open((_R + "/work/story/mmlu_items_S.jsonl"))]
def user(r):
    opts = "\n".join(f"{'ABCD'[k]}) {c}" for k, c in enumerate(r["choices"]))
    return f"The following is a multiple-choice question about {r['subject'].replace('_', ' ')}.\n\n{r['question']}\n\n{opts}\n\nReply with the letter of the correct answer only."
def letter(t):
    t = (t or "").strip()
    if len(t) == 1 and t in "ABCD": return t
    m = re.findall(r"\b([ABCD])\b", t); return m[-1] if m else None
def ask(name, r, room=None):
    prov, model, think, mt, _ = M[name]
    x = api_llm.call(prov, model, user(r), room or mt, think, **({"temperature": 0} if prov == "gemini" else {}))
    return dict(custom_id=f"m{r['n']}", type="succeeded" if x["err"] is None else "errored", text=x["text"], stop=x["finish"], tin=x["tin"], tout=x["tout"], tth=x["tth"], err=x["err"])
def load(name):
    o = {}; f = f"{D}/{name}_calls.jsonl"
    if os.path.exists(f):
        for l in open(f):
            x = json.loads(l)
            if letter(x.get("text")) or x["custom_id"] not in o: o[x["custom_id"]] = x
    return o
cmd = sys.argv[1]
if cmd == "pilot":
    n = 25; random.seed(7); pick = random.sample([r for r in ROWS if r["error_type"] == "ok"], n - 5) + [r for r in ROWS if r["error_type"] != "ok"][:5]
    for name in sys.argv[2:] or list(M):
        res = [x for _, x in api_llm.run_many(lambda r: (r, ask(name, r)), pick, 5)]; pi, po = M[name][4]
        ti = sum(x["tin"] for _, x in res) / n; to = sum(x["tout"] for _, x in res) / n; th = sum(x["tth"] for _, x in res) / n
        bad = sum(letter(x["text"]) is None for _, x in res); right = sum(letter(x["text"]) is not None and "ABCD".index(letter(x["text"])) == r["corrected"] for r, x in res)
        billed_out = to + (th if M[name][0] == "gemini" else 0)                    # Gemini reports thinking tokens apart from the answer; OpenAI inside the completion count
        print(f"{name:10s} {M[name][1]:18s} reasoning {str(M[name][2]):5s}: mean tokens in {ti:.0f}, out {to:.1f}, reasoning {th:.1f}; unparsed {bad}/{n}; right (corrected key) {right}/{n}; "
              f"all {len(ROWS)} questions ~${(ti * pi + billed_out * po) * len(ROWS) / 1e6:.2f}; errors {[x['err'][:80] for _, x in res if x['err']][:1]}", flush=True)
elif cmd == "run":
    name = sys.argv[2]; W = int(sys.argv[3]) if len(sys.argv) > 3 else 8; have = load(name)
    todo = [r for r in ROWS if not letter((have.get(f"m{r['n']}") or {}).get("text"))]; again = {c for c, x in have.items() if not letter(x.get("text"))}
    print(f"{name}: {len(ROWS)} questions, {len(ROWS) - len(todo)} done, {len(todo)} to ask", flush=True); lock = threading.Lock(); k = bad = 0
    with open(f"{D}/{name}_calls.jsonl", "a") as f:
        for r, x in api_llm.run_many(lambda r: ask(name, r, 3000 if f"m{r['n']}" in again else None), todo, W):
            with lock:
                f.write(json.dumps(x) + "\n"); f.flush(); k += 1; bad += letter(x["text"]) is None
                if k % 500 == 0: print(f"  {k}/{len(todo)}, without a letter {bad}", flush=True)
    have = load(name); done = [have[f"m{r['n']}"] for r in ROWS if f"m{r['n']}" in have]
    with open(f"{D}/{name}.jsonl", "w") as f:
        for x in done: f.write(json.dumps(x) + "\n")
    print(f"{name}: letters {sum(letter(x.get('text')) is not None for x in done)}/{len(ROWS)}; last errors {[x['err'][:100] for x in done if x.get('err')][-2:]}")
elif cmd == "cost":
    tot = {}
    for name in M:
        f = f"{D}/{name}_calls.jsonl"
        if not os.path.exists(f): continue
        X = [json.loads(l) for l in open(f)]; pi, po = M[name][4]; g = M[name][0] == "gemini"
        c = sum(x["tin"] * pi + (x["tout"] + (x["tth"] if g else 0)) * po for x in X) / 1e6; tot[M[name][0]] = tot.get(M[name][0], 0) + c; print(f"{name}: {len(X)} calls, ${c:.2f}")
    print({k: round(v, 2) for k, v in tot.items()})
