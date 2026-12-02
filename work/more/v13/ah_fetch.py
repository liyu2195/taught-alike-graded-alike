"""(2026-11-25) Fetch Arena-Hard-Auto v0.1 judgments (public, lmarena-ai/arena-hard-auto on Hugging Face) for the models judged by at least
three of its five judges, keep only the verdicts, and delete each raw file after parsing. Output: pub/ah_compact/<judge>__<model>.json with
[question_id, score of game 1, score of game 2] per question (game 1: baseline as A, model as B; game 2 swapped).
usage: python3 -I ah_fetch.py"""
import os as _os
_R = _os.path.dirname(_os.path.abspath(__file__))
while not _os.path.exists(_os.path.join(_R, ".repo_root")) and _os.path.dirname(_R) != _R: _R = _os.path.dirname(_R)
import json, os, urllib.request, collections
BASE = "https://huggingface.co/datasets/lmarena-ai/arena-hard-auto/resolve/main/data/arena-hard-v0.1/model_judgment"
API = "https://huggingface.co/api/datasets/lmarena-ai/arena-hard-auto/tree/main/data/arena-hard-v0.1/model_judgment"
RAW, OUT = (_R + "/work/more/v13/pub/ah_raw"), (_R + "/work/more/v13/pub/ah_compact")
JUDGES = ["gpt-4-1106-preview", "claude-3-opus-20240229", "gemini-1.5-pro-api-0514", "llama-3-70b-instruct", "claude-3-5-sonnet-20240620"]
ALIAS = {"llama-2-70b-chat-hf": "llama-2-70b-chat", "qwen1.5-72b-chat": "qwen1.5-72b-chat", "dbrx-instruct": "dbrx-instruct-preview",
         "gemini-1.0-pro": "gemini-pro", "gpt-3.5-turbo-0301": "gpt-3.5-turbo-0314", "vicuna-33b-v1.3": "vicuna-33b"}
def norm(f): m = f[:-len(".jsonl")].lower(); return ALIAS.get(m, m)
files = {}
for j in JUDGES:
    d = json.loads(urllib.request.urlopen(f"{API}/{j}", timeout=60).read())
    files[j] = {norm(os.path.basename(x["path"])): os.path.basename(x["path"]) for x in d}
cnt = collections.Counter(m for j in JUDGES for m in files[j])
keep = sorted(m for m, c in cnt.items() if c >= 3)
print("models judged by >= 3 judges:", len(keep), keep, flush=True)
for j in JUDGES:
    for m in keep:
        if m not in files[j]: continue
        out = f"{OUT}/{j}__{m}.json"
        if os.path.exists(out): continue
        raw = f"{RAW}/{j}__{files[j][m]}"
        urllib.request.urlretrieve(f"{BASE}/{j}/{files[j][m]}", raw)
        rec = []; base = set()
        with open(raw) as fh:
            for line in fh:
                x = json.loads(line); g = x.get("games", [])
                rec.append([x.get("uid") or x.get("question_id"), g[0].get("score") if len(g) > 0 else None, g[1].get("score") if len(g) > 1 else None])
        json.dump(rec, open(out, "w")); os.remove(raw)
        print(j, m, len(rec), flush=True)
print("done", flush=True)
