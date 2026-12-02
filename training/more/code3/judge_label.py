"""(2026-11-23) Labeller-swap experiment: an open chat model picks the better of two responses.
Same prompt as the Claude labeller (mark_common.judge_prompt), through the model's chat template; the label is the larger of the
next-token probabilities of "A" and "B". With --swap the two responses are shown in the other order (the pair's b as "Response A"),
so that a judge's position bias can be removed by combining the two orders. Writes JSON lines {id, label, pA, d, swap}: label, pA
and d (log-odds of the letter A over the letter B) always refer to the letters AS SHOWN.
usage: python judge_label.py <hub name> <pairs.jsonl> <out.jsonl> [--shard i/n] [--bs 8] [--limit N] [--max_len 1536] [--swap]"""
import sys, json, argparse, time, torch
from transformers import AutoTokenizer, AutoModelForCausalLM
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__))); from mark_common import judge_prompt
ap = argparse.ArgumentParser(); ap.add_argument("hub"); ap.add_argument("pairs"); ap.add_argument("out")
ap.add_argument("--shard", default="0/1"); ap.add_argument("--bs", type=int, default=8); ap.add_argument("--limit", type=int, default=0); ap.add_argument("--max_len", type=int, default=1536); ap.add_argument("--swap", action="store_true")
a = ap.parse_args(); si, sn = map(int, a.shard.split("/"))
rows = [json.loads(l) for l in open(a.pairs)]; rows = [r for k, r in enumerate(rows) if k % sn == si]
if a.limit: rows = rows[: a.limit]
dev = "cuda" if torch.cuda.is_available() else "cpu"
tok = AutoTokenizer.from_pretrained(a.hub); tok.padding_side = "left"; tok.truncation_side = "left"
if tok.pad_token is None: tok.pad_token = tok.eos_token
model = AutoModelForCausalLM.from_pretrained(a.hub, torch_dtype=torch.bfloat16 if dev == "cuda" else torch.float32).to(dev).eval()
def ids_for(ch):                                 # every single token that reads as the bare letter (with or without a leading space)
    c = set()
    for s in (ch, " " + ch):
        e = tok.encode(s, add_special_tokens=False)
        if len(e) == 1: c.add(e[0])
        elif len(e) == 2 and tok.decode(e[1:]).strip() == ch: c.add(e[1])
    for t in (ch, "\u2581" + ch, "\u0120" + ch):
        i = tok.convert_tokens_to_ids(t)
        if isinstance(i, int) and i >= 0 and i != tok.unk_token_id: c.add(i)
    return sorted(k for k in c if tok.decode([k]).strip() == ch)
ia, ib = ids_for("A"), ids_for("B"); assert ia and ib, (ia, ib); print("letter tokens:", ia, ib, flush=True)
shown = [dict(r, a=r["b"], b=r["a"]) if a.swap else r for r in rows]
texts = [tok.apply_chat_template([{"role": "user", "content": judge_prompt(r)}], tokenize=False, add_generation_prompt=True) for r in shown]
order = sorted(range(len(rows)), key=lambda k: -len(texts[k])); out = {}; t0 = time.time()
with torch.no_grad():
    for s in range(0, len(order), a.bs):
        idx = order[s: s + a.bs]
        enc = tok([texts[k] for k in idx], return_tensors="pt", padding=True, truncation=True, max_length=a.max_len, add_special_tokens=False).to(dev)
        lg = model(**enc).logits[:, -1, :].float()
        dd = (torch.logsumexp(lg[:, ia], -1) - torch.logsumexp(lg[:, ib], -1)).tolist()
        for k, v in zip(idx, dd): out[rows[k]["id"]] = v
        if (s // a.bs) % 50 == 0: print(f"  {s + len(idx)}/{len(rows)} pairs, {time.time() - t0:.0f}s", flush=True)
with open(a.out, "w") as f:
    for r in rows: v = out[r["id"]]; f.write(json.dumps(dict(id=r["id"], label="A" if v > 0 else "B", pA=round(1 / (1 + 2.718281828459045 ** (-max(min(v, 50), -50))), 4), d=round(v, 4), swap=bool(a.swap))) + "\n")
n = len(rows); hum_first = [(r["human"] == "A") != a.swap for r in rows]          # does the human prefer the response shown as A?
print(f"{a.hub} shard {a.shard}{' (swapped order)' if a.swap else ''}: {n} pairs in {time.time() - t0:.0f}s; picks the first shown {sum(out[r['id']] > 0 for r in rows) / n:.3f}; agrees with the human vote {sum((out[r['id']] > 0) == h for r, h in zip(rows, hum_first)) / n:.3f}")
