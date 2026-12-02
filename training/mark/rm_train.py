"""(2026-11-23) Labeller-swap experiment: train one small reward model on the 12,000 training pairs with the
preferences of ONE labeller, then score the 3,000 test pairs and RewardBench 2. Everything except the labels is identical across
labellers: base model, pairs, order (seed), steps. Bradley-Terry loss on the difference of the two responses' scores. A step of 16 pairs is computed in
micro-batches of 4 pairs (memory); texts are cut at 384 tokens.
Writes <out>.json: test scores (a, b) per pair, RewardBench 2 scores per completion, the training log.
usage: python rm_train.py <base hub> <pairs.jsonl> <labels.jsonl | human> <rb2.jsonl> <out.json> --seed 1 [--epochs 2] [--lr 2e-5]
       [--bs 16] [--mb 4] [--max_len 384] [--limit N] [--flip 0.0]"""
import os, sys, json, argparse, time, random, numpy as np, torch
from transformers import AutoTokenizer, AutoModel, get_linear_schedule_with_warmup
ap = argparse.ArgumentParser(); [ap.add_argument(x) for x in ("base", "pairs", "labels", "rb2", "out")]
ap.add_argument("--seed", type=int, default=1); ap.add_argument("--epochs", type=float, default=2); ap.add_argument("--lr", type=float, default=2e-5)
ap.add_argument("--bs", type=int, default=16); ap.add_argument("--mb", type=int, default=4); ap.add_argument("--max_len", type=int, default=384); ap.add_argument("--limit", type=int, default=0); ap.add_argument("--flip", type=float, default=0.0)
a = ap.parse_args(); random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
dev = "cuda" if torch.cuda.is_available() else "cpu"
rows = [json.loads(l) for l in open(a.pairs)]
lab = {r["id"]: r["human"] for r in rows} if a.labels == "human" else {(o := json.loads(l))["id"]: o["label"] for l in open(a.labels)}
train = [r for r in rows if r["split"] == "train" and r["id"] in lab]; test = [r for r in rows if r["split"] == "test"]
rb = [json.loads(l) for l in open(a.rb2)]
if a.limit: train, test, rb = train[: a.limit], test[: a.limit // 4], rb[: a.limit // 8]
y = np.array([1.0 if lab[r["id"]] == "A" else 0.0 for r in train])
if a.flip > 0: fl = np.random.default_rng(1000 + a.seed).random(len(y)) < a.flip; y = np.where(fl, 1 - y, y)
tok = AutoTokenizer.from_pretrained(a.base); tok.padding_side = "right"; tok.truncation_side = "right"
if tok.pad_token is None: tok.pad_token = tok.eos_token
class RM(torch.nn.Module):                      # the base model with a linear score head on the last real token (right padding)
    def __init__(self, hub):
        super().__init__(); self.body = AutoModel.from_pretrained(hub, torch_dtype=torch.float32); self.head = torch.nn.Linear(self.body.config.hidden_size, 1)
        torch.nn.init.normal_(self.head.weight, std=0.02); torch.nn.init.zeros_(self.head.bias)
    def forward(self, input_ids, attention_mask):
        h = self.body(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        last = attention_mask.sum(1) - 1; return self.head(h[torch.arange(h.shape[0], device=h.device), last].float())[:, 0]
model = RM(a.base).to(dev)
def text(p, r): return tok.apply_chat_template([{"role": "user", "content": p}, {"role": "assistant", "content": r}], tokenize=False)
def enc(ts): return tok(ts, return_tensors="pt", padding=True, truncation=True, max_length=a.max_len, add_special_tokens=False).to(dev)
def fwd(ts):
    e = enc(ts)
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev == "cuda"): return model(e["input_ids"], e["attention_mask"]).float()
opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01); steps = int(len(train) / a.bs * a.epochs)
sch = get_linear_schedule_with_warmup(opt, int(0.06 * steps), steps); lossf = torch.nn.BCEWithLogitsLoss()
order = np.concatenate([np.random.default_rng(a.seed + e).permutation(len(train)) for e in range(int(np.ceil(a.epochs)))]); log = []; t0 = time.time(); model.train()
for s in range(steps):
    idx = order[s * a.bs: (s + 1) * a.bs]
    if len(idx) == 0: break
    idx = sorted(idx, key=lambda k: -(len(train[k]["prompt"]) + max(len(train[k]["a"]), len(train[k]["b"])))); lv = 0.0
    for q in range(0, len(idx), a.mb):                      # micro-batches of a.mb pairs; gradients add up to the mean over the step's pairs
        sub = idx[q: q + a.mb]; sa = fwd([text(train[k]["prompt"], train[k]["a"]) for k in sub]); sb = fwd([text(train[k]["prompt"], train[k]["b"]) for k in sub])
        loss = lossf(sa - sb, torch.tensor(y[sub], dtype=torch.float32, device=dev)) * (len(sub) / len(idx)); loss.backward(); lv += loss.item()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); sch.step(); opt.zero_grad(set_to_none=True)
    if s % 100 == 0 or s == steps - 1: log.append((s, round(lv, 4), round(time.time() - t0))); print(f"  step {s}/{steps} loss {lv:.4f} {time.time() - t0:.0f}s", flush=True)
model.eval()
def score(ts, bs=48):
    o = np.zeros(len(ts)); order_ = sorted(range(len(ts)), key=lambda k: -len(ts[k]))
    with torch.no_grad():
        for s in range(0, len(ts), bs):
            idx = order_[s: s + bs]; o[idx] = fwd([ts[k] for k in idx]).cpu().numpy()
    return o
ta = score([text(r["prompt"], r["a"]) for r in test]); tb = score([text(r["prompt"], r["b"]) for r in test])
flat = [(k, j) for k, r in enumerate(rb) for j in range(len(r["texts"]))]; rs = score([text(rb[k]["prompt"], rb[k]["texts"][j]) for k, j in flat])
rbs = [[] for _ in rb]
for (k, j), v in zip(flat, rs): rbs[k].append(round(float(v), 4))
hum = np.array([r["human"] == "A" for r in test]); acc = float(np.mean((ta > tb) == hum))
tl = np.array([lab.get(r["id"]) == "A" for r in test]); agree = float(np.mean((ta > tb) == tl)) if a.labels != "human" else acc
rbacc = float(np.mean([s[0] > max(s[1:]) for r, s in zip(rb, rbs) if r["subset"] != "Ties" and len(s) > 1]))
json.dump(dict(base=a.base, labels=a.labels, seed=a.seed, flip=a.flip, n_train=len(train), steps=steps, minutes=round((time.time() - t0) / 60, 1), acc_human=acc, agree_labeller=agree, rb2_acc=rbacc,
               test={r["id"]: [round(float(x), 4), round(float(z), 4)] for r, x, z in zip(test, ta, tb)}, rb2={r["id"]: s for r, s in zip(rb, rbs)}, log=log), open(a.out, "w"))
print(f"done: labels {a.labels} seed {a.seed}: test accuracy vs human {acc:.3f}, agreement with its labeller {agree:.3f}, RewardBench 2 accuracy {rbacc:.3f}, {(time.time() - t0) / 60:.1f} min")
