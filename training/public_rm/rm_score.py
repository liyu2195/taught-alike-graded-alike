"""(2026-11-22) Score texts with an open reward model (sequence-classification head), for the RM arm of the ICML
labeller study. Each item is an assistant reply to a user prompt: the item's own "prompt" if it has one, else DEFAULT_PROMPT.
Decoder RMs: the model's chat template on [user, assistant]; batches are right-padded and the head is applied to the last real token
(the same computation as the model's own forward on an unpadded sequence; a self-test compares the two on 16 items).
Encoder RMs (DeBERTa and the like): tokenizer(prompt, reply) pair encoding, the model's own forward.
If the installed transformers lacks the model's SequenceClassification class, the backbone is loaded with AutoModel and the
checkpoint's `score.weight` is applied by hand (logged).
Output: one line per item {"id", "r": reward}. Resumable (ids already in the output are skipped).
usage: python rm_score.py MODEL REVISION ITEMS_JSONL[,ITEMS2,...] IDS_FILE_or_- OUT_JSONL[,OUT2,...] [--bs 32] [--maxtok 1024] [--cpu]
Several item files are scored in one process (the model is loaded once); OUT lists one output per item file."""
import json, os, sys, time, hashlib, glob
import torch
from transformers import AutoTokenizer, AutoConfig

DEFAULT_PROMPT = "Write a reply to another commenter in an online discussion."
args = sys.argv[1:]; bs = 32; maxtok = 1024; cpu = False
if "--bs" in args: i = args.index("--bs"); bs = int(args[i + 1]); del args[i:i + 2]
if "--maxtok" in args: i = args.index("--maxtok"); maxtok = int(args[i + 1]); del args[i:i + 2]
if "--cpu" in args: args.remove("--cpu"); cpu = True
MODEL, REV, ITEMS, IDS, OUT = args[:5]
REV = None if REV in ("", "-") else REV
dev = "cpu" if cpu or not torch.cuda.is_available() else "cuda"; dtype = torch.float32 if dev == "cpu" else torch.bfloat16
log = lambda m: print(f"[{time.strftime('%H:%M:%S', time.gmtime())}] {m}", flush=True)
tok = AutoTokenizer.from_pretrained(MODEL, revision=REV)
cfg = AutoConfig.from_pretrained(MODEL, revision=REV)
ENC = cfg.model_type in ("deberta-v2", "deberta", "roberta", "bert", "electra", "xlm-roberta")
manual = None
try:
    from transformers import AutoModelForSequenceClassification
    if os.environ.get("RM_FORCE_MANUAL") and not ENC: raise ValueError("manual head forced (test)")
    try:
        model = AutoModelForSequenceClassification.from_pretrained(MODEL, revision=REV, dtype=dtype, device_map={"": dev})
    except TypeError:
        model = AutoModelForSequenceClassification.from_pretrained(MODEL, revision=REV, torch_dtype=dtype, device_map={"": dev})
except (ValueError, KeyError, ImportError, AttributeError) as e:          # no SequenceClassification class for this architecture here
    if ENC: raise
    log(f"no sequence-classification class ({type(e).__name__}: {str(e)[:160]}); loading the backbone and the score head by hand")
    from transformers import AutoModel
    from huggingface_hub import snapshot_download
    from safetensors import safe_open
    model = AutoModel.from_pretrained(MODEL, revision=REV, dtype=dtype, device_map={"": dev})
    d = snapshot_download(MODEL, revision=REV, allow_patterns=["*.safetensors", "*.json"]); W = None
    for f in sorted(glob.glob(os.path.join(d, "*.safetensors"))):
        with safe_open(f, "pt") as h:
            for k in h.keys():
                if k.endswith("score.weight"): W = h.get_tensor(k)
    assert W is not None, "no score.weight in the checkpoint"
    manual = torch.nn.Linear(W.shape[1], W.shape[0], bias=False).to(dev, dtype); manual.weight.data.copy_(W.to(dev, dtype))
model.eval()
if tok.pad_token_id is None:
    tok.pad_token = tok.eos_token if tok.eos_token is not None else tok.unk_token
PAD = tok.pad_token_id
if not ENC and manual is None:
    backbone = getattr(model, model.base_model_prefix); head = model.score
else:
    backbone = model if manual is not None else None; head = manual
CPAD = getattr(model.config, "pad_token_id", None) if (manual is None and not ENC) else None   # the model's own forward reads the last token that is not this id
add_bos = (not ENC) and tok.bos_token_id is not None and tok("a", add_special_tokens=True)["input_ids"][:1] == [tok.bos_token_id]
def encode(prompt, text):
    text = text or " "
    for _ in range(12):
        if ENC:
            ids = tok(prompt, text, truncation=True, max_length=min(maxtok, 512))["input_ids"]
        else:
            s = tok.apply_chat_template([{"role": "user", "content": prompt}, {"role": "assistant", "content": text}], tokenize=False)
            ids = tok(s, add_special_tokens=False)["input_ids"]
            if add_bos and ids[:1] != [tok.bos_token_id]: ids = [tok.bos_token_id] + ids
        if len(ids) <= maxtok or ENC: return ids
        text = text[: int(len(text) * 0.75)]
    return ids[-maxtok:]
@torch.no_grad()
def score_ids(batch):
    L = max(len(x) for x in batch); B = len(batch)
    inp = torch.full((B, L), PAD, dtype=torch.long); att = torch.zeros((B, L), dtype=torch.long)
    for i, x in enumerate(batch): inp[i, :len(x)] = torch.tensor(x); att[i, :len(x)] = 1
    inp, att = inp.to(dev), att.to(dev)
    if ENC:
        out = model(input_ids=inp, attention_mask=att).logits[:, 0]
    else:
        h = backbone(input_ids=inp, attention_mask=att).last_hidden_state
        valid = (att == 1) & (inp != CPAD) if CPAD is not None else (att == 1)
        idx = (torch.arange(L, device=dev).expand(B, L) * valid).argmax(-1)       # last valid position, as the model's own forward
        out = head(h[torch.arange(B, device=dev), idx])[:, 0]
    return out.float().cpu().tolist()
@torch.no_grad()
def score_single_reference(x):                       # the model's own forward on one unpadded sequence
    inp = torch.tensor([x], device=dev)
    if manual is None:
        return float(model(input_ids=inp).logits[0, 0].float())
    return float(manual(model(input_ids=inp).last_hidden_state[:, -1])[0, 0].float())
ITEMS_L, OUT_L = ITEMS.split(","), OUT.split(",")
assert len(ITEMS_L) == len(OUT_L), "ITEMS and OUT must list the same number of files"
keep = None
if IDS not in ("", "-"):
    keep = {str(l.strip()) for l in open(IDS) if l.strip()}
ex = encode(DEFAULT_PROMPT, "You are an idiot.")
log(f"model {MODEL} @ {REV} ({cfg.model_type}, {'encoder pair' if ENC else 'chat template'}{', manual head' if manual is not None else ''}) on {dev} as {dtype}; "
    f"pad {PAD}, bos added {add_bos}; example {len(ex)} tokens, sha256 {hashlib.sha256(str(ex).encode()).hexdigest()[:12]}: {tok.decode(ex)[:300]!r}")
probe = {"polite": "Thanks for the link, I had not seen that study. I read it differently, but it is a fair point.",
         "hostile": "You are an idiot and nobody wants to read your garbage."}
log("probe rewards: " + ", ".join(f"{k} {score_ids([encode(DEFAULT_PROMPT, v)])[0]:+.3f}" for k, v in probe.items()))
for run, (ITF, OUTF) in enumerate(zip(ITEMS_L, OUT_L)):
    items = [json.loads(l) for l in open(ITF)]
    if keep is not None: items = [it for it in items if str(it["id"]) in keep]
    done = set()
    if os.path.exists(OUTF):
        for l in open(OUTF):
            try: done.add(str(json.loads(l)["id"]))
            except Exception: pass
    if run == 0:
        st = [encode(it.get("prompt") or DEFAULT_PROMPT, it["text"]) for it in items[:16]]
        if len(st) >= 4:
            b = score_ids(st); s = [score_single_reference(x) for x in st]
            log(f"self-test: padded batch against the model's own forward on single sequences, largest difference {max(abs(u - v) for u, v in zip(b, s)):.3e} "
                f"(reward spread on these {len(st)}: {max(s) - min(s):.3f})")
    todo = [it for it in items if str(it["id"]) not in done]
    enc = [(it["id"], encode(it.get("prompt") or DEFAULT_PROMPT, it["text"])) for it in todo]
    enc.sort(key=lambda t: len(t[1])); t0 = time.time(); n = 0; k = 0; nb = 0
    with open(OUTF, "a") as f:
        while k < len(enc):
            j = k
            while j < len(enc) and j - k < bs and (j - k + 1) * len(enc[j][1]) <= 16384: j += 1
            j = max(j, k + 1); chunk = enc[k:j]; r = score_ids([x for _, x in chunk])
            for (i, _), v in zip(chunk, r): f.write(json.dumps({"id": i, "r": v}) + "\n")
            n += len(chunk); k = j; nb += 1
            if nb % 100 == 0: f.flush(); log(f"  {os.path.basename(OUTF)}: {n} of {len(enc)} ({n / max(time.time() - t0, 1e-9):.1f}/s)")
    log(f"{os.path.basename(OUTF)} done: {n} new, {len(done) + n} in all, {n / max(time.time() - t0, 1e-9):.1f}/s; mean tokens {sum(len(x) for _, x in enc) / max(len(enc), 1):.0f}")
