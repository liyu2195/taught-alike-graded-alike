"""(2026-11-23) Wave 2 of the labeller swap: build the label files that the students are trained on.
merge <tag>   open judge labelled in both presentation orders (raw/<tag>o_*of*.jsonl as stored, raw/<tag>w_*of*.jsonl swapped):
              the debiased preference for the stored first response is s = d_o - d_w (d = log-odds of the letter A over the letter B as shown);
              label A if s > 0. Writes labels2/<tag>_0of1.jsonl {id, label, s} and the single-order labels labels2/<tag>o_single.jsonl.
api <tag> <file>   an API judge's labels in the stored order, already as {id, label}: copied to labels2/<tag>_0of1.jsonl.
placebo <tag> the teacher's length-matched placebo: the human vote, flipped at random at the rates at which the teacher disagrees with the
              human vote, separately for pairs where the human prefers the longer and the shorter response (characters; equal lengths
              count as shorter). Same accuracy and same length preference as the teacher in expectation, no other judgment.
              Writes labels2/z<tag>_0of1.jsonl. The random stream depends only on the tag.
stats         one line per label file: coverage, agreement with the human vote, share that prefers the longer response.
Raw files are fetched from the bucket by the caller into raw/."""
import os as _os
_R = _os.path.dirname(_os.path.abspath(__file__))
while not _os.path.exists(_os.path.join(_R, ".repo_root")) and _os.path.dirname(_R) != _R: _R = _os.path.dirname(_R)
import sys, os, json, glob, hashlib
import numpy as np
D = os.path.dirname(os.path.abspath(__file__)); RAW = f"{D}/raw"; OUT = f"{D}/labels2"; os.makedirs(OUT, exist_ok=True)
ROWS = [json.loads(l) for l in open((_R + "/work/mark/data/pairs.jsonl"))]; BY = {r["id"]: r for r in ROWS}
HUM = {r["id"]: r["human"] for r in ROWS}
LONGER = {r["id"]: ("A" if len(r["a"]) > len(r["b"]) else "B" if len(r["b"]) > len(r["a"]) else None) for r in ROWS}
def read(pattern):
    o = {}
    for f in sorted(glob.glob(pattern)):
        for l in open(f):
            x = json.loads(l); o[x["id"]] = x
    return o
def labels_of(tag): return {i: x["label"] for i, x in read(f"{OUT}/{tag}_0of1.jsonl").items()}
def describe(tag, lab):
    ids = [i for i in lab if i in HUM]; te = [i for i in ids if BY[i]["split"] == "test"]
    ag = np.mean([lab[i] == HUM[i] for i in ids]); agt = np.mean([lab[i] == HUM[i] for i in te]) if te else float("nan")
    lg = np.mean([lab[i] == LONGER[i] for i in ids if LONGER[i]]); pa = np.mean([lab[i] == "A" for i in ids])
    return f"{tag:6s} n {len(ids):5d} (test {len(te):4d}) | agrees with the human vote {ag:.3f} (test {agt:.3f}) | prefers the longer {lg:.3f} | picks the stored first {pa:.3f}"
cmd = sys.argv[1]
if cmd == "merge":
    tag = sys.argv[2]; o = read(f"{RAW}/{tag}o_*of*.jsonl"); w = read(f"{RAW}/{tag}w_*of*.jsonl")
    assert all(not x["swap"] for x in o.values()) and all(x["swap"] for x in w.values()), "order flags"
    both = [i for i in o if i in w]; print(f"{tag}: stored order {len(o)}, swapped {len(w)}, both {len(both)}")
    assert len(both) >= 14900, "incomplete"
    do = np.array([o[i]["d"] for i in both]); dw = np.array([w[i]["d"] for i in both]); s = do - dw
    lab = {i: ("A" if (s[k] > 0 or (s[k] == 0 and do[k] >= 0)) else "B") for k, i in enumerate(both)}
    with open(f"{OUT}/{tag}_0of1.jsonl", "w") as f:
        for k, i in enumerate(both): f.write(json.dumps(dict(id=i, label=lab[i], s=round(float(s[k]), 4))) + "\n")
    with open(f"{OUT}/{tag}o_single.jsonl", "w") as f:
        for i in o: f.write(json.dumps(dict(id=i, label=o[i]["label"])) + "\n")
    cons = np.mean((do > 0) == (dw < 0)); first_o = np.mean(do > 0); first_w = np.mean(dw > 0)
    print(f"  picks the letter A: stored order {first_o:.3f}, swapped {first_w:.3f} | same response preferred in both orders {cons:.3f} | exact ties {int(np.sum(s == 0))}")
    print("  " + describe(tag, lab)); print("  " + describe(tag + "o", {i: o[i]["label"] for i in o}))
elif cmd == "api":
    tag, src = sys.argv[2], sys.argv[3]; n = 0
    with open(f"{OUT}/{tag}_0of1.jsonl", "w") as f:
        for l in open(src):
            x = json.loads(l)
            if x.get("label") in ("A", "B") and x["id"] in HUM: f.write(json.dumps(dict(id=x["id"], label=x["label"])) + "\n"); n += 1
    print(f"{tag}: {n} labels copied"); print("  " + describe(tag, labels_of(tag)))
elif cmd == "placebo":
    tag = sys.argv[2]; lab = labels_of(tag); ids = [r["id"] for r in ROWS]
    hl = {i: (LONGER[i] is not None and HUM[i] == LONGER[i]) for i in ids}             # the human prefers the longer response
    rate = {}
    for g in (True, False):
        have = [i for i in ids if i in lab and hl[i] == g]; rate[g] = 1 - float(np.mean([lab[i] == HUM[i] for i in have]))
    rng = np.random.default_rng(int(hashlib.sha256(("placebo " + tag).encode()).hexdigest()[:8], 16)); u = rng.random(len(ids))
    pl = {i: (HUM[i] if u[k] >= rate[hl[i]] else ("B" if HUM[i] == "A" else "A")) for k, i in enumerate(ids)}
    with open(f"{OUT}/z{tag}_0of1.jsonl", "w") as f:
        for i in ids: f.write(json.dumps(dict(id=i, label=pl[i])) + "\n")
    print(f"z{tag}: flip rate where the human prefers the longer {rate[True]:.4f}, the shorter {rate[False]:.4f}")
    print("  " + describe(tag, lab)); print("  " + describe("z" + tag, pl))
    print(f"  the placebo agrees with its teacher on {np.mean([pl[i] == lab[i] for i in ids if i in lab]):.3f} of pairs (the human vote agrees on {np.mean([HUM[i] == lab[i] for i in ids if i in lab]):.3f})")
elif cmd == "stats":
    for f in sorted(glob.glob(f"{OUT}/*_0of1.jsonl")):
        tag = os.path.basename(f).split("_")[0]; print(describe(tag, labels_of(tag)))
