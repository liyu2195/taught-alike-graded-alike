"""(2026-11-24) Wave 3, X4: order-averaged labels for the six API judges.
For each pair: the judge's label in the stored order (mark2/labels2/<tag>_0of1.jsonl) and in the swapped order, written for the stored
order (test pairs: mark2/labels2/<tag>w_test.jsonl; training pairs: more/labels2/<tag>w_train.jsonl). If the two agree, that label; if they
disagree (the judge followed the position), a fair coin seeded by sha256("order average <tag> <id>"). A pair with only one order keeps it.
Writes mark2/labels2/<tag>b_0of1.jsonl {id, label, both} and the placebo of the new labelling, z<tag>b, with the same rule as merge2.py.
usage: python3 -I merge_orders.py <tag> [<tag> ...]"""
import os as _os
_R = _os.path.dirname(_os.path.abspath(__file__))
while not _os.path.exists(_os.path.join(_R, ".repo_root")) and _os.path.dirname(_R) != _R: _R = _os.path.dirname(_R)
import sys, json, hashlib, numpy as np
L2 = (_R + "/work/mark2/labels2"); M3 = (_R + "/work/more/labels2")
ROWS = [json.loads(l) for l in open((_R + "/work/mark/data/pairs.jsonl"))]; HUM = {r["id"]: r["human"] for r in ROWS}; ids = [r["id"] for r in ROWS]
LONGER = {r["id"]: ("A" if len(r["a"]) > len(r["b"]) else "B" if len(r["b"]) > len(r["a"]) else None) for r in ROWS}
def rd(f):
    o = {}
    for l in open(f): x = json.loads(l); o[x["id"]] = x["label"]
    return o
for tag in sys.argv[1:]:
    o = rd(f"{L2}/{tag}_0of1.jsonl"); w = rd(f"{L2}/{tag}w_test.jsonl"); w.update(rd(f"{M3}/{tag}w_train.jsonl"))
    lab = {}; nb = nagree = ncoin = 0
    for i in ids:
        a, b = o.get(i), w.get(i)
        if a and b:
            nb += 1
            if a == b: lab[i] = a; nagree += 1
            else: lab[i] = "A" if int(hashlib.sha256(f"order average {tag} {i}".encode()).hexdigest()[:8], 16) % 2 == 0 else "B"; ncoin += 1
        elif a or b: lab[i] = a or b
    with open(f"{L2}/{tag}b_0of1.jsonl", "w") as f:
        for i in ids:
            if i in lab: f.write(json.dumps(dict(id=i, label=lab[i], both=bool(o.get(i) and w.get(i)))) + "\n")
    hl = {i: (LONGER[i] is not None and HUM[i] == LONGER[i]) for i in ids}
    rate = {g: 1 - float(np.mean([lab[i] == HUM[i] for i in ids if i in lab and hl[i] == g])) for g in (True, False)}
    rng = np.random.default_rng(int(hashlib.sha256(("placebo " + tag + "b").encode()).hexdigest()[:8], 16)); u = rng.random(len(ids))
    pl = {i: (HUM[i] if u[k] >= rate[hl[i]] else ("B" if HUM[i] == "A" else "A")) for k, i in enumerate(ids)}
    with open(f"{L2}/z{tag}b_0of1.jsonl", "w") as f:
        for i in ids: f.write(json.dumps(dict(id=i, label=pl[i])) + "\n")
    agh = np.mean([lab[i] == HUM[i] for i in lab]); ago = np.mean([lab[i] == o[i] for i in lab if i in o]); tr = [i for i in lab if i in o and i in w]
    print(f"{tag}b: {len(lab)} labels, both orders {nb}, same in both orders {nagree} ({nagree / max(nb, 1):.3f}), coin {ncoin}; agrees with the human vote {agh:.3f} (stored order alone {np.mean([o[i] == HUM[i] for i in o]):.3f}); with the stored-order label {ago:.3f}; placebo z{tag}b flip rates {rate[True]:.3f} / {rate[False]:.3f}")
