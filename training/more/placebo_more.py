"""(2026-11-24) More placebo realisations for the labeller swap (same rule as mark2/merge2.py 'placebo').
For each teacher tag and realisation r >= 2: the human vote, flipped at random at the rates at which the teacher disagrees with the human
vote, separately where the human prefers the longer and the shorter response. Only the random stream differs from realisation 1:
it is seeded by sha256("placebo <tag> realisation <r>"). Writes labels2/z<r><tag>_0of1.jsonl next to the wave-2 label files.
usage: python placebo_more.py <r> <tag> [<tag> ...]"""
import os as _os
_R = _os.path.dirname(_os.path.abspath(__file__))
while not _os.path.exists(_os.path.join(_R, ".repo_root")) and _os.path.dirname(_R) != _R: _R = _os.path.dirname(_R)
import sys, json, hashlib, numpy as np
L2 = (_R + "/work/mark2/labels2")
ROWS = [json.loads(l) for l in open((_R + "/work/mark/data/pairs.jsonl"))]
HUM = {r["id"]: r["human"] for r in ROWS}
LONGER = {r["id"]: ("A" if len(r["a"]) > len(r["b"]) else "B" if len(r["b"]) > len(r["a"]) else None) for r in ROWS}
ids = [r["id"] for r in ROWS]; hl = {i: (LONGER[i] is not None and HUM[i] == LONGER[i]) for i in ids}
r = int(sys.argv[1]); assert r >= 2
for tag in sys.argv[2:]:
    lab = {(o := json.loads(l))["id"]: o["label"] for l in open(f"{L2}/{tag}_0of1.jsonl")}
    rate = {g: 1 - float(np.mean([lab[i] == HUM[i] for i in ids if i in lab and hl[i] == g])) for g in (True, False)}
    rng = np.random.default_rng(int(hashlib.sha256(f"placebo {tag} realisation {r}".encode()).hexdigest()[:8], 16)); u = rng.random(len(ids))
    pl = {i: (HUM[i] if u[k] >= rate[hl[i]] else ("B" if HUM[i] == "A" else "A")) for k, i in enumerate(ids)}
    with open(f"{L2}/z{r}{tag}_0of1.jsonl", "w") as f:
        for i in ids: f.write(json.dumps(dict(id=i, label=pl[i])) + "\n")
    z1 = {(o := json.loads(l))["id"]: o["label"] for l in open(f"{L2}/z{tag}_0of1.jsonl")}
    agt = np.mean([pl[i] == lab[i] for i in ids if i in lab]); agh = np.mean([pl[i] == HUM[i] for i in ids]); ag1 = np.mean([pl[i] == z1[i] for i in ids])
    print(f"z{r}{tag}: flip rates {rate[True]:.4f} / {rate[False]:.4f}; agrees with the teacher {agt:.3f}, with the human vote {agh:.3f}, with realisation 1 {ag1:.3f}")
