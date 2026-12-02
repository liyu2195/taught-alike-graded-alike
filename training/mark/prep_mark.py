"""(2026-11-23) Labeller-swap experiment, data. From lmarena-ai/arena-human-preference-55k: single-turn battles with
a human winner (no ties), prompt <= 800 characters, both responses 20-1600 characters. 12,000 training pairs and 3,000 test pairs
(seed 20261123; no prompt text appears in both). Also RewardBench 2 as plain JSON lines (prompt, completions with the correct ones
first). Writes data/pairs.jsonl and data/rb2.jsonl. usage: python3 -I prep_mark.py"""
import os as _os
_R = _os.path.dirname(_os.path.abspath(__file__))
while not _os.path.exists(_os.path.join(_R, ".repo_root")) and _os.path.dirname(_R) != _R: _R = _os.path.dirname(_R)
import json, numpy as np, pandas as pd
D = pd.read_csv((_R + "/work/mark/data/train.csv"))
def one(x):
    try:
        v = json.loads(x); return v[0] if isinstance(v, list) and len(v) == 1 and isinstance(v[0], str) else None
    except Exception: return None
D["p"] = D.prompt.map(one); D["a"] = D.response_a.map(one); D["b"] = D.response_b.map(one)
S = D[D.p.notna() & D.a.notna() & D.b.notna() & (D.winner_tie == 0)].copy()
S = S[(S.p.str.len() <= 800) & S.a.str.len().between(20, 1600) & S.b.str.len().between(20, 1600)]
S = S.drop_duplicates("p").sample(frac=1, random_state=20261123).reset_index(drop=True)          # one battle per prompt text
S["human"] = np.where(S.winner_model_a == 1, "A", "B"); S["split"] = ["train"] * 12000 + ["test"] * 3000 + ["spare"] * (len(S) - 15000)
S = S[S.split != "spare"]
with open((_R + "/work/mark/data/pairs.jsonl"), "w") as f:
    for r in S.itertuples(): f.write(json.dumps(dict(id=f"a{r.id}", split=r.split, prompt=r.p, a=r.a, b=r.b, human=r.human, model_a=r.model_a, model_b=r.model_b)) + "\n")
print("pairs", len(S), S.split.value_counts().to_dict(), "| human picks A:", round(float((S.human == "A").mean()), 3),
      "| mean chars: prompt", int(S.p.str.len().mean()), "a", int(S.a.str.len().mean()), "b", int(S.b.str.len().mean()))
R = pd.read_parquet((_R + "/work/mark/data/rb2_test.parquet")); print("rb2", R.shape, R.columns.tolist())
with open((_R + "/work/mark/data/rb2.jsonl"), "w") as f:
    for r in R.itertuples():
        f.write(json.dumps(dict(id=str(r.id), subset=r.subset, prompt=r.prompt, texts=list(r.chosen) + list(r.rejected), n_correct=len(r.chosen))) + "\n")
print(R.subset.value_counts().to_dict())
