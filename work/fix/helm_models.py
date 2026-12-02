"""The 79 HELM models of the MMLU analyses with their lab and series, derived from the model names exactly as mmlu_family.py derives them,
and their accuracy on the 5,406 questions by MMLU's key and by the experts' corrected key.
usage: python3 -I helm_models.py   (reads story/mmlu_errors_S.npz; writes helm_models.csv)"""
import os as _os
_R = _os.path.dirname(_os.path.abspath(__file__))
while not _os.path.exists(_os.path.join(_R, ".repo_root")) and _os.path.dirname(_R) != _R: _R = _os.path.dirname(_R)
import csv, numpy as np
H = np.load(_R + "/work/story/mmlu_errors_S.npz"); models = [str(x) for x in H["models"]]
def series(m):
    o, n = m.split("_", 1)
    for pat in ("llama-2", "llama-3", "qwen1.5", "qwen2", "gemini", "gemma", "claude-3", "claude-2", "claude-instant", "gpt-3.5", "gpt-4", "yi", "olmo", "phi", "mistral", "mixtral", "nova", "jamba", "command", "palmyra", "deepseek", "text-"):
        if n.startswith(pat): return f"{o}/{pat}"
    return f"{o}/{n}"
keys = [k for k in H.files if k.startswith("E")]
with open(_R + "/work/fix/helm_models.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(["model", "lab", "series"] + [{"E_o": "accuracy_mmlu_key", "E_c": "accuracy_corrected_key"}.get(k, k) for k in keys])
    for i, m in enumerate(models): w.writerow([m, m.split("_", 1)[0], series(m)] + [f"{1 - H[k][i].astype(float).mean():.4f}" for k in keys])
print(len(models), "models;", len({m.split('_', 1)[0] for m in models}), "labs; error matrices:", keys)
