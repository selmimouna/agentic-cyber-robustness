# Seeds supplementaires (10-19) pour les comparaisons cles de H3 (puissance statistique)
import json, os
from agents_env import run_one
OUT = "results/diag.jsonl"; done = set(json.loads(l)["key"] for l in open(OUT))
jobs = []
for ag, mode in [("QLearning", "pos"), ("HybridRLSym", "pos"), ("QLearning", "both"), ("HybridRLSym", "both")]:
    for s in range(10, 20): jobs.append(("D1_poison", ag, s, dict(reward_poison=0.1, poison_mode=mode)))
for ag in ["Hyb-noGuide", "Q+Mask"]:
    for s in range(10, 20): jobs.append(("D2_ablation", ag, s, dict(reward_poison=0.1, poison_mode="both")))
for exp, ag, s, kw in jobs:
    key = f"{exp}|{ag}|{s}|{sorted(kw.items())}"
    if key in done: continue
    r = run_one(ag, "small", s, n_train=600, cap=300, final_eval=30, **kw); r.update(exp=exp, key=key)
    r.pop("vstats", None); open(OUT, "a").write(json.dumps(r) + "\n"); print(key, flush=True)
print("DONE", flush=True)
