import json, os
from agents_env import run_one
OUT = "results/diag.jsonl"; done = set()
if os.path.exists(OUT):
    for l in open(OUT): done.add(json.loads(l)["key"])
S = range(10); jobs = []
# D1 : decomposition du poisoning (couts negatifs / recompenses positives / les deux)
for ag in ["QLearning", "HybridRLSym"]:
    for mode in ["neg", "pos", "both"]:
        for p in (0.1, 0.3):
            for s in S: jobs.append(("D1_poison", ag, s, dict(reward_poison=p, poison_mode=mode)))
# D2 : ablations de l'hybride
for ag in ["Hyb-noBias", "Hyb-noGuide", "Hyb-noMask", "Q+Mask"]:
    for p in (0.1, 0.3):
        for s in S: jobs.append(("D2_ablation", ag, s, dict(reward_poison=p, poison_mode="both")))
for ag in ["Hyb-noBias", "Hyb-noGuide", "Hyb-noMask", "Q+Mask"]:
    for s in S: jobs.append(("D2_nominal", ag, s, dict()))
# D3 (en dernier) : observabilite partielle sans historique (pour le taux de boucles)
for ag in ["QLearning", "HybridRLSym"]:
    for s in S: jobs.append(("D3_memoryless", ag, s, dict(fully_obs=False)))
for exp, ag, s, kw in jobs:
    key = f"{exp}|{ag}|{s}|{sorted(kw.items())}"
    if key in done: continue
    r = run_one(ag, "small", s, n_train=600, cap=300, final_eval=30, **kw)
    r.update(exp=exp, key=key)
    open(OUT, "a").write(json.dumps(r) + "\n"); print(key, round(r["success"], 2), flush=True)
print("DONE", flush=True)
