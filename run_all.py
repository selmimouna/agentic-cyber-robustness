import json, os, sys, itertools
from agents_env import run_one
OUT = "results/runs.jsonl"
done = set()
if os.path.exists(OUT):
    for l in open(OUT):
        d = json.loads(l); done.add(d["key"])
SEEDS = range(10)
CFG = {"tiny": (300, 200), "small": (600, 300), "medium": (1500, 400)}   # (episodes d'entrainement, cap)
jobs = []
# --- E1 : comparaison principale (conditions nominales)
for sc in ["tiny", "small", "medium"]:
    for ag in ["Random", "Playbook", "QLearning", "HybridRLSym"]:
        for s in SEEDS: jobs.append(("E1", ag, sc, s, {}))
for sc, n in [("tiny", 10), ("small", 3)]:
    for s in SEEDS: jobs.append(("E1", "Planner", sc, s, {"final_eval": n}))
# --- E2 : robustesse sur small
for ag in ["Random", "Playbook", "QLearning", "HybridRLSym"]:
    for s in SEEDS:
        for p in (0.1, 0.3): jobs.append(("E2_noise", ag, "small", s, {"act_noise": p}))
        for p in (0.1, 0.3): jobs.append(("E2_poison", ag, "small", s, {"reward_poison": p}))
        jobs.append(("E2_pobs", ag, "small", s, {"fully_obs": False}))
for s in range(5): jobs.append(("E2_noise", "Planner", "small", s, {"act_noise": 0.2, "final_eval": 2}))
for exp, ag, sc, s, kw in jobs:
    key = f"{exp}|{ag}|{sc}|{s}|{sorted(kw.items())}"
    if key in done: continue
    n_train, cap = CFG[sc]
    kw2 = dict(kw); fe = kw2.pop("final_eval", 30)
    r = run_one(ag, sc, s, n_train=n_train, cap=cap, final_eval=fe, **kw2)
    r.update(exp=exp, key=key)
    with open(OUT, "a") as f: f.write(json.dumps(r) + "\n")
    print(key, round(r["success"], 2), flush=True)
print("DONE", flush=True)
