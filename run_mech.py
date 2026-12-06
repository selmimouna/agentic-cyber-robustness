import json, os, sys
from agents_env import run_one
shard, nsh = int(sys.argv[1]), int(sys.argv[2]); OUT = f"results/mech_{shard}.jsonl"
done = set(json.loads(l)["key"] for l in open(OUT)) if os.path.exists(OUT) else set()
jobs = []
AG = ["Hyb-noGuide", "Hyb-g0.25", "Hyb-g0.5", "Hyb-g0.75", "HybridRLSym", "QLearning"]
for s in range(20):                                              # M : dose-reponse, empoisonnement naif p=0.1
    for ag in AG: jobs.append(("M_poison", ag, s, dict(reward_poison=0.1, poison_mode="both")))
for s in range(10):                                              # M : nominal (efficacite d'echantillonnage, diversite)
    for ag in AG: jobs.append(("M_nominal", ag, s, {}))
for s in range(10):                                              # B : courbes de budget d'attaque
    for ag in ["QLearning", "HybridRLSym"]:
        for p in (0.02, 0.05, 0.2): jobs.append(("B_budget", ag, s, dict(reward_poison=p, poison_mode="pos")))
        for p in (0.002, 0.005, 0.01, 0.02): jobs.append(("B_budget", ag, s, dict(reward_poison=p, poison_mode="fabricate")))
for exp, ag, s, kw in jobs[shard::nsh]:
    key = f"{exp}|{ag}|{s}|{sorted(kw.items())}"
    if key in done: continue
    r = run_one(ag, "small", s, n_train=600, cap=300, final_eval=30, **kw); r.update(exp=exp, key=key)
    r["vstats"] = {k: int(v) for k, v in r["vstats"].items()}
    open(OUT, "a").write(json.dumps(r) + "\n"); print(key, round(r["success"], 2), flush=True)
print("DONE", flush=True)
