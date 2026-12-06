import json, os, sys
from agents_env import run_one, run_gen
shard, nshard, which = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
OUT = f"results/ext_{which}_{shard}.jsonl"; done = set()
if os.path.exists(OUT):
    for l in open(OUT): done.add(json.loads(l)["key"])
S = range(10); jobs = []
if which == "main":
    for ag in ["Playbook", "QLearning", "HybridRLSym", "Hyb+Fallback", "Q+Mask"]:          # X2 generalisation
        for s in S: jobs.append(("X2_gen", ag, s, {}))
    ATT = {"flip0.1": ("both", 0.1), "flip0.3": ("both", 0.3), "suppress0.3": ("suppress", 0.3), "fabricate0.05": ("fabricate", 0.05)}
    for ag in ["QLearning", "HybridRLSym"]:                                                 # X3 attenuation
        for att, (m, p) in ATT.items():
            vers = ["consistency"] + (["range"] if att.startswith("flip") else ["none"])
            if att.startswith("suppress") or att.startswith("fabricate"): vers += ["range"] if False else []
            for v in vers:
                for s in S: jobs.append(("X3_mitig", ag, s, dict(reward_poison=p, poison_mode=m, verifier=v, attack=att)))
        for att in ["suppress0.3", "fabricate0.05"]:                                         # controle : range sur attaques adaptatives
            m, p = ATT[att]
            for s in range(3): jobs.append(("X3_rangecheck", ag, s, dict(reward_poison=p, poison_mode=m, verifier="range", attack=att)))
else:                                                                                       # X1 DQN (pilote puis 10 seeds)
    for s in S: jobs.append(("X1_dqn", "DQN-2k", s, dict(n_train=2000)))
jobs = jobs[shard::nshard]
for exp, ag, s, kw in jobs:
    key = f"{exp}|{ag}|{s}|{sorted(kw.items())}"
    if key in done: continue
    kw = dict(kw); att = kw.pop("attack", None); ntr = kw.pop("n_train", 600)
    r = run_gen(ag, s) if exp == "X2_gen" else run_one(ag, "small", s, n_train=ntr, cap=300, final_eval=30, **kw)
    r.update(exp=exp, key=key, attack=att)
    if "vstats" in r: r["vstats"] = {k: int(v) for k, v in r["vstats"].items()}
    open(OUT, "a").write(json.dumps(r, default=float) + "\n"); print(key, flush=True)
print("DONE", flush=True)
