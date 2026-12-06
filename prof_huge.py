# Cout par pas d'entrainement sur huge-gen : Q-learning vs RL+Symbolic (masque + exploration guidee)
import time, json, numpy as np
from agents_env import Env, AGENTS, run_episode
out = {}
for sc in ("small", "huge-gen"):
    for ag in ("QLearning", "HybridRLSym"):
        np.random.seed(0); env = Env(sc, 0, cap=1000 if sc == "huge-gen" else 300); a = AGENTS[ag](env, np.random.default_rng(0))
        t = time.process_time(); steps = 0
        for _ in range(15): steps += run_episode(env, a, True)["steps"]
        out[f"{sc}|{ag}"] = dict(ms_per_step=1000 * (time.process_time() - t) / steps, steps=steps); print(sc, ag, out[f"{sc}|{ag}"], flush=True)
json.dump(out, open("results/prof_huge.json", "w"), indent=1)
