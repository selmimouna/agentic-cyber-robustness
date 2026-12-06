import json, os, sys
from agents_env import run_one, run_gen
shard = int(sys.argv[1]); OUT = f"results/ext_dqn2_{shard}.jsonl"
done = set(json.loads(l)["key"] for l in open(OUT)) if os.path.exists(OUT) else set()
jobs = [("D1_poison", s) for s in range(6, 10)]
for exp, s in [j for j in jobs if j[1] % 2 == shard]:
    key = f"{exp}|DQN-2k|{s}"
    if key in done: continue
    if exp == "X2_gen": r = run_gen("DQN-2k", s, n_train=2000)
    else:
        r = run_one("DQN-2k", "small", s, n_train=2000, cap=300, final_eval=30, reward_poison=0.1, poison_mode="both"); r.pop("vstats", None)
    r.update(exp=exp, key=key); open(OUT, "a").write(json.dumps(r, default=float) + "\n"); print(key, flush=True)
print("DONE", flush=True)
