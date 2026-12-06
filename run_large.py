import json, os, sys
from agents_env import run_one
shard = int(sys.argv[1]); OUT = f"results/runs_large_{shard}.jsonl"
done = set(json.loads(l)["key"] for l in open(OUT)) if os.path.exists(OUT) else set()
jobs = [(ag, s) for s in range(10) for ag in ("QLearning", "HybridRLSym")] + [(ag, s) for ag in ("Playbook", "Random") for s in range(10)]
for ag, s in jobs[shard::2]:
    key = f"E1|{ag}|large-gen|{s}"
    if key in done: continue
    r = run_one(ag, "large-gen", s, n_train=3000, cap=600, final_eval=30, eval_every=50)
    r.pop("vstats", None); r.update(exp="E1", key=key)
    open(OUT, "a").write(json.dumps(r) + "\n"); print(key, round(r["success"], 2), round(r["ret"], 1), round(r["train_cpu_s"]), flush=True)
print("DONE", flush=True)
