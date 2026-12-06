import json, os
from agents_env import run_one
OUT = "results/v4hp.jsonl"; done = set(json.loads(l)["key"] for l in open(OUT)) if os.path.exists(OUT) else set()
for s in range(10):
    for ag in ("QLearning", "HybridRLSym"):
        key = f"H_honeypot|{ag}|small-honeypot|{s}"
        if key in done: continue
        r = run_one(ag, "small-honeypot", s, n_train=600, cap=300, final_eval=30); r.update(exp="H_honeypot", key=key)
        r["vstats"] = {k: int(v) for k, v in r["vstats"].items()}; open(OUT, "a").write(json.dumps(r) + "\n"); print(key, flush=True)
print("DONE", flush=True)
