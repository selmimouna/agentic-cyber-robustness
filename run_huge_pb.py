import json, os
from agents_env import run_one
OUT = "results/v4_pb.jsonl"; done = set(json.loads(l)["key"] for l in open(OUT)) if os.path.exists(OUT) else set()
for s in range(1, 10):
    kw = dict(cap=1000, eval_every=10, n_train=3000); key = f"S_huge|Playbook|huge-gen|{s}|{sorted(kw.items())}"
    if key in done: continue
    r = run_one("Playbook", "huge-gen", s, n_train=3000, cap=1000, final_eval=30, eval_every=10); r.update(exp="S_huge", key=key)
    r["vstats"] = {k: int(v) for k, v in r["vstats"].items()}; open(OUT, "a").write(json.dumps(r) + "\n"); print(key[:40], r["success"], flush=True)
print("DONE", flush=True)
