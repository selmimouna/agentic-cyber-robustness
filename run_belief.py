import json, os
from agents_env import run_one
OUT = "results/diag.jsonl"; done = set(json.loads(l)["key"] for l in open(OUT))
for s in range(5, 10):
    kw = dict(fully_obs=False, belief=True); key = f"D3_belief|HybridRLSym|{s}|{sorted(kw.items())}"
    if key in done: continue
    r = run_one("HybridRLSym", "small", s, n_train=600, cap=300, final_eval=30, **kw); r.update(exp="D3_belief", key=key); r.pop("vstats", None)
    open(OUT, "a").write(json.dumps(r) + "\n"); print(key, flush=True)
print("DONE", flush=True)
