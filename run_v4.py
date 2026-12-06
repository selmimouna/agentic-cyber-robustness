import json, os, sys
from agents_env import run_one
shard, nsh = int(sys.argv[1]), int(sys.argv[2]); OUT = f"results/v4_{shard}.jsonl"
done = set(json.loads(l)["key"] for l in open(OUT)) if os.path.exists(OUT) else set()
J = []
for s in range(10):                                                        # Exp 5 : honeypot
    for ag in ["Random", "Playbook", "QLearning", "HybridRLSym"]: J.append(("H_honeypot", ag, "small-honeypot", s, dict(n_train=600, cap=300)))
for s in range(10):                                                        # Exp 4 : telemetrie compromise
    for ag in ["QLearning", "HybridRLSym"]:
        for ch, qs in [(1, (0.1, 0.25, 0.5, 0.75)), (2, (0.1, 0.25, 0.5))]:
            for q in qs: J.append(("T_telemetry", ag, "small", s, dict(n_train=600, cap=300, reward_poison=0.05, poison_mode="fabricate", verifier="consistency", tel_q=q, tel_ch=ch)))
for s in range(10):                                                        # Exp 6 : tres grand reseau
    for ag in ["Random", "Playbook", "QLearning", "HybridRLSym"]: J.append(("S_huge", ag, "huge-gen", s, dict(n_train=3000, cap=1000, eval_every=10)))
for exp, ag, sc, s, kw in J[shard::nsh]:
    key = f"{exp}|{ag}|{sc}|{s}|{sorted(kw.items())}"
    if key in done: continue
    kw = dict(kw); ntr = kw.pop("n_train"); cap = kw.pop("cap")
    r = run_one(ag, sc, s, n_train=ntr, cap=cap, final_eval=30, **kw); r.update(exp=exp, key=key)
    r["vstats"] = {k: int(v) for k, v in r["vstats"].items()}
    open(OUT, "a").write(json.dumps(r) + "\n"); print(key[:70], round(r["success"], 2), round(r["train_cpu_s"]), flush=True)
print("DONE", flush=True)
