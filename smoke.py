import time, sys
from agents_env import run_one
sc, ntr, cap = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
for ag in ["Random","Playbook","QLearning","HybridRLSym","Planner"]:
    t=time.time()
    fe = 3 if ag=="Planner" else 20
    r = run_one(ag, sc, 0, n_train=ntr, final_eval=fe, cap=cap)
    print(f"{sc:7s} {ag:12s} succ={r['success']:.2f} ret={r['ret']:.1f} steps={r['steps_succ']:.1f} inv={r['invalid']:.2f} t={time.time()-t:.1f}s", flush=True)
