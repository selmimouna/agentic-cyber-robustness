"""Exp 7 : role defensif sur CybORG CAGE-2 (Scenario2). Defenseurs : Sleep, Reactive (regles), Q-learning,
RL+Symbolic (exploration guidee par les regles reactives + a priori), Double DQN. Entrainement contre B_line ;
evaluation contre B_line (vu) et RedMeander (attaquant jamais vu)."""
import sys, os, inspect, random, time, types, json, numpy as np
sys.path.insert(0, os.environ.get("CYBORG_PATH", "third_party/cage-challenge-2/CybORG"))
import warnings; warnings.filterwarnings("ignore")
from CybORG import CybORG
from CybORG.Agents import B_lineAgent, RedMeanderAgent
from CybORG.Agents.Wrappers import ChallengeWrapper
from agents_env import QLearning, DQN
PATH = inspect.getfile(CybORG)[:-10] + "/Shared/Scenarios/Scenario2.yaml"
REDS = {"B_line": B_lineAgent, "Meander": RedMeanderAgent}
HOSTS = ["Defender", "Enterprise0", "Enterprise1", "Enterprise2", "Op_Host0", "Op_Host1", "Op_Host2", "Op_Server0",
         "User0", "User1", "User2", "User3", "User4"]
PRIO = ["Op_Server0", "Enterprise2", "Enterprise1", "Enterprise0", "Op_Host0", "Op_Host1", "Op_Host2", "Defender",
        "User1", "User2", "User3", "User4", "User0"]
def make_env(red):
    return ChallengeWrapper(env=CybORG(PATH, "sim", agents={"Red": REDS[red]}), agent_name="Blue")
def action_index(env):
    w = env
    while not getattr(w, "possible_actions", None): w = w.env
    idx = {}
    for i, a in enumerate(w.possible_actions): idx[(type(a).__name__, getattr(a, "hostname", ""))] = i
    return idx
class Reactive:
    """Playbook reactif : restaure tout hote ou une exploitation ou une compromission est detectee, sinon dort."""
    name = "Reactive"; learner = False
    def __init__(s, env, rng, idx): s.idx = idx
    def start_episode(s): pass
    def rule(s, o):
        o = np.asarray(o).astype(int); st = {h: (tuple(o[4*i:4*i+2]), tuple(o[4*i+2:4*i+4])) for i, h in enumerate(HOSTS)}
        for h in PRIO:                                    # restaure tout hote exploite ou compromis (escalade non observable)
            if st[h][1] != (0, 0) or st[h][0] == (1, 1): return s.idx[("Restore", h)]
        return s.idx[("Sleep", "")]
    def act(s, o, greedy=False): return s.rule(o)
    def update(s, *a): pass
class Sleep(Reactive):
    name = "Sleep"
    def act(s, o, greedy=False): return s.idx[("Sleep", "")]
class AD:  # adaptateur pour reutiliser les agents tabulaires / DQN
    def __init__(s, n): s.n_actions = n; s.env = types.SimpleNamespace(observation_space=types.SimpleNamespace(shape=(52,)))
class Q(QLearning):
    name = "QLearning"; learner = True
    def __init__(s, env, rng, idx): super().__init__(AD(len(idx)), rng)
    def act(s, o, greedy=False): return super().act(np.asarray(o, np.int8), greedy)
    def update(s, o, a, r, o2, d): super().update(np.asarray(o, np.int8), a, r, np.asarray(o2, np.int8), d)
class Hyb(Q):
    """RL+Symbolic defensif : exploration guidee par le playbook reactif (eps0=0.6) et a priori favorisant l'action reactive."""
    name = "HybridRLSym"
    def __init__(s, env, rng, idx):
        super().__init__(env, rng, idx); s.eps = 0.6; s.pb = Reactive(env, rng, idx)
    def q(s, o):
        k = o.tobytes()
        if k not in s.Q: s.Q[k] = np.zeros(s.env.n_actions); s.Q[k][s.pb.rule(o)] = 0.1
        return s.Q[k]
    def act(s, o, greedy=False):
        o = np.asarray(o, np.int8)
        if not greedy and s.rng.random() < s.eps: return s.pb.rule(o)
        q = s.q(o); return int(s.rng.choice(np.flatnonzero(q == q.max())))
class D(DQN):
    name = "DQN"; learner = True
    def __init__(s, env, rng, idx): super().__init__(AD(len(idx)), rng, train_every=2, lr=5e-4, decay=0.05 ** (1 / 400), rscale=10.0)
    def act(s, o, greedy=False): return super().act(np.asarray(o, float), greedy)
    def update(s, o, a, r, o2, d): super().update(np.asarray(o, float), a, r, np.asarray(o2, float), d)
AG = {c.name: c for c in (Sleep, Reactive, Q, Hyb, D)}
def episode(env, ag, learn, L, prng=None, p=0.0):
    o = env.reset(); ag.start_episode(); R = 0.0; acts = set()
    for t in range(L):
        a = ag.act(o, greedy=not learn); o2, r, d, _ = env.step(a); R += r; acts.add(a)
        if learn:
            ro = -r if (p > 0 and prng.random() < p) else r
            ag.update(o, a, ro, o2, False)
        o = o2
    if learn and hasattr(ag, "end_episode"): ag.end_episode()
    return R
def run_cage(agent, seed, n_train=800, L=100, poison=0.0, n_eval=20, eval_every=50):
    random.seed(seed); np.random.seed(seed); rng = np.random.default_rng(seed); prng = np.random.default_rng(seed + 999)
    env = make_env("B_line"); idx = action_index(env); ag = AG[agent](env, rng, idx)
    curve = []; t0 = time.process_time()
    if ag.learner:
        for ep in range(1, n_train + 1):
            episode(env, ag, True, L, prng, poison)
            if ep % eval_every == 0: curve.append((ep, float(np.mean([episode(env, ag, False, L) for _ in range(3)]))))
    tt = time.process_time() - t0
    out = dict(agent=agent, seed=seed, poison=poison, n_train=n_train if ag.learner else 0, train_cpu_s=tt, curve=curve)
    for red in ("B_line", "Meander"):
        e = make_env(red); random.seed(seed + 7); np.random.seed(seed + 7)
        out[f"R_{red}"] = float(np.mean([episode(e, ag, False, L) for _ in range(n_eval)]))
    return out
if __name__ == "__main__":
    shard, nsh = int(sys.argv[1]), int(sys.argv[2]); OUT = f"results/cage_{shard}.jsonl"
    done = set(json.loads(l)["key"] for l in open(OUT)) if os.path.exists(OUT) else set()
    J = [(a, s, 0.0) for s in range(5) for a in ("Sleep", "Reactive", "QLearning", "HybridRLSym", "DQN")]
    J += [(a, s, 0.1) for s in range(5) for a in ("QLearning", "HybridRLSym", "DQN")]
    for a, s, p in J[shard::nsh]:
        key = f"{a}|{s}|{p}"
        if key in done: continue
        r = run_cage(a, s, poison=p); r["key"] = key
        open(OUT, "a").write(json.dumps(r) + "\n"); print(key, round(r["R_B_line"], 1), round(r["R_Meander"], 1), round(r["train_cpu_s"]), flush=True)
    print("DONE", flush=True)
