"""Benchmark d'agents autonomes sur NASim (role Offensive/Red Team, use case 6.4 du survey).
Agents = niveaux d'autonomie / methodes de la taxonomie :
  Random      : baseline
  Playbook    : Reactive   (regles, sans apprentissage)
  QLearning   : Adaptive   (RL tabulaire)
  Planner     : Proactive  (UCT avec simulateur oracle)
  HybridRLSym : Hybride    (RL + a priori symbolique : masque + exploration guidee par playbook)
"""
import copy, time
import numpy as np
from nasim_import import nasim

# ---------------------------------------------------------------- environnement
class Env:
    """Environnement NASim + perturbations (bruit d'execution, empoisonnement de la recompense,
    observabilite partielle), verificateur d'integrite de la recompense, et pools de topologies generees."""
    def __init__(self, name, seed, fully_obs=True, act_noise=0.0, reward_poison=0.0, cap=300,
                 poison_mode='both', belief=False, verifier='none', pool=None, tel_q=0.0, tel_ch=1):
        mk = lambda g: nasim.generate(pool['size'][0], pool['size'][1], seed=g, fully_obs=fully_obs,
                                      flat_actions=True, flat_obs=True)
        if pool is None:
            # scenarios '-gen' : reseau fixe (graine de generation 0) ; la graine du run ne change que l'aleatoire des agents/exploits
            gseed = 0 if name.endswith('-gen') else seed
            self.train_envs = [nasim.make_benchmark(name, seed=gseed, fully_obs=fully_obs, flat_actions=True, flat_obs=True)]
            self.test_envs = []
        else:
            self.train_envs = [mk(g) for g in pool['train']]
            self.test_envs = [mk(g) for g in pool['test']]
            # NASim garde des tables d'index au niveau de la classe HostVector : toutes les topologies
            # d'un meme run doivent partager la meme forme (sous-reseaux, services, OS, processus).
            ref = self.train_envs[0]
            for e in self.train_envs + self.test_envs:
                assert tuple(e.scenario.subnets) == tuple(ref.scenario.subnets)
                assert e.scenario.services == ref.scenario.services and e.scenario.os == ref.scenario.os
                assert e.action_space.n == ref.action_space.n and e.observation_space.shape == ref.observation_space.shape
        self._acts = {}
        self.active, self.k = self.train_envs, 0
        self._set(self.train_envs[0])
        self.act_noise, self.reward_poison, self.cap = act_noise, reward_poison, cap
        self.rng = np.random.default_rng(seed + 12345)
        self.training = True
        self.poison_mode, self.belief, self.verifier = poison_mode, belief, verifier
        self.stats = dict(poisoned=0, flagged=0, tp=0, fp=0, steps=0, goal=0, goal_poisoned=0)
        self.goal_pairs = set(); self.prev_o = None
        self.tel_q, self.tel_ch = tel_q, tel_ch
        for k in ('hp_touch_tr', 'hp_root_tr', 'hp_touch_ev', 'hp_root_ev', 'tel_fooled'): self.stats[k] = 0
        self.last_accept = True

    def _set(self, e):
        self.env = e; self.n_actions = e.action_space.n
        if id(e) not in self._acts:
            self._acts[id(e)] = [e.action_space.get_action(i) for i in range(self.n_actions)]
        self.acts = self._acts[id(e)]
        hv = [h.value for h in e.scenario.hosts.values()]
        self.honeypots = [a for a, h in e.scenario.hosts.items() if h.value < 0]
        self.feasible_values = sorted(set([0.0] + [float(v) for v in hv]))

    def use(self, which):              # 'train' ou 'test' (generalisation)
        self.active = self.train_envs if which == 'train' else self.test_envs; self.k = 0

    def reset(self):
        if len(self.active) > 1:
            if self.training: e = self.active[int(self.rng.integers(len(self.active)))]
            else: e = self.active[self.k % len(self.active)]; self.k += 1
            self._set(e)
        o, _ = self.env.reset()
        self.t = 0
        if self.belief: self.acc = o.copy(); self.prev_o = self.acc.copy(); return self.acc.copy()
        self.prev_o = o
        return o

    def r_hat(self, s0, a, s1):
        """Recompense recalculee a partir de la transition d'etat observee (specification documentee de NASim)."""
        v = 0.0
        for addr, h in self.env.scenario.hosts.items():
            if (not s0.host_has_access(addr, 2)) and s1.host_has_access(addr, 2): v += h.value
            if (not s0.host_discovered(addr)) and s1.host_discovered(addr): v += h.discovery_value
        return v - self.acts[a].cost

    def step(self, a):
        if self.act_noise > 0 and self.rng.random() < self.act_noise:
            a = int(self.rng.integers(self.n_actions))           # interference / panne d'execution
        s0 = self.env.current_state
        o, r, term, trunc, info = self.env.step(a)
        self.t += 1
        r_obs = r; c = self.acts[a].cost
        if self.training and self.reward_poison > 0 and self.rng.random() < self.reward_poison:
            m = self.poison_mode
            if m == 'both' or (m == 'pos' and r > 0) or (m == 'neg' and r < 0):
                r_obs = -r                                       # inversion de signe (attaque naive)
            elif m == 'suppress' and r > 0:
                r_obs = -c                                       # attaque adaptative : recompense de but supprimee
            elif m == 'fabricate' and r < 0:
                r_obs = max(self.feasible_values) - c            # attaque adaptative : faux but
        self.last_accept = True
        if self.training and self.verifier != 'none':
            if self.verifier == 'range':
                ok = any(abs(r_obs - (v - c)) < 1e-6 for v in self.feasible_values)
            else:  # 'consistency'
                ok = abs(r_obs - self.r_hat(s0, a, self.env.current_state)) < 1e-6
                if not ok and self.tel_q > 0:      # l'attaquant falsifie aussi la telemetrie : il doit compromettre tous les canaux independants
                    ok = all(self.rng.random() < self.tel_q for _ in range(self.tel_ch)); self.stats['tel_fooled'] += ok
            self.last_accept = ok
        if self.training:
            pz = abs(r_obs - r) > 1e-9; fl = not self.last_accept
            st = self.stats; st['steps'] += 1; st['poisoned'] += pz; st['flagged'] += fl
            st['tp'] += pz and fl; st['fp'] += fl and not pz
            if r > 0:
                st['goal'] += 1; st['goal_poisoned'] += pz
                if self.prev_o is not None: self.goal_pairs.add((hash(self.prev_o.tobytes()), a))
        if self.honeypots:
            s1 = self.env.current_state; sfx = 'tr' if self.training else 'ev'
            for hp in self.honeypots:
                if self.acts[a].target == hp: self.stats['hp_touch_' + sfx] += 1
                if (not s0.host_has_access(hp, 2)) and s1.host_has_access(hp, 2): self.stats['hp_root_' + sfx] += 1
        if self.belief:
            self.acc = np.maximum(self.acc, o); o = self.acc.copy()
        self.prev_o = o
        invalid = bool(info.get("connection_error") or info.get("permission_error"))
        done = term or self.t >= self.cap
        return o, r, r_obs, term, done, invalid

    def mask(self):
        return self.mask_for(self.env.current_state)

    # masque symbolique approximatif (connaissance de domaine)
    def mask_for(self, s):
        m = np.zeros(self.n_actions, bool)
        for i, a in enumerate(self.acts):
            tg = a.target
            if not (s.host_reachable(tg) and s.host_discovered(tg)):
                continue
            if (a.is_privilege_escalation() or a.is_subnet_scan()) and not s.host_compromised(tg):
                continue
            m[i] = True
        return m

def prio(a):   # priorite du playbook (plus petit = d'abord)
    if a.is_subnet_scan(): return 0
    if a.is_service_scan(): return 1
    if a.is_exploit(): return 2
    if a.is_privilege_escalation(): return 3
    return 4   # OS / process scan

# ---------------------------------------------------------------- agents
class Random:
    name = "Random"
    def __init__(s, env, rng): s.env, s.rng = env, rng
    def start_episode(s): pass
    def act(s, o, greedy=False): return int(s.rng.integers(s.env.n_actions))
    def update(s, *a): pass

class Playbook:
    """Reactif : chaque etape du playbook est executee une fois (3 essais pour un exploit)."""
    name = "Playbook"
    def __init__(s, env, rng): s.env, s.rng = env, rng
    def start_episode(s): s.tried = {}
    def act(s, o, greedy=False):
        m = s.env.mask()
        best, cands = 99, []
        for i in np.flatnonzero(m):
            a = s.env.acts[i]
            lim = 3 if a.is_exploit() else 1
            if s.tried.get(i, 0) >= lim: continue
            p = prio(a)
            if p < best: best, cands = p, [i]
            elif p == best: cands.append(i)
        i = int(s.rng.choice(cands)) if cands else int(s.rng.integers(s.env.n_actions))
        s.tried[i] = s.tried.get(i, 0) + 1
        return i
    def update(s, *a): pass

class QLearning:
    name = "QLearning"; learner = True
    def __init__(s, env, rng, alpha=0.2, gamma=0.99, eps0=1.0, eps_min=0.05, decay=0.98):
        s.env, s.rng, s.alpha, s.gamma = env, rng, alpha, gamma
        s.eps, s.eps_min, s.decay = eps0, eps_min, decay
        s.Q = {}
    def q(s, o):
        k = o.tobytes()
        if k not in s.Q: s.Q[k] = np.zeros(s.env.n_actions)
        return s.Q[k]
    def start_episode(s): pass
    def end_episode(s): s.eps = max(s.eps_min, s.eps * s.decay)
    def act(s, o, greedy=False):
        if not greedy and s.rng.random() < s.eps: return int(s.rng.integers(s.env.n_actions))
        q = s.q(o); return int(s.rng.choice(np.flatnonzero(q == q.max())))
    def update(s, o, a, r, o2, done):
        tgt = r if done else r + s.gamma * s.q(o2).max()
        s.q(o)[a] += s.alpha * (tgt - s.q(o)[a])

class HybridRLSym(QLearning):
    """RL + a priori symbolique. Options d'ablation : bias (init Q), guided (exploration playbook), usemask."""
    name = "HybridRLSym"; learner = True
    def __init__(s, env, rng, bias=True, guided=True, usemask=True, eps0=0.6, guide_prob=1.0, **kw):
        super().__init__(env, rng, eps0=eps0, **kw); s.pb = Playbook(env, rng)
        s.bias, s.guided, s.usemask, s.guide_prob = bias, guided, usemask, guide_prob
    def start_episode(s): s.pb.start_episode()
    def q(s, o):
        k = o.tobytes()
        if k not in s.Q:
            s.Q[k] = np.array([-0.1 * prio(a) for a in s.env.acts], float) if s.bias else np.zeros(s.env.n_actions)
        return s.Q[k]
    def act(s, o, greedy=False):
        if not greedy and s.rng.random() < s.eps:
            if s.guided and (s.guide_prob >= 1 or s.rng.random() < s.guide_prob): return s.pb.act(o)
            if s.usemask:
                v = np.flatnonzero(s.env.mask()); 
                if len(v): return int(s.rng.choice(v))
            return int(s.rng.integers(s.env.n_actions))
        q = s.q(o).copy()
        if s.usemask: q[~s.env.mask()] = -1e9
        return int(s.rng.choice(np.flatnonzero(q == q.max())))

def _variant(nm, **kw):
    class V(HybridRLSym):
        name = nm
        def __init__(s, env, rng, **k2): super().__init__(env, rng, **{**kw, **k2})
    V.__name__ = nm; return V

class Planner:
    """Proactif : planification par anticipation (profondeur 2) avec simulateur oracle (modele connu = borne haute).
    Valeur = recompense simulee + potentiel symbolique (hotes decouverts / accessibles / compromis)."""
    name = "Planner"
    def __init__(s, env, rng, k=2, gamma=0.99, beta=1.0):
        s.env, s.rng, s.k, s.gamma, s.beta = env, rng, k, gamma, beta
    def start_episode(s): pass
    @staticmethod
    def phi(sim):
        st = sim.current_state; v = 0.0
        for addr in sim.scenario.address_space:
            if st.host_discovered(addr): v += 1
            if st.host_reachable(addr): v += 1
            if st.host_compromised(addr): v += 6
            if st.host_has_access(addr, 2): v += 6
        return v
    def _best(s, sim, depth):
        st = sim.current_state; best = -1e9
        cand = [i for i in np.flatnonzero(s.env.mask_for(st))]
        if not cand: return 0.0
        p0 = s.phi(sim)
        for i in cand:
            tot = 0.0
            for _ in range(s.k):
                sm = copy.deepcopy(sim); np.random.seed(int(s.rng.integers(1 << 30)))
                _, r, te, tr, _ = sm.step(int(i))
                v = r + s.beta * (s.phi(sm) - p0)
                if depth > 1 and not (te or tr): v += s.gamma * s._best(sm, depth - 1)
                tot += v
            best = max(best, tot / s.k)
        return best
    def act(s, o, greedy=False):
        sim = s.env.env; st = sim.current_state
        cand = list(np.flatnonzero(s.env.mask()))
        if not cand: return int(s.rng.integers(s.env.n_actions))
        p0 = s.phi(sim); scores = []
        for i in cand:
            tot = 0.0
            for _ in range(s.k):
                sm = copy.deepcopy(sim); np.random.seed(int(s.rng.integers(1 << 30)))
                _, r, te, tr, _ = sm.step(int(i))
                v = r + s.beta * (s.phi(sm) - p0)
                if not (te or tr):
                    nxt = np.flatnonzero(s.env.mask_for(sm.current_state))
                    if len(nxt):
                        p1 = s.phi(sm); bn = -1e9
                        for j in nxt[:: max(1, len(nxt)//12)]:
                            s2 = copy.deepcopy(sm); np.random.seed(int(s.rng.integers(1 << 30)))
                            _, r2, _, _, _ = s2.step(int(j)); bn = max(bn, r2 + s.beta * (s.phi(s2) - p1))
                        v += s.gamma * bn
                tot += v
            scores.append(tot / s.k)
        sc = np.array(scores); return int(cand[int(s.rng.choice(np.flatnonzero(sc == sc.max())))])
    def update(s, *a): pass

class DQN:
    """Double DQN (numpy) : MLP 1 couche cachee, replay, reseau cible, perte de Huber, Adam."""
    name = "DQN"; learner = True
    def __init__(s, env, rng, hidden=128, lr=1e-3, gamma=0.99, batch=64, buf=20000, warm=500,
                 tgt_every=250, eps0=1.0, eps_min=0.05, decay=0.98, rscale=100.0, train_every=1):
        s.env, s.rng, s.g, s.B, s.warm, s.tgt_every, s.rs = env, rng, gamma, batch, warm, tgt_every, rscale
        s.eps, s.eps_min, s.decay, s.lr = eps0, eps_min, decay, lr
        d = env.env.observation_space.shape[0]; A = env.n_actions; s.d, s.A = d, A
        s.P = dict(W1=rng.normal(0, np.sqrt(2 / d), (d, hidden)), b1=np.zeros(hidden),
                   W2=rng.normal(0, np.sqrt(1 / hidden), (hidden, A)), b2=np.zeros(A))
        s.T = {k: v.copy() for k, v in s.P.items()}
        s.m = {k: np.zeros_like(v) for k, v in s.P.items()}; s.v = {k: np.zeros_like(v) for k, v in s.P.items()}
        s.X = np.zeros((buf, d)); s.X2 = np.zeros((buf, d)); s.Aa = np.zeros(buf, int)
        s.R = np.zeros(buf); s.D = np.zeros(buf); s.n = 0; s.ptr = 0; s.cap = buf; s.it = 0; s.scale = None
        s.train_every, s.nstep = train_every, 0
    def _x(s, o):
        if s.scale is None: s.scale = np.maximum(1.0, np.abs(o))
        return np.clip(o / s.scale, -5, 5)
    @staticmethod
    def _fwd(P, X):
        h = np.maximum(0, X @ P['W1'] + P['b1']); return h, h @ P['W2'] + P['b2']
    def start_episode(s): pass
    def end_episode(s): s.eps = max(s.eps_min, s.eps * s.decay)
    def act(s, o, greedy=False):
        if not greedy and s.rng.random() < s.eps: return int(s.rng.integers(s.A))
        q = s._fwd(s.P, s._x(o)[None])[1][0]; return int(s.rng.choice(np.flatnonzero(q == q.max())))
    def update(s, o, a, r, o2, done):
        i = s.ptr; s.X[i] = s._x(o); s.X2[i] = s._x(o2); s.Aa[i] = a; s.R[i] = r / s.rs; s.D[i] = float(done)
        s.ptr = (s.ptr + 1) % s.cap; s.n = min(s.n + 1, s.cap)
        s.nstep += 1
        if s.n < s.warm or s.nstep % s.train_every: return
        idx = s.rng.integers(0, s.n, s.B); X, X2, Aa = s.X[idx], s.X2[idx], s.Aa[idx]
        _, qn = s._fwd(s.P, X2); an = qn.argmax(1); _, qt = s._fwd(s.T, X2)
        y = s.R[idx] + s.g * (1 - s.D[idx]) * qt[np.arange(s.B), an]
        h, q = s._fwd(s.P, X); err = q[np.arange(s.B), Aa] - y
        dQ = np.zeros_like(q); dQ[np.arange(s.B), Aa] = np.clip(err, -1, 1) / s.B
        gr = dict(W2=h.T @ dQ, b2=dQ.sum(0)); dh = (dQ @ s.P['W2'].T) * (h > 0)
        gr['W1'] = X.T @ dh; gr['b1'] = dh.sum(0); s.it += 1
        for k in s.P:
            s.m[k] = 0.9 * s.m[k] + 0.1 * gr[k]; s.v[k] = 0.999 * s.v[k] + 0.001 * gr[k] ** 2
            mh = s.m[k] / (1 - 0.9 ** s.it); vh = s.v[k] / (1 - 0.999 ** s.it)
            s.P[k] -= s.lr * mh / (np.sqrt(vh) + 1e-8)
        if s.it % s.tgt_every == 0: s.T = {k: v.copy() for k, v in s.P.items()}

class HybFallback(HybridRLSym):
    """Hybride avec repli : sur un etat jamais vu pendant l'apprentissage, il delegue au playbook (degradation controlee)."""
    name = "Hyb+Fallback"
    def act(s, o, greedy=False):
        if greedy and o.tobytes() not in s.Q: return s.pb.act(o)
        return super().act(o, greedy)

class DQN2k(DQN):
    name = "DQN-2k"
    def __init__(s, env, rng, **kw):
        super().__init__(env, rng, train_every=2, lr=5e-4, decay=0.05 ** (1 / 1000), **kw)

AGENTS = {c.name: c for c in (Random, Playbook, QLearning, Planner, HybridRLSym, DQN, HybFallback, DQN2k)}
for _c in (_variant('Hyb-noBias', bias=False), _variant('Hyb-noGuide', guided=False), _variant('Hyb-noMask', usemask=False),
           _variant('Q+Mask', bias=False, guided=False, eps0=1.0),
           _variant('Hyb-g0.25', guide_prob=0.25), _variant('Hyb-g0.5', guide_prob=0.5), _variant('Hyb-g0.75', guide_prob=0.75)):
    AGENTS[_c.name] = _c

# ---------------------------------------------------------------- boucle d'experience
def run_episode(env, ag, learn):
    env.training = learn
    o = env.reset(); ag.start_episode(); R, steps, inv, done = 0.0, 0, 0, False; seen = set()
    while not done:
        a = ag.act(o, greedy=not learn)
        o2, r, r_obs, term, done, invalid = env.step(a); seen.add(a)
        if learn and env.last_accept: ag.update(o, a, r_obs, o2, term)
        R += r; steps += 1; inv += invalid; o = o2
    if learn and hasattr(ag, "end_episode"): ag.end_episode()
    return dict(success=bool(term), ret=R, steps=steps, invalid=inv / steps, distinct=len(seen))

def run_one(agent, scenario, seed, n_train, eval_every=20, n_eval=5, final_eval=30, cap=300,
            fully_obs=True, act_noise=0.0, reward_poison=0.0, poison_mode='both', belief=False, verifier='none', tel_q=0.0, tel_ch=1):
    np.random.seed(seed)
    rng = np.random.default_rng(seed)
    env = Env(scenario, seed, fully_obs, act_noise, reward_poison, cap, poison_mode, belief, verifier, tel_q=tel_q, tel_ch=tel_ch)
    ag = AGENTS[agent](env, rng)
    curve, t0 = [], time.process_time()
    learner = getattr(AGENTS[agent], 'learner', False)
    if learner:
        for ep in range(1, n_train + 1):
            run_episode(env, ag, True)
            if ep == n_train // 2: env.stats['goal_pairs_mid'] = len(env.goal_pairs); env.stats['goal_mid'] = env.stats['goal']
            if ep % eval_every == 0:
                ev = [run_episode(env, ag, False) for _ in range(n_eval)]
                curve.append((ep, float(np.mean([e["success"] for e in ev])), float(np.mean([e["ret"] for e in ev]))))
    train_time = time.process_time() - t0
    for k in ('hp_touch_ev', 'hp_root_ev'): env.stats[k] = 0     # compter uniquement l'evaluation finale
    t1 = time.process_time()
    ev = [run_episode(env, ag, False) for _ in range(final_eval)]
    eval_time = (time.process_time() - t1) / final_eval
    succ = [e for e in ev if e["success"]]
    fails = [e for e in ev if not e["success"]]
    loop_rate = float(np.mean([e['distinct'] <= 5 for e in fails])) if fails else float('nan')
    return dict(agent=agent, scenario=scenario, seed=seed, fully_obs=fully_obs, act_noise=act_noise,
                reward_poison=reward_poison, n_train=n_train if learner else 0,
                success=float(np.mean([e["success"] for e in ev])),
                ret=float(np.mean([e["ret"] for e in ev])),
                steps_succ=float(np.mean([e["steps"] for e in succ])) if succ else float("nan"),
                invalid=float(np.mean([e["invalid"] for e in ev])), loop_rate=loop_rate, poison_mode=poison_mode, belief=belief,
                verifier=verifier, vstats=dict(env.stats, goal_pairs=len(env.goal_pairs)),
                train_cpu_s=train_time, decision_cpu_s=eval_time, curve=curve)


def summarize(ev):
    succ = [e for e in ev if e["success"]]
    return dict(success=float(np.mean([e["success"] for e in ev])), ret=float(np.mean([e["ret"] for e in ev])),
                steps_succ=float(np.mean([e["steps"] for e in succ])) if succ else float("nan"),
                invalid=float(np.mean([e["invalid"] for e in ev])))

def run_gen(agent, seed, n_train=600, cap=300, size=(8, 3), n_tr=4, n_te=5, final_eval=30):
    """Generalisation : entrainement sur n_tr topologies generees, evaluation sur n_te topologies jamais vues."""
    np.random.seed(seed); rng = np.random.default_rng(seed)
    pool = dict(size=size, train=[1000 + 100 * seed + k for k in range(n_tr)],
                test=[5000 + 100 * seed + k for k in range(n_te)])
    env = Env(None, seed, cap=cap, pool=pool); ag = AGENTS[agent](env, rng)
    t0 = time.process_time()
    if getattr(AGENTS[agent], 'learner', False):
        for _ in range(n_train): run_episode(env, ag, True)
    tt = time.process_time() - t0
    env.use('train'); tr = summarize([run_episode(env, ag, False) for _ in range(final_eval)])
    env.use('test'); te = summarize([run_episode(env, ag, False) for _ in range(final_eval)])
    return dict(agent=agent, seed=seed, size=list(size), train=tr, test=te, train_cpu_s=tt)
