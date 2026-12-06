"""Exps 4-7 : telemetrie compromise, honeypot, tres grand reseau, defense CybORG CAGE-2."""
import json, glob, numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
OUT = "outputs"; R = np.random.default_rng(0)
load = lambda pat: pd.DataFrame([json.loads(l) for f in sorted(glob.glob(pat)) for l in open(f)])
def ci(x, B=10000):
    x = np.asarray(x, float); x = x[~np.isnan(x)]
    if not len(x): return (np.nan,) * 3
    return (x.mean(), *np.percentile(R.choice(x, (B, len(x))).mean(1), [2.5, 97.5]))
fmt = lambda x, d=2: "--" if np.isnan(ci(x)[0]) else "{:.{d}f} [{:.{d}f}, {:.{d}f}]".format(*ci(x), d=d)
pm = lambda x, d: f"${np.nanmean(x):.{d}f}\\pm{np.nanstd(x, ddof=1):.{d}f}$"
V4, ROWS = {}, {}
v4 = load("results/v4_*.jsonl"); M = load("results/mech_*.jsonl"); ext = load("results/ext_main_*.jsonl")
LAB = {"Random": "Random", "Playbook": "Playbook", "QLearning": "Q-learning", "HybridRLSym": "RL+Symbolic", "DQN": "Double DQN",
       "Sleep": "No defence (sleep)", "Reactive": "Reactive playbook"}
# ---------- Exp 5 honeypot
H = v4[v4.exp == "H_honeypot"].copy()
try:
    HP = load("results/v4hp.jsonl")   # apprenants re-executes : compteurs d'evaluation limites a l'evaluation finale
    if len(HP): H = pd.concat([H[~H.agent.isin(HP.agent.unique())], HP], ignore_index=True)
except Exception: pass
for k in ("hp_touch_tr", "hp_root_tr", "hp_touch_ev", "hp_root_ev"): H[k] = H.vstats.apply(lambda v: v.get(k, 0))
rows = []
for ag in ("Random", "Playbook", "QLearning", "HybridRLSym"):
    x = H[H.agent == ag]
    if not len(x): continue
    tr = "--" if ag in ("Random", "Playbook") else fmt(x.hp_root_tr, 0)
    rows.append(f"{LAB[ag]} & {len(x)} & {fmt(x.success)} & {fmt(x.ret, 1)} & {fmt(x.hp_touch_ev / 30, 2)} & {fmt(x.hp_root_ev / 30, 2)} & {tr}\\\\")
    V4[f"hp_{ag}"] = dict(succ=x.success.mean(), ret=x.ret.mean(), touch_ev=(x.hp_touch_ev / 30).mean(), root_ev=(x.hp_root_ev / 30).mean(),
                          root_tr=x.hp_root_tr.mean(), touch_tr=x.hp_touch_tr.mean())
ROWS["honeypot"] = rows
# ---------- Exp 4 telemetrie
T = v4[v4.exp == "T_telemetry"].copy()
T["q"] = T.key.str.extract(r"'tel_q', ([0-9.]+)").astype(float); T["ch"] = T.key.str.extract(r"'tel_ch', (\d)").astype(int)
T["fooled"] = T.vstats.apply(lambda v: v.get("tel_fooled", 0)); T["pois"] = T.vstats.apply(lambda v: v.get("poisoned", 0))
base = ext[(ext.exp == "X3_mitig") & (ext.attack == "fabricate0.05") & (ext.verifier == "consistency")] if len(ext) else pd.DataFrame()
tel = {}
for ag in ("QLearning", "HybridRLSym"):
    for ch in (1, 2):
        pts = {0.0: base[base.agent == ag].success.values}
        for q, g in T[(T.agent == ag) & (T.ch == ch)].groupby("q"): pts[float(q)] = g.success.values
        tel[(ag, ch)] = dict(sorted(pts.items()))
rows = []
for ch in (1, 2):
    for q in sorted(set(T.q)):
        if not ((T.ch == ch) & (T.q == q)).any(): continue
        g = T[(T.ch == ch) & (T.q == q)]; und = 0.05 * q ** ch
        rows.append(f"{ch} & {q:g} & {100*und:.3g}\\% & {fmt(g[g.agent=='QLearning'].success)} & {fmt(g[g.agent=='HybridRLSym'].success)} & {(g.fooled / g.pois.clip(lower=1)).mean():.3f}\\\\")
ROWS["telemetry"] = rows
for (ag, ch), pts in tel.items(): V4[f"tel_{ag}_{ch}"] = {str(k): float(np.mean(v)) for k, v in pts.items()}
# ---------- Exp 6 huge
S = v4[v4.exp == "S_huge"]
rows = []
for i, ag in enumerate(("Random", "Playbook", "QLearning", "HybridRLSym")):
    x = S[S.agent == ag]
    if not len(x): continue
    stp = "---" if x.steps_succ.isna().all() else pm(x.steps_succ, 1)
    trc = "0.0" if ag in ("Random", "Playbook") else pm(x.train_cpu_s, 1)
    rows.append(f"{'huge' if i == 0 else ''} & {LAB[ag]}{'' if len(x) == 10 else f' ({len(x)} seeds)'} & {pm(x.success, 2)} & {pm(x.ret, 1)} & {stp} & ${x.invalid.mean():.2f}$ & {trc} & {x.decision_cpu_s.mean():.3f}\\\\")
    V4[f"huge_{ag}"] = dict(n=len(x), succ=x.success.mean(), ret=x.ret.mean(), steps=x.steps_succ.mean(), inv=x.invalid.mean(), cpu=x.train_cpu_s.mean())
ROWS["huge"] = rows
# ---------- Exp 7 CAGE
C = load("results/cage_*.jsonl")
rows = []
if len(C):
    nom, poi = C[C.poison == 0], C[C.poison > 0]
    for ag in ("Sleep", "Reactive", "QLearning", "HybridRLSym", "DQN"):
        x, y = nom[nom.agent == ag], poi[poi.agent == ag]
        if not len(x): continue
        rows.append(f"{LAB[ag]} & {len(x)} & {fmt(x.R_B_line, 1)} & {fmt(x.R_Meander, 1)} & {fmt(y.R_B_line, 1) if len(y) else '--'} & {x.train_cpu_s.mean():.0f}\\\\")
        V4[f"cage_{ag}"] = dict(n=len(x), bl=x.R_B_line.mean(), me=x.R_Meander.mean(), pois=(y.R_B_line.mean() if len(y) else np.nan), n_p=len(y), cpu=x.train_cpu_s.mean())
ROWS["cage"] = rows
# ---------- figures
BLUE, ORANGE, AQUA, YEL, INK, GRID = "#257de0", "#f47230", "#00b894", "#f2a600", "#333333", "#e6e6e6"
plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False})
def line(a, xs, ys, col, lab, ls="-"):
    m = [ci(v) for v in ys]
    a.plot(xs, [x[0] for x in m], ls, marker="o", color=col, ms=4, lw=1.5, label=lab); a.fill_between(xs, [x[1] for x in m], [x[2] for x in m], color=col, alpha=.15, lw=0)
fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.8))
for (ag, ch), col, ls in [(("QLearning", 1), BLUE, "-"), (("QLearning", 2), BLUE, "--"), (("HybridRLSym", 1), ORANGE, "-"), (("HybridRLSym", 2), ORANGE, "--")]:
    pts = tel[(ag, ch)]; line(ax[0], list(pts), list(pts.values()), col, f"{LAB[ag]}, {ch} channel{'s' if ch > 1 else ''}", ls)
ax[0].set_xlabel("probability $q$ that the attacker forges a telemetry channel"); ax[0].set_ylabel("success (fabrication, $p=0.05$)"); ax[0].set_ylim(-.02, 1.05)
ax[0].set_title("(a) Consistency check under telemetry compromise", loc="left", fontsize=8.5, color=INK, pad=4); ax[0].legend(fontsize=6.5, loc="lower left")
# (b) succes contre taux de fabrication NON detecte : verification (telemetrie) vs sans verification (budget)
for ag, col in (("QLearning", BLUE), ("HybridRLSym", ORANGE)):
    Bd = M[(M.exp == "B_budget") & (M.agent == ag) & (M.poison_mode == "fabricate")]
    xs, ys = zip(*sorted((float(p), g.success.mean()) for p, g in Bd.groupby("reward_poison")))
    if len(ext):
        f5 = ext[(ext.exp == "X3_mitig") & (ext.agent == ag) & (ext.attack == "fabricate0.05") & (ext.verifier == "none")].success.mean()
        xs, ys = list(xs) + [0.05], list(ys) + [f5]
    ax[1].plot(xs, ys, "-", color=col, lw=1.2, alpha=.8, label=f"{LAB[ag]}, no verifier")
    tx = [(0.05 * q ** ch, g.success.mean()) for (q, ch), g in T[T.agent == ag].groupby(["q", "ch"])]
    ax[1].scatter([t[0] for t in tx], [t[1] for t in tx], color=col, marker="s", s=22, zorder=3, label=f"{LAB[ag]}, verifier + forged telemetry")
ax[1].set_xscale("log"); ax[1].set_xlabel("rate of undetected fabricated rewards (log scale)"); ax[1].set_ylabel("success"); ax[1].set_ylim(-.02, 1.05)
ax[1].set_title("(b) Verification acts by lowering the effective budget", loc="left", fontsize=8.5, color=INK, pad=4); ax[1].legend(fontsize=6.5, loc="lower left")
for a in ax: a.yaxis.grid(True, color=GRID, lw=.6)
plt.tight_layout(); plt.savefig(f"{OUT}/fig_telemetry.pdf"); plt.savefig(f"{OUT}/fig_telemetry.png", dpi=200); plt.close()
if len(C):
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 3.4))
    for ag, col in (("QLearning", BLUE), ("HybridRLSym", ORANGE), ("DQN", AQUA)):
        x = nom[nom.agent == ag]
        if not len(x): continue
        Cv = np.array([[c[1] for c in cu] for cu in x.curve]); X = [c[0] for c in x.curve.iloc[0]]
        mu, sd = Cv.mean(0), Cv.std(0, ddof=1) if len(x) > 1 else np.zeros(len(X))
        ax[0].plot(X, mu, color=col, lw=1.5, label=LAB[ag]); ax[0].fill_between(X, mu - sd, mu + sd, color=col, alpha=.15, lw=0)
    for ag, col, ls in (("Reactive", YEL, "--"), ("Sleep", "#888888", ":")):
        v = nom[nom.agent == ag].R_B_line.mean(); ax[0].axhline(v, color=col, ls=ls, lw=1.2, label=LAB[ag])
    ax[0].set_xlabel("training episodes (100 steps, vs. B_line)"); ax[0].set_ylabel("episode reward (higher is better)")
    ax[0].set_title("(a) Learning curves (greedy evaluation)", loc="left", fontsize=8.5, color=INK, pad=4); ax[0].legend(fontsize=6.5, loc="upper center", bbox_to_anchor=(0.5, -0.24), ncol=3)
    ags = [a for a in ("Reactive", "QLearning", "HybridRLSym", "DQN") if (nom.agent == a).any()]
    w = 0.27; xx = np.arange(len(ags))
    for k, (lab, getter, col) in enumerate([("seen attacker (B_line)", lambda a: nom[nom.agent == a].R_B_line, BLUE),
                                            ("unseen attacker (Meander)", lambda a: nom[nom.agent == a].R_Meander, ORANGE),
                                            ("poisoned training, $p=0.1$", lambda a: poi[poi.agent == a].R_B_line, AQUA)]):
        ms = [ci(getter(a))[0] for a in ags]
        lo = [m - ci(getter(a))[1] if not np.isnan(m) else 0 for m, a in zip(ms, ags)]; hi = [ci(getter(a))[2] - m if not np.isnan(m) else 0 for m, a in zip(ms, ags)]
        ax[1].bar(xx + (k - 1) * w, ms, w * .92, color=col, label=lab, yerr=[lo, hi], error_kw=dict(ecolor=INK, lw=.8, capsize=1.5), zorder=3)
    ax[1].set_xticks(xx); ax[1].set_xticklabels([LAB[a].replace(" playbook", "\nplaybook").replace("RL+Symbolic", "RL+\nSymbolic").replace("Double DQN", "Double\nDQN") for a in ags], fontsize=7)
    ax[1].set_ylabel("episode reward (higher is better)"); ax[1].axhline(0, color="#999999", lw=.6)
    ax[1].set_title("(b) Seen vs. unseen attacker, and poisoning", loc="left", fontsize=8.5, color=INK, pad=4); ax[1].legend(fontsize=6.5, loc="upper center", bbox_to_anchor=(0.5, -0.24), ncol=2)
    for a in ax: a.yaxis.grid(True, color=GRID, lw=.6)
    plt.tight_layout(); plt.savefig(f"{OUT}/fig_cage.pdf"); plt.savefig(f"{OUT}/fig_cage.png", dpi=200); plt.close()
json.dump(dict(V4=V4, ROWS=ROWS), open(f"{OUT}/v4_summary.json", "w"), indent=1, default=float)
for k, v in V4.items(): print(k, {a: (round(b, 3) if isinstance(b, float) else b) for a, b in v.items()})
for k, r in ROWS.items(): print("==", k); print("\n".join(r))
