"""Mecanisme (dose-reponse de l'exploration guidee), courbes de budget d'attaque, DQN sous attaque et en generalisation."""
import json, glob, os, numpy as np, pandas as pd
from scipy import stats
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
OUT = "outputs"; R = np.random.default_rng(0)
load = lambda pat: pd.DataFrame([json.loads(l) for f in sorted(glob.glob(pat)) for l in open(f)])
def ci(x, B=10000):
    x = np.asarray(x, float); x = x[~np.isnan(x)]
    if not len(x): return (np.nan,) * 3
    return (x.mean(), *np.percentile(R.choice(x, (B, len(x))).mean(1), [2.5, 97.5]))
fmt = lambda x, d=2: "--" if np.isnan(ci(x)[0]) else "{:.{d}f} [{:.{d}f}, {:.{d}f}]".format(*ci(x), d=d)
e90 = lambda c: next((x for x, v, _ in c if v >= .9), np.nan)
M = load("results/mech_*.jsonl"); diag = load("results/diag.jsonl"); ext = load("results/ext_main_*.jsonl"); main = load("results/runs.jsonl")
LAM = {"Hyb-noGuide": 0.0, "Hyb-g0.25": 0.25, "Hyb-g0.5": 0.5, "Hyb-g0.75": 0.75, "HybridRLSym": 1.0}
res = {}
# ---------- M : dose-reponse
mp, mn = M[M.exp == "M_poison"].copy(), M[M.exp == "M_nominal"].copy()
for df in (mp, mn):
    df["gp"] = df.vstats.apply(lambda v: v.get("goal_pairs", np.nan)); df["gp_mid"] = df.vstats.apply(lambda v: v.get("goal_pairs_mid", np.nan))
    df["lam"] = df.agent.map(LAM)
mn["e90"] = mn.curve.apply(e90)
rows = []
for ag in list(LAM) + ["QLearning"]:
    a, b = mp[mp.agent == ag], mn[mn.agent == ag]
    lab = f"$\\lambda={LAM[ag]:g}$" if ag in LAM else "Q-learning (uniform)"
    rows.append(dict(agent=ag, lab=lab, n_p=len(a), succ=fmt(a.success), succ_m=a.success.mean(), loop=a.loop_rate.dropna().mean(),
                     n_n=len(b), e90=fmt(b.e90, 0), e90_m=b.e90.mean(), gp=fmt(b.gp, 1), gp_m=b.gp.mean()))
T = pd.DataFrame(rows); print(T.drop(columns=["lab"]).to_string())
h = mp[mp.agent.isin(LAM)]
if len(h) > 10:
    rho = stats.spearmanr(h.lam, h.success); res["rho_lam_succ"] = (rho.statistic, rho.pvalue)
    hn = mn[mn.agent.isin(LAM)]
    rho2 = stats.spearmanr(hn.lam, hn.e90); res["rho_lam_e90"] = (rho2.statistic, rho2.pvalue)
    rho3 = stats.spearmanr(hn.lam, hn.gp); res["rho_lam_gp"] = (rho3.statistic, rho3.pvalue)
    cond = T[T.agent.isin(LAM)]; rho4 = stats.spearmanr(cond.gp_m, cond.succ_m); res["rho_gp_succ_cond"] = (rho4.statistic, rho4.pvalue)
    s1, s0 = h[h.success >= .5].gp_mid, h[h.success < .5].gp_mid
    if len(s1) > 2 and len(s0) > 2: res["gpmid_succ_vs_fail"] = (s1.mean(), s0.mean(), stats.mannwhitneyu(s1, s0).pvalue, len(s1), len(s0))
print(res)
# ---------- B : courbes de budget
d1 = diag[diag.exp == "D1_poison"]; B = M[M.exp == "B_budget"]
nom = main[(main.exp == "E1") & (main.scenario == "small")]
def curve(ag, mode):
    pts = {0.0: nom[nom.agent == ag].success.values}
    src = pd.concat([B[(B.agent == ag) & (B.poison_mode == mode)]] +
                    ([d1[(d1.agent == ag) & (d1.poison_mode == "pos")]] if mode == "pos" else
                     [ext[(ext.exp == "X3_mitig") & (ext.agent == ag) & (ext.attack == "fabricate0.05") & (ext.verifier == "none")]] if len(ext) else []))
    for p, g in src.groupby("reward_poison"): pts[float(p)] = g.success.values
    return dict(sorted(pts.items()))
CB = {(ag, mode): curve(ag, mode) for ag in ("QLearning", "HybridRLSym") for mode in ("pos", "fabricate")}
def p50(c):
    ps = [p for p, v in c.items() if p > 0 and np.mean(v) < 0.5]; return min(ps) if ps else np.nan
for k, c in CB.items(): print(k, {p: (round(np.mean(v), 2), len(v)) for p, v in c.items()}, "p50:", p50(c))
# ---------- DQN sous attaque / generalisation
DQ = load("results/ext_dqn2_*.jsonl")
if len(DQ):
    dp = DQ[DQ.exp == "D1_poison"]; dg = DQ[DQ.exp == "X2_gen"]
    print("DQN poison n", len(dp), fmt(dp.success) if len(dp) else "")
    if len(dg): print("DQN gen n", len(dg), fmt(dg.train.apply(lambda d: d["success"])), fmt(dg.test.apply(lambda d: d["success"])))
# ---------- figure 2x2
BLUE, ORANGE, INK, GRID = "#257de0", "#f47230", "#333333", "#e6e6e6"
plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False})
fig, ax = plt.subplots(2, 2, figsize=(7.2, 5.0))
def line(a, xs, ys, col, lab, logx=False):
    m = [ci(v) for v in ys]; mu = [x[0] for x in m]
    a.plot(xs, mu, "-o", color=col, ms=4, lw=1.5, label=lab); a.fill_between(xs, [x[1] for x in m], [x[2] for x in m], color=col, alpha=.18, lw=0)
lam = list(LAM)
if len(h) > 10:
    line(ax[0, 0], [LAM[g] for g in lam], [mp[mp.agent == g].success.values for g in lam], ORANGE, "RL+Symbolic, varying $\\lambda$")
    q = mp[mp.agent == "QLearning"].success.values; ax[0, 0].axhline(q.mean(), color=BLUE, lw=1.2, ls="--", label="Q-learning (uniform exploration)")
    ax[0, 0].set_xlabel("share of exploration guided by the playbook, $\\lambda$"); ax[0, 0].set_ylabel("success under poisoning ($p=0.1$)"); ax[0, 0].set_ylim(-.02, 1.05)
    ax[0, 0].set_title("(a) Robustness falls as guidance rises", loc="left", fontsize=8.5, color=INK); ax[0, 0].legend(fontsize=7, loc="lower left")
    line(ax[0, 1], [LAM[g] for g in lam], [mn[mn.agent == g].e90.values for g in lam], ORANGE, "RL+Symbolic")
    ax[0, 1].axhline(mn[mn.agent == "QLearning"].e90.mean(), color=BLUE, lw=1.2, ls="--", label="Q-learning")
    ax[0, 1].set_xlabel("share of exploration guided by the playbook, $\\lambda$"); ax[0, 1].set_ylabel("episodes to 90% success (lower = faster)")
    ax[0, 1].set_title("(b) Learning speed: only full guidance is faster", loc="left", fontsize=8.5, color=INK); ax[0, 1].legend(fontsize=7)
for j, (mode, tl) in enumerate([("pos", "(c) Goal-reward sign flip"), ("fabricate", "(d) Fabricated goal rewards")]):
    a = ax[1, j]
    for ag, col, lab in [("QLearning", BLUE, "Q-learning"), ("HybridRLSym", ORANGE, "RL+Symbolic")]:
        c = CB[(ag, mode)]; z = 7e-4 if mode == "fabricate" else 7e-3; xs = [p if p > 0 else z for p in c]; line(a, xs, list(c.values()), col, lab)
    a.set_xscale("log"); a.set_ylim(-.02, 1.05); a.set_xlabel("poisoning rate $p$ (log scale)")
    tk = [7e-4, .002, .005, .01, .02, .05] if mode == "fabricate" else [7e-3, .02, .05, .1, .2, .3]
    a.set_xticks(tk); a.set_xticklabels(["none"] + [f"{t:g}" for t in tk[1:]]); a.minorticks_off(); a.set_ylabel("success rate")
    a.set_title(tl, loc="left", fontsize=8.5, color=INK); a.legend(fontsize=7, loc="lower left")
for a in ax.flat: a.yaxis.grid(True, color=GRID, lw=.6)
plt.tight_layout(); plt.savefig(f"{OUT}/fig_mechanism_budget.pdf"); plt.savefig(f"{OUT}/fig_mechanism_budget.png", dpi=200); plt.close()
json.dump(dict(T=T.to_dict("records"), res={k: [float(x) for x in v] for k, v in res.items()},
               CB={f"{a}|{m}": {str(p): [float(np.mean(v)), len(v)] for p, v in c.items()} for (a, m), c in CB.items()}),
          open(f"{OUT}/v3_summary.json", "w"), indent=1, default=float)
