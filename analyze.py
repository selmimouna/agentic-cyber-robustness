import json, numpy as np, pandas as pd, os
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats
OUT = "outputs"; os.makedirs(OUT, exist_ok=True)
rows = [json.loads(l) for l in open("results/runs.jsonl")]
df = pd.DataFrame(rows)
ORDER = ["Random", "Playbook", "QLearning", "Planner", "HybridRLSym"]
LAB = {"Random": "Random", "Playbook": "Playbook (Reactive)", "QLearning": "Q-learning (Adaptive)",
       "Planner": "Lookahead planner (Proactive)", "HybridRLSym": "RL+Symbolic (Hybrid)"}
def ms(x, d=2): x = np.asarray(x, float); x = x[~np.isnan(x)]; return f"{x.mean():.{d}f} $\\pm$ {x.std(ddof=1) if len(x)>1 else 0:.{d}f}" if len(x) else "--"

# ---------- E1 table
e1 = df[df.exp == "E1"]
lines = ["\\begin{table}[t]\\centering\\small",
 "\\caption{Nominal comparison on NASim scenarios (mean $\\pm$ std over seeds; 30 greedy evaluation episodes per seed, 10 for the Planner on tiny, 3 on small).}\\label{tab:e1}",
 "\\begin{tabular}{llcccccc}\\toprule",
 "Scenario & Agent & Success & Return & Steps (succ.) & Invalid act. & Train CPU (s) & Eval CPU per episode (ms) \\\\\\midrule"]
for sc in ["tiny", "small", "medium"]:
    for ag in ORDER:
        d = e1[(e1.scenario == sc) & (e1.agent == ag)]
        if d.empty: continue
        lines.append(f"{sc} & {LAB[ag]} & {ms(d.success)} & {ms(d.ret,1)} & {ms(d.steps_succ,1)} & {ms(d.invalid)} & {ms(d.train_cpu_s,1)} & {ms(d.decision_cpu_s*1000/ d.steps_succ.clip(lower=1) if False else d.decision_cpu_s*1000,0)} \\\\")
    lines.append("\\midrule")
lines[-1] = "\\bottomrule\\end{tabular}\\end{table}"
open(f"{OUT}/table_e1.tex", "w").write("\n".join(lines))
print("\n".join(lines))

# ---------- tests statistiques (vs HybridRLSym), Holm
def holm(p):
    p = np.array(p); o = np.argsort(p); m = len(p); adj = np.empty(m); run = 0
    for r, i in enumerate(o): run = max(run, (m - r) * p[i]); adj[i] = min(1, run)
    return adj
res = []
for sc in ["tiny", "small", "medium"]:
    ref = e1[(e1.scenario == sc) & (e1.agent == "HybridRLSym")]
    for metric in ["ret", "success", "steps_succ"]:
        pv, names = [], []
        for ag in ORDER[:-1]:
            d = e1[(e1.scenario == sc) & (e1.agent == ag)]
            if d.empty or len(d) < 3: continue
            a, b = ref[metric].dropna(), d[metric].dropna()
            if len(a) < 3 or len(b) < 3: continue
            try: p = stats.mannwhitneyu(a, b, alternative="two-sided").pvalue
            except ValueError: p = 1.0
            pv.append(p); names.append(ag)
        for n, p, pa in zip(names, pv, holm(pv)): res.append(dict(scenario=sc, metric=metric, vs=n, p=p, p_holm=pa))
pd.DataFrame(res).to_csv(f"{OUT}/stats_e1.csv", index=False)

# ---------- courbes d'apprentissage
fig, axs = plt.subplots(1, 3, figsize=(12, 3.2))
sample_eff = []
for ax, sc in zip(axs, ["tiny", "small", "medium"]):
    for ag in ["QLearning", "HybridRLSym"]:
        d = e1[(e1.scenario == sc) & (e1.agent == ag)]
        if d.empty: continue
        C = np.array([[c[1] for c in cu] for cu in d.curve]); X = [c[0] for c in d.curve.iloc[0]]
        m, s = C.mean(0), C.std(0, ddof=1)
        ax.plot(X, m, label=LAB[ag]); ax.fill_between(X, m - s, np.minimum(1, m + s), alpha=.2)
        first = [next((x for x, v in zip(X, c) if v >= .9), np.nan) for c in C]
        sample_eff.append(dict(scenario=sc, agent=ag, episodes_to_90=np.nanmean(first), reached=int(np.sum(~np.isnan(first))), n=len(first)))
    ax.set_title(sc); ax.set_xlabel("training episodes"); ax.set_ylim(-.02, 1.02)
axs[0].set_ylabel("greedy success rate"); axs[0].legend(fontsize=7)
plt.tight_layout(); plt.savefig(f"{OUT}/fig_learning_curves.pdf"); plt.savefig(f"{OUT}/fig_learning_curves.png", dpi=200); plt.close()
pd.DataFrame(sample_eff).to_csv(f"{OUT}/sample_efficiency.csv", index=False); print(pd.DataFrame(sample_eff))

# ---------- E2 robustesse
base = e1[e1.scenario == "small"].assign(level=0.0)
panels = [("E2_noise", "act_noise", "Action-execution noise p"), ("E2_poison", "reward_poison", "Reward-poisoning rate p"),
          ("E2_pobs", None, "Observability")]
fig, axs = plt.subplots(1, 2, figsize=(8.5, 3.2)); tab = []
for ax, (exp, col, xl) in zip(axs, panels[:2]):
    for ag in ORDER:
        d = df[(df.exp == exp) & (df.agent == ag)]
        if d.empty: continue
        b = base[base.agent == ag].assign(**{col: 0.0}) if ag != "Planner" or exp == "E2_noise" else None
        full = pd.concat([b, d]) if b is not None else d
        g = full.groupby(col).ret.agg(["mean", "std", "count"]); gs = full.groupby(col).success.mean()
        ax.errorbar(g.index, g["mean"], yerr=g["std"], marker="o", capsize=2, label=LAB[ag])
        for lv in g.index: tab.append(dict(exp=exp, agent=ag, level=lv, ret_mean=g.loc[lv, "mean"], ret_std=g.loc[lv, "std"], success=gs.loc[lv], n=int(g.loc[lv, "count"])))
    ax.set_xlabel(xl); ax.set_ylabel("return (true reward)")
axs[0].legend(fontsize=6)
plt.tight_layout(); plt.savefig(f"{OUT}/fig_robustness.pdf"); plt.savefig(f"{OUT}/fig_robustness.png", dpi=200); plt.close()
d = df[df.exp == "E2_pobs"]
for ag in ORDER:
    x = d[d.agent == ag]; b = base[base.agent == ag]
    if len(x): tab.append(dict(exp="E2_pobs", agent=ag, level="partial", ret_mean=x.ret.mean(), ret_std=x.ret.std(), success=x.success.mean(), n=len(x)))
T = pd.DataFrame(tab); T.to_csv(f"{OUT}/robustness_table.csv", index=False); print(T.round(2).to_string())
df.drop(columns=["curve"]).to_csv(f"{OUT}/all_runs.csv", index=False)
