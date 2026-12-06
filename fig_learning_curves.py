"""Figure 'learning curves' of the article (small, medium, large): greedy success rate vs. training episodes,
mean +/- std over seeds, for Q-learning and RL+Symbolic. Reads results/, writes outputs/fig_learning_curves_v2.pdf."""
import json, glob, os, numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
OUT = "outputs"; os.makedirs(OUT, exist_ok=True)
ld = lambda pat: pd.DataFrame([json.loads(l) for f in sorted(glob.glob(pat)) for l in open(f)])
main = ld("results/runs.jsonl")
LG = pd.concat([ld("results/runs_large_[01].jsonl").query("agent in ['Random','Playbook']"), ld("results/runs_large_e5_*.jsonl")], ignore_index=True)
INK, GRID = "#333333", "#e6e6e6"
plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False})
fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.4))
E1 = main[main.exp == "E1"]
for ax, sc, df, xmax in [(axs[0], "small", E1[E1.scenario == "small"], None), (axs[1], "medium", E1[E1.scenario == "medium"], None), (axs[2], "large", LG, 600)]:
    for ag, col, lab in [("QLearning", "#257de0", "Q-learning"), ("HybridRLSym", "#f47230", "RL+Symbolic")]:
        C = np.array([[c[1] for c in cu] for cu in df[df.agent == ag].curve]); X = np.array([c[0] for c in df[df.agent == ag].curve.iloc[0]])
        mu, sd = C.mean(0), C.std(0, ddof=1)
        ax.plot(X, mu, color=col, lw=1.5, label=lab); ax.fill_between(X, np.clip(mu - sd, 0, 1), np.clip(mu + sd, 0, 1), color=col, alpha=.18, lw=0)
    if xmax: ax.set_xlim(0, xmax)
    ax.set_ylim(-.02, 1.04); ax.set_title(sc, fontsize=8.5, color=INK); ax.set_xlabel("training episodes"); ax.yaxis.grid(True, color=GRID, lw=.6)
axs[0].set_ylabel("greedy success rate"); axs[0].legend(loc="lower right", fontsize=7)
plt.tight_layout(); plt.savefig(f"{OUT}/fig_learning_curves_v2.pdf"); plt.savefig(f"{OUT}/fig_learning_curves_v2.png", dpi=200)
print("written", f"{OUT}/fig_learning_curves_v2.pdf")
