"""Analyse des experiences etendues : IC bootstrap (seeds), taille d'effet A12, Mann-Whitney + Holm."""
import json, glob, os, numpy as np, pandas as pd
from scipy import stats
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
OUT = "outputs"; os.makedirs(OUT, exist_ok=True)
R = np.random.default_rng(0)
def ci(x, B=10000):
    x = np.asarray(x, float); x = x[~np.isnan(x)]
    if len(x) == 0: return (np.nan, np.nan, np.nan)
    bs = R.choice(x, (B, len(x))).mean(1); return (x.mean(), *np.percentile(bs, [2.5, 97.5]))
def fmt(x, d=2):
    m, lo, hi = ci(x); return "--" if np.isnan(m) else f"{m:.{d}f} [{lo:.{d}f}, {hi:.{d}f}]"
def a12(x, y):
    x, y = np.asarray(x), np.asarray(y); return float(((x[:, None] > y[None]).sum() + 0.5 * (x[:, None] == y[None]).sum()) / (len(x) * len(y)))
def mw(x, y):
    try: return stats.mannwhitneyu(x, y, alternative="two-sided").pvalue
    except ValueError: return 1.0
def holm(p):
    p = np.asarray(p, float); o = np.argsort(p); m = len(p); adj = np.empty(m); run = 0
    for r, i in enumerate(o): run = max(run, (m - r) * p[i]); adj[i] = min(1, run)
    return adj
load = lambda pat: pd.DataFrame([json.loads(l) for f in glob.glob(pat) for l in open(f)])
main = load("results/runs.jsonl"); diag = load("results/diag.jsonl"); ext = load("results/ext_main_*.jsonl"); dqn = load("results/ext_dqn_*.jsonl")
LAB = {"QLearning": "Q-learning", "HybridRLSym": "RL+Symbolic (full)", "Hyb-noBias": "-- prior initialisation", "Hyb-noGuide": "-- guided exploration",
       "Hyb-noMask": "-- validity mask", "Q+Mask": "Q-learning + mask only", "Playbook": "Playbook", "Hyb+Fallback": "RL+Symbolic + fallback", "DQN-2k": "Double DQN"}
lines = {}
# ---------------- D1 : decomposition du poisoning (+ base 'both' de runs.jsonl identique a D1)
d1 = diag[diag.exp == "D1_poison"]
nom = main[(main.exp == "E1") & (main.scenario == "small")]
rows = []
for ag in ["QLearning", "HybridRLSym"]:
    b = nom[nom.agent == ag]
    rows.append(f"{LAB[ag]} & none & 0 & {fmt(b.success)} & -- \\\\")
    for mode, lab in [("neg", "costs only"), ("pos", "goal reward only"), ("both", "both")]:
        for p in (0.1, 0.3):
            x = d1[(d1.agent == ag) & (d1.poison_mode == mode) & (d1.reward_poison == p)]
            lr = x.loop_rate.dropna()
            rows.append(f" & {lab} & {p} & {fmt(x.success)} & {lr.mean():.2f} \\\\" if len(lr) else f" & {lab} & {p} & {fmt(x.success)} & -- \\\\")
    rows.append("\\midrule")
lines["D1"] = rows[:-1]
# test cle : Hyb vs Q sous 'pos' 0.1 et 'both' 0.1
key_tests = []
for mode, p in [("pos", 0.1), ("both", 0.1), ("pos", 0.3), ("both", 0.3)]:
    q = d1[(d1.agent == "QLearning") & (d1.poison_mode == mode) & (d1.reward_poison == p)].sort_values("seed").success.values
    h = d1[(d1.agent == "HybridRLSym") & (d1.poison_mode == mode) & (d1.reward_poison == p)].sort_values("seed").success.values
    key_tests.append(dict(test=f"Q vs Hyb success, poison {mode} {p}", A12=a12(q, h), p=mw(q, h)))
# ---------------- D2 : ablations
d2n = diag[diag.exp == "D2_nominal"]; d2a = diag[diag.exp == "D2_ablation"]
rows = []
for ag in ["HybridRLSym", "Hyb-noBias", "Hyb-noGuide", "Hyb-noMask", "Q+Mask", "QLearning"]:
    n = nom[nom.agent == ag] if ag in ("HybridRLSym", "QLearning") else d2n[d2n.agent == ag]
    def pz(p):
        src = d1 if ag in ("HybridRLSym", "QLearning") else d2a
        return src[(src.agent == ag) & (src.poison_mode == "both") & (src.reward_poison == p)]
    rows.append(f"{LAB[ag]} & {fmt(n.success)} & {fmt(n.ret, 1)} & {fmt(pz(0.1).success)} & {fmt(pz(0.3).success)} \\\\")
lines["D2"] = rows
abl = []
for ag in ["Hyb-noBias", "Hyb-noGuide", "Hyb-noMask", "Q+Mask"]:
    for p in (0.1, 0.3):
        h = d1[(d1.agent == "HybridRLSym") & (d1.poison_mode == "both") & (d1.reward_poison == p)].success.values
        x = d2a[(d2a.agent == ag) & (d2a.reward_poison == p)].success.values
        abl.append(dict(test=f"{ag} vs full hybrid, both {p}", A12=a12(x, h), p=mw(x, h)))
adj = holm([t["p"] for t in abl])
for t, pa in zip(abl, adj): t["p_holm"] = pa
# ---------------- D3 : observabilite partielle
d3 = diag[diag.exp.isin(["D3_memoryless", "D3_belief"])]
rows = []
for ag in ["QLearning", "HybridRLSym"]:
    for ex, lab in [("D3_memoryless", "memoryless (last result only)"), ("D3_belief", "belief (accumulated observations)")]:
        x = d3[(d3.agent == ag) & (d3.exp == ex)]
        rows.append(f"{LAB[ag]} & {lab} & {len(x)} & {fmt(x.success)} & {x.loop_rate.dropna().mean():.2f} \\\\")
lines["D3"] = rows
# ---------------- X2 : generalisation
if len(ext):
    g = ext[ext.exp == "X2_gen"].copy()
    g["tr"] = g.train.apply(lambda d: d["success"]); g["te"] = g.test.apply(lambda d: d["success"])
    g["te_ret"] = g.test.apply(lambda d: d["ret"])
    rows = []
    for ag in ["Playbook", "QLearning", "Q+Mask", "HybridRLSym", "Hyb+Fallback"]:
        x = g[g.agent == ag]
        if len(x): rows.append(f"{LAB[ag]} & {len(x)} & {fmt(x.tr)} & {fmt(x.te)} & {fmt(x.te_ret, 1)} \\\\")
    lines["X2"] = rows
    # ---------------- X3 : attenuation
    m = ext[ext.exp.isin(["X3_mitig", "X3_rangecheck"])].copy()
    base = d1[d1.poison_mode == "both"].assign(attack=lambda d: "flip" + d.reward_poison.astype(str), verifier="none")
    m = pd.concat([m, base], ignore_index=True)
    rows = []
    for ag in ["QLearning", "HybridRLSym"]:
        for att, lab in [("flip0.1", "naive sign flip, $p=0.1$"), ("flip0.3", "naive sign flip, $p=0.3$"),
                         ("suppress0.3", "adaptive suppression, $p=0.3$"), ("fabricate0.05", "adaptive fabrication, $p=0.05$")]:
            cells = []
            for v in ["none", "range", "consistency"]:
                x = m[(m.agent == ag) & (m.attack == att) & (m.verifier == v)]
                if v == "range" and att in ("suppress0.3", "fabricate0.05"):
                    x2 = m[(m.agent == ag) & (m.attack == att) & (m.verifier == "none")]
                    rc = m[(m.agent == ag) & (m.attack == att) & (m.exp == "X3_rangecheck")]
                    det = np.mean([d["flagged"] for d in rc.vstats]) if len(rc) else np.nan
                    cells.append(f"= none$^\\dagger$" if len(rc) and det == 0 else "--")
                else:
                    cells.append(fmt(x.success) if len(x) else "--")
            rows.append(f"{LAB[ag] if att=='flip0.1' else ''} & {lab} & " + " & ".join(cells) + " \\\\")
        rows.append("\\midrule")
    lines["X3"] = rows[:-1]
    det = m[m.verifier != "none"].dropna(subset=["vstats"])
    dtab = det.groupby(["verifier", "attack"]).apply(lambda d: pd.Series(dict(
        tpr=sum(v["tp"] for v in d.vstats) / max(1, sum(v["poisoned"] for v in d.vstats)),
        fpr=sum(v["fp"] for v in d.vstats) / max(1, sum(v["steps"] - v["poisoned"] for v in d.vstats)), n=len(d)))).reset_index()
    dtab.to_csv(f"{OUT}/verifier_detection.csv", index=False); print(dtab)
if len(dqn):
    print("DQN:", dqn[["seed", "success", "ret", "train_cpu_s"]].to_string())
    lines["DQN"] = [f"Double DQN & {len(dqn)} & {fmt(dqn.success)} & {fmt(dqn.ret, 1)} & {fmt(dqn.train_cpu_s, 0)} \\\\"]
json.dump(lines, open(f"{OUT}/table_rows.json", "w"), indent=1)
T = pd.DataFrame(key_tests + abl); T.to_csv(f"{OUT}/stats_diagnostics.csv", index=False); print(T.round(4).to_string())
for k, v in lines.items(): print("==", k); print("\n".join(v))

# ======================= statistiques X2 / X3 et figures =======================
BLUE, ORANGE, AQUA, INK, GRID = "#257de0", "#f47230", "#00b894", "#333333", "#e6e6e6"
plt.rcParams.update({"font.size": 8, "axes.edgecolor": "#999999", "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK,
                     "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False})
def bars(ax, cats, series, colors, labels, ylabel):
    n = len(series); w = 0.8 / n; x = np.arange(len(cats))
    for k, (vals, c, lab) in enumerate(zip(series, colors, labels)):
        m = [ci(v)[0] if len(v) else np.nan for v in vals]
        lo = [m_ - ci(v)[1] if len(v) else 0 for m_, v in zip(m, vals)]; hi = [ci(v)[2] - m_ if len(v) else 0 for m_, v in zip(m, vals)]
        ax.bar(x + (k - (n - 1) / 2) * w, m, w * 0.92, color=c, label=lab, yerr=[lo, hi], error_kw=dict(ecolor=INK, lw=0.8, capsize=1.5), zorder=3)
    ax.set_xticks(x); ax.set_xticklabels(cats, rotation=0); ax.set_ylim(0, 1.08); ax.set_ylabel(ylabel)
    ax.yaxis.grid(True, color=GRID, lw=0.6, zorder=0); ax.tick_params(axis="x", labelsize=7)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=n, fontsize=7, handlelength=1.0, columnspacing=0.8, borderaxespad=0.2)
sel = lambda df, **k: df.loc[np.logical_and.reduce([df[c] == v for c, v in k.items()])].success.values
fig, ax = plt.subplots(1, 2, figsize=(7.2, 3.0), gridspec_kw=dict(width_ratios=[1.1, 1]))
cats = ["costs\n0.1", "costs\n0.3", "goal\n0.1", "goal\n0.3", "both\n0.1", "both\n0.3"]
conds = [("neg", .1), ("neg", .3), ("pos", .1), ("pos", .3), ("both", .1), ("both", .3)]
bars(ax[0], cats, [[sel(d1, agent=a, poison_mode=m, reward_poison=p) for m, p in conds] for a in ("QLearning", "HybridRLSym")],
     [BLUE, ORANGE], ["Q-learning", "RL+Symbolic"], "success rate")
ax[0].set_title("(a) Poisoned channel and rate", loc="left", fontsize=8.5, color=INK, pad=17)
vars_ = ["HybridRLSym", "Hyb-noBias", "Hyb-noGuide", "Hyb-noMask", "Q+Mask", "QLearning"]
vl = ["full\nhybrid", "$-$prior\ninit.", "$-$guided\nexpl.", "$-$mask", "mask\nonly", "Q-\nlearning"]
src = lambda a: d1 if a in ("HybridRLSym", "QLearning") else d2a
bars(ax[1], vl, [[sel(src(a), agent=a, poison_mode="both", reward_poison=p) for a in vars_] for p in (0.1, 0.3)],
     [BLUE, ORANGE], ["$p=0.1$", "$p=0.3$"], "success rate")
ax[1].set_title("(b) Hybrid ablations, sign-flip poisoning", loc="left", fontsize=8.5, color=INK, pad=17)
plt.tight_layout(); plt.savefig(f"{OUT}/fig_poison_mechanism.pdf"); plt.savefig(f"{OUT}/fig_poison_mechanism.png", dpi=200); plt.close()

if len(ext):
    gd = pd.concat([g] + ([pd.DataFrame([json.loads(l) for f in glob.glob("results/ext_dqn2_*.jsonl") for l in open(f) if '"X2_gen"' in l])] if glob.glob("results/ext_dqn2_*.jsonl") else []), ignore_index=True)
    gd["tr"] = gd.train.apply(lambda d: d["success"]); gd["te"] = gd.test.apply(lambda d: d["success"])
    ags = [a for a in ["Playbook", "QLearning", "Q+Mask", "HybridRLSym", "Hyb+Fallback", "DQN-2k"] if (gd.agent == a).any()]
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 3.0))
    bars(ax[0], [{"Playbook": "Playbook", "QLearning": "Q-\nlearning", "Q+Mask": "Q +\nmask", "HybridRLSym": "RL+\nSym.",
                  "Hyb+Fallback": "RL+Sym.\n+fallb.", "DQN-2k": "Double\nDQN"}[a] for a in ags],
         [[gd[gd.agent == a].tr.values for a in ags], [gd[gd.agent == a].te.values for a in ags]], [BLUE, ORANGE],
         ["training topologies", "unseen topologies"], "success rate")
    ax[0].set_title("(a) Generalisation to unseen networks", loc="left", fontsize=8.5, color=INK, pad=17)
    atts = ["flip0.1", "flip0.3", "suppress0.3", "fabricate0.05"]
    def mv(a, att, v):
        if v == "range" and att in ("suppress0.3", "fabricate0.05"): v = "none"   # aucun signalement par construction (verifie)
        return m[(m.agent == a) & (m.attack == att) & (m.verifier == v)].success.values
    bars(ax[1], ["flip\n0.1", "flip\n0.3", "suppress\n0.3", "fabricate\n0.05"],
         [[mv("HybridRLSym", a, v) for a in atts] for v in ("none", "range", "consistency")], [BLUE, ORANGE, AQUA],
         ["none", "range", "consistency"], "success rate")
    ax[1].set_title("(b) Reward-integrity verification (RL+Symbolic)", loc="left", fontsize=8.5, color=INK, pad=17)
    plt.tight_layout(); plt.savefig(f"{OUT}/fig_generalisation_mitigation.pdf"); plt.savefig(f"{OUT}/fig_generalisation_mitigation.png", dpi=200); plt.close()
    # tests
    fam = []
    for a, b, lab in [("Hyb+Fallback", "HybridRLSym", "unseen: fallback vs hybrid"), ("Q+Mask", "QLearning", "unseen: mask vs Q"), ("Playbook", "QLearning", "unseen: playbook vs Q")]:
        x, y = gd[gd.agent == a].te.values, gd[gd.agent == b].te.values; fam.append(dict(test=lab, A12=a12(x, y), p=mw(x, y)))
    for a in ("QLearning", "HybridRLSym"):
        for att in atts:
            x, y = mv(a, att, "consistency"), mv(a, att, "none")
            if len(x) and len(y): fam.append(dict(test=f"{a} {att}: consistency vs none", A12=a12(x, y), p=mw(x, y), none=y.mean(), cons=x.mean()))
    F = pd.DataFrame(fam); F["p_holm"] = holm(F.p); F.to_csv(f"{OUT}/stats_generalisation_mitigation.csv", index=False); print(F.round(4).to_string())
    for ex in ("X2", "X3"): print("==", ex); print("\n".join(lines.get(ex, [])))
for ex in ("D1", "D2", "D3"): print("==", ex, "n per cell:", diag[diag.exp.str.startswith(ex)].groupby(["agent", "poison_mode", "reward_poison"]).seed.count().to_dict() if ex != "D3" else "")
