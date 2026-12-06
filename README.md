# Agentic AI for Cybersecurity — robustness experiments

Code, raw results and analysis scripts for the article

> M. Selmi, N. Rjaibi, I. R. Farah. **Agentic AI for Cybersecurity: A Survey and Experimental Study of Autonomy and Adversarial Robustness.** Submitted to *Computer Science Review* (Elsevier).

The repository reproduces every number, table and figure of the experimental study (Section 8 and Appendix A of the article) and the comparative study of published systems and benchmarks (Section 7). All raw run logs are included, so the analysis can be re-run in minutes without re-training any agent.

## What is studied

Reactive, learning (tabular Q-learning, Double DQN), planning and hybrid (RL + symbolic guidance) agents are evaluated as carriers of cross-cutting robustness mechanisms:

| Hypothesis | Question | Environment |
|---|---|---|
| H1 | Do learning and planning agents outperform reactive ones as networks grow? | NASim (tiny → huge) |
| H2 | Does a symbolic prior improve sample efficiency and safety? (ablations) | NASim small |
| H3 | Does each added capability bring a fragility? (execution noise, reward poisoning, partial observability, dose–response of guided exploration, attack budget) | NASim small |
| H4 | Do policies generalize to unseen networks, and does a reactive fallback help? | NASim generated networks |
| H5 | Does reward verification help, and when does telemetry forgery defeat it? | NASim small |
| H6 | How exposed are agents to a honeypot during training and deployment? | NASim small-honeypot |
| H7 | Do the findings transfer to the defensive role? | CybORG CAGE Challenge 2 |

## Repository layout

```
agents_env.py            environment wrapper (noise, poisoning, verifiers, telemetry, honeypot) and all agents
nasim_import.py          imports NASim with a tkinter stub (headless machines)
run_*.py, prof_huge.py   experiment runners (resumable; each writes one results/*.jsonl file)
cage_exp.py              CybORG CAGE-2 defenders (H7)
analyze*.py              statistics (bootstrap CIs, Vargha–Delaney A12, Mann–Whitney + Holm), tables, figures
fig_learning_curves.py   learning-curve figure of the article
smoke.py                 quick functional test
results/                 raw results of every run used in the article (JSON lines)
outputs/                 generated tables (.csv/.tex/.json) and figures (.pdf/.png)
comparative/             data and script of the comparative study (Section 7): systems_benchmarks.csv, Fig. coverage
figures/manuscript/      scripts of the taxonomy and architecture figures
```

## Installation

Tested with Python 3.13 on Linux, CPU only.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

For the defensive experiment (H7) only, CybORG is also needed:

```bash
git clone https://github.com/cage-challenge/cage-challenge-2 third_party/cage-challenge-2
git -C third_party/cage-challenge-2 checkout 26ce1c1253fa9e2e73f25e6a7f2da32860c11257
# or point to an existing copy:  export CYBORG_PATH=/path/to/cage-challenge-2/CybORG
```

## Quick start

```bash
python smoke.py small 60 100        # runs every offensive agent once on the small scenario (about 1 min)
```

## Reproducing the analysis (minutes, uses the included results)

```bash
python analyze.py                  # nominal comparison (Table: nominal performance)
python analyze_ext.py              # poisoning by channel, ablations, generalization, verification, statistics
python analyze_v3.py               # dose–response of guided exploration, attack budget, Double DQN
python analyze_v4.py               # telemetry forgery, honeypot, huge network, CybORG CAGE-2
python fig_learning_curves.py      # learning curves
cd comparative && python build_comparative.py    # comparative study tables and coverage figure
```

Outputs are written to `outputs/` (and `comparative/`).

## Re-running the experiments (hours, CPU)

Runners are deterministic given the seed and resumable: they skip any key already present in their output file, so a run can be interrupted and restarted. To regenerate a result file from scratch, delete it first. Several runners take a shard index so that two processes can run in parallel.

| Article | Runner | Output |
|---|---|---|
| H1 nominal (tiny, small, medium); H3 noise, poisoning, partial observability | `python run_all.py` | `results/runs.jsonl` |
| H1 large network | `python run_large.py 0` and `1`; `python run_large_e5.py 0` and `1` | `results/runs_large_*.jsonl` |
| H2 ablations; H3 poisoning by channel; partial observability | `python run_diag.py`, `run_power.py`, `run_belief.py` | `results/diag.jsonl` |
| H4 generalization; H5 reward verification | `python run_ext.py 0 2 main` and `python run_ext.py 1 2 main` | `results/ext_main_*.jsonl` |
| Double DQN (nominal) | `python run_ext.py 0 1 dqn` | `results/ext_dqn_0.jsonl` |
| Double DQN (poisoning, generalization) | `python run_dqn2.py 0` and `1`; `run_dqn2_tail.py 0` and `1` | `results/ext_dqn2_*.jsonl` |
| H3 dose–response of guided exploration; attack budget | `python run_mech.py 0 2` and `python run_mech.py 1 2` | `results/mech_*.jsonl` |
| H5 telemetry forgery; H6 honeypot; H1 huge network | `python run_v4.py 0 2` and `1 2`; `python run_hp.py`; `python run_huge_pb.py` | `results/v4_*.jsonl`, `v4hp.jsonl`, `v4_pb.jsonl` |
| H1 computational cost | `python prof_huge.py` | `results/prof_huge.json` |
| H7 CybORG CAGE-2 | `python cage_exp.py 0 2` and `python cage_exp.py 1 2` | `results/cage_*.jsonl` |

## Notes

- NASim stores some index tables at class level, so all topologies used in one process must share their shape; `agents_env.Env` asserts this.
- Scenarios ending in `-gen` use NASim's generator with generation seed 0.
- Evaluation counters for the honeypot experiment are reset before the final evaluation (`run_hp.py`), so that touches and compromises at deployment are not mixed with those of the learning-curve evaluations.
- Comments in some scripts are in French.

## License

Code: MIT License (see `LICENSE`). NASim and CybORG are third-party software under their own licenses and are not redistributed here.

## Citation

See `CITATION.cff`. Until publication, please cite the article as a manuscript under review.
