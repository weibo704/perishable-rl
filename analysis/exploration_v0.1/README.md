# Exploration study v0.1: DQN ε-decay length (group E)

Sanjay's study (PR #3, `configs/experiments/exploration.yaml`): DQN on N = 1, κ = 1.0 (`n1_k10`) with ε decaying
from 1.0 to 0.05 over 10, 20, 30 or 60 % of training (`configs/algo/dqn_eps*.yaml`); every other setting fixed at
the tuned DQN values (20 % is the tuned/official setting). DP, (s,S) and horizon-aware (s,S) give reference lines.

23 official runs (commit `e86c188`, clean tree): 4 variants × **5 seeds** (the core fairness rule; PR #3 used 3
seeds on Colab), 500k env steps each, plus DP, ss and ss_h. Same 100 test CRN paths as the core study. Runs live in
`runs_exploration/` (gitignored); regenerate with
`python scripts/analyze.py --runs-root runs_exploration --out results/exploration`.

**Check:** `dqn_eps20` reproduces the official core DQN runs (`A-N1-k1-dqn-s*`) to 1e-13 on every seed, so a
variant trains exactly the base algorithm with its own settings.

## Files
`q1_pct_of_dp.csv` (% of DP, IQM over seeds), `q2_vs_best_heuristic.csv` (paired difference to ss_h),
`q3_efficiency.csv` + `q3_curves_N1.png` (cost, steps to 95 %, learning curves on the tune paths), `summary.csv`,
`runs.csv`, `profit_E.png`, `exploration_official.log`.

## Results
| ε decays over | % of DP, IQM [95 % CI] | vs ss_h (paired, IQM over seeds) | worst seed | steps to 95 % (median) | CPU-h per run |
|---|---|---|---|---|---|
| 10 % | 99.06 [98.10, 99.22] | +2.3 (100.4 %) | 642.1 | 100k | 0.045 |
| 20 % (official) | 98.72 [98.15, 99.10] | +0.1 (100.0 %) | 644.6 | 100k | 0.045 |
| 30 % | 99.04 [98.87, 99.25] | +2.2 (100.3 %) | 650.6 | 125k | 0.044 |
| 60 % | 99.08 [98.70, 99.27] | +2.5 (100.4 %) | 649.1 | 175k | 0.032 |

DP = 658.16, ss_h = 649.63 (98.70 % of DP), ss = 618.99.

Reading:
- **The final policy is insensitive to the ε schedule.** All four CIs overlap and every setting ends within 1.3 %
  of DP; the official 20 % is not the best, but the gap to the others (≈ 0.35 % of DP) is inside the seed spread.
- **Longer exploration delays learning** (100k → 175k steps to 95 % of the final tune profit) but costs nothing at
  the end of a 500k budget. 60 % runs cheaper in CPU (more random actions, fewer network calls).
- **Short exploration has more variance:** the 10 % and 20 % settings have the worst single seeds (642.1, 644.6)
  and dips in the learning curves around 150k steps; 30 % and 60 % are steadier.
- Against horizon-aware (s,S), no setting is clearly better: individual seed CIs include 0 in most runs.

## Caveats
- One cell only (N = 1, κ = 1.0). The variants reuse the n1_k10 tuned DQN values (= the defaults); on n1_k06 the
  tuned DQN differs, so the variants would not be "tuned + one change" there.
- 5 seeds detect differences of about 0.5 % of DP or more; smaller effects would need more seeds.
