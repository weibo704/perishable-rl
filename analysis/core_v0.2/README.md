# Core experiment results v0.2 (adds the horizon-aware baselines)

**Supersedes [core_v0.1](../core_v0.1/README.md)**, whose "+5 % over the best heuristic" compared RL with heuristics
that keep ordering in the last τ days (orders that never arrive). v0.2 adds Sanjay's horizon-aware (s,S) and
newsvendor (`ss_h`, `newsvendor_h`, PR #2), and Q2 now compares each RL run with the best of all four heuristics.

136 official runs: the 124 core runs of v0.1 (commit `ed56d2c`, tag `v0.1-frozen-env`) plus 12 horizon-aware
baseline runs (commit `41e15cb`; the env, DP, RL code and every existing run_key are unchanged, so nothing was
retrained). Sanjay's independent 26 baseline runs (commit `1d87f27`) have the same run_keys and identical profits on
all 2,600 path rows. Regenerate with `python scripts/analyze.py`. Profits are on the 100 shared **test** CRN paths;
IQM over 5 seeds, 95 % percentile bootstrap CIs.

## Files
Same layout as v0.1: `q1_pct_of_dp.csv`, `q2_vs_best_heuristic.csv/.png`, `q3_efficiency.csv`,
`q3_curves_N{1,2,5}.png`, `summary.csv`, `profit_{A,B}.png`, `runs.csv`; `core_official_h.log` is the runner log of
the 12 new runs. Tuning trials and the logs of the first 124 runs are in v0.1.

## Results
**Horizon-aware baselines.** Skipping orders that cannot arrive raises (s,S) and newsvendor by 4.9–5.3 % in every
cell with the same sales and fill rate (pure saved order cost). `ss_h` is the best heuristic in every cell.

**Q1, N = 1, % of DP** (κ = 0.6 / 1.0): SAC 99.9 / 99.5, PPO 99.9 / 99.1, MaskablePPO 99.8 / 99.0, DQN 99.9 / 98.7,
**ss_h 99.9 / 98.7**, newsvendor_h 99.9 / 89.3, A2C = ss 95.2 / 94.0, newsvendor 95.2 / 85.3.

**Q2, % of ss_h** (paired per path; κ = 0.6 / 1.0). In brackets: seeds (of 5) whose CI is above 0 / below 0.

| N | SAC | PPO | A2C |
|---|---|---|---|
| 1 | 100.0 [0/0] / **100.8 [5/0]** | 100.0 [2/0] / 100.4 [2/0] | 95.3 [0/5] / 95.3 [0/5] |
| 2 | 100.0 [0/0] / **100.6 [5/0]** | 99.5 [0/5] / 97.8 [0/5] | 94.7 [0/5] / 93.0 [0/5] |
| 5 | 99.8 [0/3] / 99.8 [0/3] | 98.7 [0/5] / 97.7 [0/5] | 93.7 [0/5] / 91.5 [0/5] |

N = 1 also has DQN 100.0 / 100.0 and MaskablePPO 99.9 / 100.3 (no seed clearly ahead at κ = 0.6).

Reading: once the heuristic knows the horizon, RL is at par, not ahead. SAC is the only algorithm that matches or
beats the best heuristic everywhere it can: clearly ahead at κ = 1.0 for N = 1, 2 (+0.6–0.8 %, all 5 seeds), tied
at κ = 0.6, 0.2 % behind at N = 5. PPO falls 0.5–2.3 % behind from N = 2 on; A2C is 5–9 % behind.

**Q3, cost:** unchanged from v0.1 (SAC 0.26–0.39 CPU-h per run, PPO 0.02–0.05, A2C 0.02).

## Caveats for the report
- The v0.1 caveats still hold: A2C collapses to one fixed policy (= ss at N = 1); κ = 0.6, N = 1 is easy; DQN
  relies on the env's clipping; use `cpu_hours`, not wall time.
- `ss_h` and `newsvendor_h` get one piece of hand-written knowledge (the last τ days); RL had to learn it, which it
  did (RL at N = 1 is as close to DP as ss_h).
