# MH6832 Assignment 1 — Portfolio optimization in a binomial market

Three methods (value iteration, policy iteration, first-visit Monte Carlo control) maximise
expected discounted CARA utility in one finite MDP. The MDP is defined once in `market.ipynb`,
which each task notebook loads with `%run market.ipynb`, so every task uses the same market,
grid and portfolios.

## Files

| File | Content |
|---|---|
| `market.ipynb` | Shared MDP with the reason for every design choice: market parameters, wealth grid, portfolio menu, projection Φ_G, exact rewards and transitions (all 2^10 return outcomes), exact policy evaluation, and assertions for the brief's requirements. Defines only; prints nothing |
| `task1_value_iteration.ipynb` | **Task 1.** Section 0 prints the market and checks the brief's requirements; Section 1 runs value iteration → **Figure 1** |
| `task2_policy_iteration.ipynb` | **Task 2.** Policy iteration → **Figure 2**, **Table 1**, comparison with Task 1 |
| `task3_monte_carlo.ipynb` | **Task 3.** Exploring starts and two ε-greedy runs → **Figure 3**, **Table 2** |
| `report/` | Two-page report `report.tex` and every output image: `value_iteration.png` (Fig. 1), `policy_iteration.png` (Fig. 2), `exploration_sensitivity.png` (Fig. 3), `table1.png`, `table2.png` |
| `requirements.txt` | Python packages |

The notebooks are saved with their outputs, so results can be read without running them.

## Setup (once, shared by all three tasks)

- Python ≥ 3.10 (tested with Python 3.14.7)
- Packages in `requirements.txt`: numpy, matplotlib, Jupyter (tested with numpy 2.5.2,
  matplotlib 3.11.1, notebook 7.6.3, nbconvert 7.17.1)

```bash
git clone https://github.com/<user>/<repository>.git
cd <repository>
python -m pip install -r requirements.txt
```

(On Windows, use `py` instead of `python` if `python` is not found.)

Run every command below from the repository root: each task notebook loads `market.ipynb`
from the same folder with `%run market.ipynb`. The tasks are independent and can be run in any
order; each recomputes whatever it needs (Task 2 reruns value iteration for its comparison,
Task 3 reruns policy iteration for v*). Each command executes the notebook and saves the
outputs in it and the figures in `report/`.

Interactive alternative for any task: run `python -m jupyter notebook`, open the notebook and
choose *Run → Run All Cells*.

## Task 1 — Value iteration

**What it does.** Section 0 prints the market, the portfolio menu and the brief's checks.
Section 1 runs value iteration from v0 = 0 with exact expectations over all 2^10 return
outcomes, stops when max_x |v_{k+1}(x) − v_k(x)| < η = 1e-8, prints the greedy policy at every
wealth level and plots v_k(x0) against the sweep k (Figure 1).

**Dependencies.** `market.ipynb` in the same folder; numpy, matplotlib, Jupyter.

**Command** (~2 s):

```bash
python -m jupyter nbconvert --to notebook --execute --inplace task1_value_iteration.ipynb
```

**Output.** `report/value_iteration.png` (Figure 1). Expected: 348 sweeps;
v(x0) = 12.574018; greedy portfolio at x0 = Growth.

## Task 2 — Policy iteration

**What it does.** Starts from Defensive at every wealth level, evaluates each policy exactly by
solving (I − γP_π)v = r_π, improves greedily (keeping the current portfolio on ties within
1e-10) until the policy is stable, plots v_{π_j}(x0) against the round j (Figure 2), builds
Table 1 (choices at wealth 75, 95, 115, 135) and compares the result with value iteration.

**Dependencies.** `market.ipynb` in the same folder; numpy, matplotlib, Jupyter.

**Command** (~2 s):

```bash
python -m jupyter nbconvert --to notebook --execute --inplace task2_policy_iteration.ipynb
```

**Output.** `report/policy_iteration.png` (Figure 2), `report/table1.png` (Table 1). Expected:
v_π(x0) = 12.11613 → 12.56785 → 12.57294 → 12.57402; max |v_VI − v_PI| = 1.81e-07; the
VI and PI policies agree at all 70 wealth levels.

## Task 3 — First-visit Monte Carlo control

**What it does.** Recomputes v* by policy iteration, then trains three first-visit MC control
runs for 100,000 episodes each: exploring starts (seed 1), ε-greedy with ε = 0.05 (seed 2)
and ε = 0.2 (seed 3). At n = 100, 1,000, 10,000, 30,000, 100,000 episodes the current policy is
evaluated exactly and its optimality gap v*(x0) − v_{π_n}(x0) is plotted (Figure 3). Finally the
exploring-starts greedy policy and the ε = 0.05 policy are each simulated for 20,000 fresh
episodes from x0 (seed 2026) to build Table 2.

**Dependencies.** `market.ipynb` in the same folder; numpy, matplotlib, Jupyter. The
`--ExecutePreprocessor.timeout=-1` flag is required because the notebook runs longer than
nbconvert's default cell timeout.

**Command** (~5 min):

```bash
python -m jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 task3_monte_carlo.ipynb
```

**Output.** `report/exploration_sensitivity.png` (Figure 3), `report/table2.png` (Table 2).
Expected: final gaps 0.0891 (exploring starts), 0.0702 (ε = 0.05), 0.1101 (ε = 0.2);
Table 2 fraction Low / fraction High / mean τ: exploring starts 0.9259 / 0.0741 / 351.39,
ε = 0.05 0.8851 / 0.1149 / 349.44.

All random numbers come from `numpy.random.default_rng(seed)` with fixed seeds, so Task 3
reproduces the same numbers with the same numpy version.

## Design choices

All values below are set in `market.ipynb` (market, grid, menu) and at the top of each task notebook (algorithm settings).

### Market

| Stock | p (up prob.) | r⁺ | r⁻ | E[Z] | sd(Z) |
|---|---|---|---|---|---|
| S1 | 0.52 | +2.0% | −1.5% | +0.32% | 1.75% |
| S2 | 0.55 | +3.0% | −2.5% | +0.53% | 2.74% |
| S3 | 0.48 | +4.5% | −3.0% | +0.60% | 3.75% |
| S4 | 0.60 | +2.5% | −3.0% | +0.30% | 2.69% |
| S5 | 0.45 | +6.0% | −4.0% | +0.50% | 4.97% |
| S6 | 0.58 | +4.0% | −4.5% | +0.43% | 4.20% |
| S7 | 0.50 | +7.0% | −5.5% | +0.75% | 6.25% |
| S8 | 0.62 | +3.5% | −5.0% | +0.27% | 4.13% |
| S9 | 0.42 | +9.0% | −5.5% | +0.59% | 7.16% |
| S10 | 0.56 | +5.0% | −4.8% | +0.69% | 4.86% |

d = 10 stocks with pairwise distinct up probabilities, chosen by hand near 0.5. A low up
probability is paired with a large up move, so every stock has a small positive mean but the
risk profiles differ widely. Returns are independent across stocks and weeks.

### Wealth grid and preferences

| Parameter | Value | Reason |
|---|---|---|
| L, x0, H | 70, 100, 140 | Exit after a 30% loss (Low) or a 40% gain (High) |
| Grid G | whole dollars {70, 71, …, 139}, m = 70 | g0 = L, all points < H, x0 ∈ G |
| α (CARA) | 0.01 | U(70) = 0.50, U(139) = 0.75: utility still curved on [L, H] |
| γ (weekly discount) | 0.95 | Effective horizon ≈ 20 weeks |

### Portfolio menu D (dollars per stock)

| Portfolio | Holdings | Cost b(a) | E[a·Z] | sd(a·Z) | Role |
|---|---|---|---|---|---|
| Defensive | S1 $30, S4 $30 | 60 | 0.19 | 0.96 | Two lowest-volatility stocks; affordable at every wealth level |
| Income | S2 $40, S6 $40 | 80 | 0.38 | 2.00 | Stocks with high up probability, medium risk |
| Balanced | $10 in each stock | 100 | 0.50 | 1.43 | Fully diversified |
| Growth | S7 $50, S10 $50 | 100 | 0.72 | 3.96 | Two highest-mean stocks |
| Aggressive | S9 $100 | 100 | 0.59 | 7.16 | Single most volatile stock |
| Satellite | S3, S5, S9 $20 each | 60 | 0.34 | 1.90 | Small bet on high-upside stocks; affordable at every wealth level |
| Growth+ | S7 $60, S10 $60 | 120 | 0.86 | 4.75 | Feasible only when x ≥ 120 |
| Max | S3, S7, S9 $45 each | 135 | 0.87 | 4.60 | Feasible only when x ≥ 135 |

Checks required by the brief (asserted in `market.ipynb` and printed in Section 0 of the Task 1 notebook):

- min b(a) = 60 ≤ L, so every grid point has a feasible portfolio.
- Non-trivial menu: at x0, Growth has a higher mean and a higher variance than Defensive.
- High is reachable: holding Aggressive, five up-weeks of S9 give 100 → 109 → 118 → 127 → 136 → 145 ≥ H.
- τ < ∞ a.s.: every portfolio loses money in the all-down week, so m consecutive all-down weeks force exit at Low.

### Algorithm settings

| Task | Setting | Value |
|---|---|---|
| 1 | Initial values | v0 = 0; terminal values 0 |
| 1 | Stopping tolerance η | 1e-8 on max_x \|v_{k+1}(x) − v_k(x)\| |
| 2 | Initial policy | Defensive at every wealth level |
| 2 | Policy evaluation | exact linear solve (I − γP_π)v = r_π |
| 2 | Tie rule | keep the current portfolio if within 1e-10 of the maximum |
| 2 | Table 1 wealth levels | 75, 95, 115, 135 |
| 3 | Runs and seeds | exploring starts (seed 1), ε = 0.05 (seed 2), ε = 0.2 (seed 3) |
| 3 | Initial policy and values | Defensive everywhere, q̂0 = 0, for all runs |
| 3 | Tie rule | lowest menu index among the maximisers of q̂ |
| 3 | Exploring-start distribution | uniform over all 345 feasible (x, a) pairs |
| 3 | ε-greedy start | X0 = x0 = 100 |
| 3 | Training budget | 100,000 episodes per run, each simulated to exit |
| 3 | Checkpoints | n = 100, 1,000, 10,000, 30,000, 100,000 |
| 3 | Table 2 | 20,000 fresh episodes from x0 per policy (seed 2026); ES greedy policy and ε = 0.05 policy |
