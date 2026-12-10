# evopt: modular EV fleet charging optimization

Simulates one day at a shared charging site and schedules every EV's charging power
per time slot. The schedule minimizes energy cost plus optional terms:

- a **demand charge** on the day's peak fleet power,
- a **battery-wear penalty** on energy charged above each EV's safe power `p_safe`: piecewise linear,
  with an uncertain wear rate and a mean-variance (QP) or mean-std (SOCP) risk term,
- an **expected-shortfall penalty** (or chance constraint) for energy a car needs and does not get.

Sessions are known a day ahead and prices are the known TOU tariff (an optional `price_risk` term
for uncertain prices is still available). Two things are uncertain, and the planner knows only
their mean and spread:

- each EV's **energy demand** `R[i] ~ Normal(energy_requested, sd^2)` with `sd = cv * energy_requested`;
- each battery's **wear rate** `w[i]`, in USD per kWh charged above `p_safe`.

The true values are drawn per simulated day (an EV stops charging when full), and the MPC loop
learns both for a car when it plugs in. Results are compared with a First-In-First-Served (FIFS)
baseline and with the hindsight optimum, which knows every demand and wear rate.

![Fleet load per method](docs/fleet_load.png)

## Install

```bash
conda env create -f environment.yml     # Python 3.11, cvxpy (with Clarabel), numpy, pandas, scipy, matplotlib, pytest
conda activate evopt                    # also installs this package in editable mode (pip install -e .)
```

After pulling changes that add dependencies, update the environment with
`conda env update -f environment.yml --prune`.

## Tests

Run everything from the repository root (the folder with `pyproject.toml`), with the `evopt`
environment active:

```bash
pytest                                  # all 33 tests, about 40 s
pytest -q                               # one dot per test
pytest tests/test_model.py              # one file
pytest -k wear                          # tests whose name contains "wear"
pytest -x                               # stop at the first failure
pytest tests/test_model.py::test_current_limit_is_a_hard_constraint   # one test
```

| File | What it checks |
| --- | --- |
| `tests/test_data.py` | price forecast and its Gaussian update, battery columns from the config, FIFS order, the plugged-in figure |
| `tests/test_invariants.py` | every method (day-ahead, MPC, hindsight, FIFS) respects the charger rate, plug-in window, demand cap and site capacity; MPC keeps the power it already delivered |
| `tests/test_model.py` | each objective term does what it claims: demand charge, hard current limit, price risk, Gaussian demand (expected shortfall, quantile mode, hedging), battery wear (penalty, exact-penalty cap, risk aversion, segments), and that the evaluator charges the realized demand and wear |

The tests build a small synthetic case (12 EVs, 30-minute slots) from `configs/base.yaml`, so a
change to that file's defaults can change what they see. On WSL or a machine without a display,
matplotlib may print Qt/Wayland warnings; they are harmless, and `export MPLBACKEND=Agg` silences them.

## Run

```bash
python scripts/run_experiment.py configs/experiments/smoke.yaml          # ~1 min, checks an install end to end
python scripts/run_experiment.py configs/base.yaml                       # ~3 min
python scripts/run_experiment.py configs/experiments/acn_days.yaml       # real ACN days, ~10 min per day (MPC)
python scripts/run_experiment.py configs/experiments/ablation.yaml       # which term does what (ACN day), ~1 min
python scripts/run_experiment.py configs/experiments/risk_frontier.yaml  # kappa sweep: cost vs wear-cost risk, ~3 min
python scripts/run_experiment.py configs/experiments/wear_rate.yaml      # mean wear rate sweep, up to the hard cap, ~1 min
python scripts/run_experiment.py configs/experiments/demand_uncertainty.yaml  # demand sd sweep (cv), ~3 min
python scripts/run_experiment.py configs/experiments/unmet_weight.yaml   # gamma sweep: how hard to penalize unmet energy, ~3 min
python scripts/plot_sessions.py configs/experiments/acn_days.yaml        # cars plugged in only, a few seconds
```

Each run writes `results/<name>/`: `metrics.csv` (one row per variant, scenario, simulated
day and method), `summary.csv` (averages per variant and method, plus the day-to-day spread of
cost), the schedules of one example day, and figures as PDF and PNG. `results/` is not tracked by git.

Most experiments run on real ACN-Data sessions and need the download at
`data/acn/acndata_sessions.json` (not in git; see `configs/acn.yaml`). `smoke.yaml` and
`base.yaml` use synthetic sessions and need no data.

## How it fits together

```
config (YAML)
   |
data/      sessions (synthetic | csv | acn)  +  demand and battery wear models  +  price model
   |
model/     base constraints + the terms listed in the config  ->  cvxpy problem
   |
sim/       day-ahead plan, MPC re-planning, hindsight optimum;  baselines/ FIFS
   |
metrics.py one evaluator scores every schedule under the realized prices, demands and wear rates
   |
viz/       figures from the saved results
```

| Folder | What is in it |
| --- | --- |
| `src/evopt/data/` | `schema.py` (the session table), one file per data source, `demand.py` (Gaussian demand), `battery.py` (safe power, wear model), `prices.py` |
| `src/evopt/model/` | `problem.py` (variables and base constraints), `terms/` (one file per objective term) |
| `src/evopt/baselines/` | `base.py` (interfaces), `fifs.py` |
| `src/evopt/sim/` | `plan.py`, `mpc.py`, `runner.py` |
| `src/evopt/metrics.py` | the shared evaluator |
| `src/evopt/viz/` | style and plotting functions |
| `configs/` | `base.yaml`, `acn.yaml` (shared ACN-Data settings) and one file per experiment |

## The model

Variables: charging power `p[i,t]` (kW) and expected unmet energy `e[i]` (kWh).
Demand of EV `i` is `R[i] ~ Normal(mu[i], sd[i]^2)`; `d[i] = dt * sum_t p[i,t]` is what the plan delivers.
Fleet power is `P[t] = sum_i p[i,t]`; slots last `dt` hours.

Always on (problem (1) of Calafiore et al., ECC 2025, with Gaussian demand):

```
0 <= p[i,t] <= max_rate[i]   while EV i is plugged in, else 0
d[i] <= mu[i] + 3 sd[i]
P[t] <= site capacity
```

Objective terms, each switched on by a line under `model.terms` in the config:

| Term | Cost added | Reference |
| --- | --- | --- |
| `energy_cost` | `dt * sum_t mean_price[t] * P[t]` | Calafiore et al. |
| `unmet_energy` | `gamma * sum_i e[i]`, with `e[i] >= E[(R[i] - d[i])+]` (`mode: expected`, piecewise-linear tangents of the Gaussian expected shortfall) or `e[i] >= mu[i] + z_(1-eps) sd[i] - d[i]` (`mode: quantile`, chance constraint) | Calafiore et al.; B&V 4.4 |
| `demand_charge` | `alpha * s`, with `s >= P[t]` for all t | epigraph form, Boyd & Vandenberghe 4.1.3 |
| `degradation` | `E[w]' D + kappa * Var(w' D)` (`risk: variance`, a QP) or `E[w]' D + kappa * Std(w' D)` (`risk: std`, an SOCP), with `D[i] = dt * sum_t [ (p[i,t] - p_safe[i])+ + sum_k extra_k (p[i,t] - p_safe[i] - above_k)+ ]` in epigraph form | piecewise-linear penalty, B&V 6.1.2; LP with random cost, B&V 4.4.1 |
| `current_limit` | none (constraint `p[i,t] <= p_safe[i]`): the hard version of `degradation`, use one or the other | overcurrent limit |
| `price_risk` | `kappa * dt^2 * P' Sigma P` (variance of the bill) | LP with random cost, B&V 4.4.1 |
| `equal_sharing` | `eps * sum p[i,t]^2` (makes the schedule unique) | Lee et al. (ACN) |

**Demand.** `E[(R - d)+] = sd (phi(z) + z Phi(z))` with `z = (mu - d) / sd` is convex in `d` but
has no closed form in cvxpy, so `e[i]` is kept above 29 of its tangent lines (error under
`0.003 sd`). The plan hedges: at the optimum `P(R[i] > d[i])` is about `c / gamma`, where `c` is the
marginal cost of the last kWh for that car (price, wear, demand charge). With `gamma = 5`, the
Jul 19 day-ahead plan schedules `mu + 1.6 sd` to `mu + 2.1 sd` for most cars, up to the
`mu + 3 sd` cap. `sd = 0` recovers the deterministic problem.

**Battery wear.** Each car's wear rate is a one-factor Gaussian,
`w[i] = wear_mean + wear_shared * z0 + wear_own * z[i]` with `z0, z[i] ~ Normal(0, 1)`: `z0` is
shared by every car (for example one battery chemistry), `z[i]` is the car's own. With
`sd = wear_cv * wear_mean` and correlation `rho = wear_corr` between cars,
`wear_shared = sd sqrt(rho)` and `wear_own = sd sqrt(1 - rho)`, so
`Var(w' D) = (wear_shared' D)^2 + sum_i (wear_own[i] D[i])^2`. `D` is affine in `p` and the
epigraph variables, so the variance form is a convex QP and the std form an SOCP. Steeper segments are optional: `segments: [[above_kw, extra], ...]`
with `above_kw >= 0` and `extra >= 0`, so the penalty stays convex. Two properties to know:

- If `wear_mean >= gamma`, a kWh above `p_safe` costs more than leaving it unmet, and the penalty
  gives the same plan as the hard cap (exact penalty). The `wear_rate` experiment shows this.
- With `risk: variance`, `kappa` is not scale-free: the marginal risk cost of a kWh is about
  `2 kappa wear_shared^2 sum_i D[i]`, so it grows with the fleet's energy above `p_safe`. Once it
  passes `gamma` the planner leaves energy unmet to cut risk. `configs/acn.yaml` uses 20 (ACN days:
  about 25-40 kWh above `p_safe`); the synthetic default is 1. With `risk: std` the marginal cost of
  a kWh is at most `kappa * sd`, whatever the fleet size.
- The planner prices wear on the energy it schedules. With uncertain demand some of that energy is
  never drawn (the car fills up first), so the plan overstates its own wear a little; the evaluator
  charges wear only on the power the cars actually draw.

**MPC.** At each re-plan time the power already delivered is fixed (cut off where a car was full),
every EV that has plugged in reveals its true demand and wear rate (both spreads become 0), the
price forecast is updated if prices are uncertain, and the same problem is solved for the remaining
slots. A peak that has already happened stays in the demand charge.

**Evaluation.** Each simulated day draws every EV's true demand and wear rate. A car stops
charging once it has its true demand, and every schedule is then scored on the electricity bill (`total_cost_usd`), the wear cost
at the true wear rates (`wear_cost_usd`) and their sum (`total_with_wear_usd`). Unmet energy is
reported on its own (`unmet_kwh`, `demand_met_pct`), so compare costs at equal demand met.

## Adding or removing a module

Removing a term, baseline or method is deleting its line in the YAML config.
Adding one is a single new file; it is picked up automatically.

A new objective term, `src/evopt/model/terms/my_term.py`:

```python
import cvxpy as cp
from evopt.model.terms.base import Term
from evopt.registry import TERMS

@TERMS.register("ramp_limit")
class RampLimit(Term):
    def __init__(self, max_step_kw=100):
        self.max_step_kw = max_step_kw

    def build(self, ctx):    # ctx.p, ctx.p_future, ctx.e, ctx.delivered, ctx.fleet_kw, ctx.sessions, ctx.site, ctx.prices
        steps = cp.diff(ctx.fleet_kw)
        return [cp.abs(steps) <= self.max_step_kw], 0      # (constraints, cost)
```

then `ramp_limit: {max_step_kw: 80}` under `model.terms`.

A new baseline, `src/evopt/baselines/edf.py`, then `baselines: [fifs, edf]`:

```python
from evopt.baselines.base import PriorityGreedy
from evopt.registry import BASELINES

@BASELINES.register("edf")
class EDF(PriorityGreedy):
    def priority(self, ev, t, remaining_kwh):
        return ev.departure
```

A new data source: a class with `load(site, rng)` that returns the session table
described in `data/schema.py`, decorated with `@SOURCES.register("name")`.

## Parameters: sourced vs assumed

| Parameter | Default | Status |
| --- | --- | --- |
| Slot length, horizon | 5 min, 24 h | Sourced (Calafiore et al.) |
| Sessions per day, arrival, dwell, request | 100, Beta(5.52, 12), Normal(6 h, 1 h), Uniform share of the maximum | Sourced (Calafiore et al.) |
| EV max rate | 22 kW (synthetic), 6.6 kW (ACN) | Synthetic: sourced (Calafiore et al.); ACN: assumed |
| Site capacity | 200 kW | Assumed: relaxed from the ACN paper's 150 kVA transformer (Calafiore et al. use 1.13 MW) |
| Demand charge | 15.51 USD/kW/month (SCE TOU EV-4, 2017) | Sourced (Lee et al.); prorating by 30 days is assumed |
| Prices | SCE TOU EV-4 tariff, known in advance (`prices.params.volatility: 0`) | Sourced (Lee et al.); `volatility > 0` adds placeholder AR(1) lognormal noise, or use real prices (`prices.source: csv`) |
| Gaussian price model | only used if `prices.params.volatility > 0` | Assumed |
| Demand uncertainty `data.demand.cv` (sd / mean request) | 0.2 | Assumed, sweep it (`demand_uncertainty` experiment) |
| `gamma` (expected unmet energy) | 5 USD/kWh | Assumed, sweep it (`unmet_weight` experiment) |
| `kappa` (price-risk term, off by default) | 0.01 per USD | Assumed |
| Safe power `data.battery.p_safe_kw` | 5 kW | Assumed |
| Mean wear rate `data.battery.wear_usd_per_kwh` | 0.05 USD per kWh above `p_safe` | Assumed, sweep it (`wear_rate` experiment) |
| Wear-rate spread `wear_cv` (sd / mean) and correlation between cars `wear_corr` | 0.3, 0.5 | Assumed |
| `kappa` (wear-cost risk, `risk: variance`) | 1 per USD (synthetic), 20 per USD (ACN) | Assumed, sweep it (`risk_frontier` experiment) |
| `eps` (equal sharing) | 1e-7 | Assumed |
| MPC re-plan interval | 60 min | Assumed |


## References

- G. C. Calafiore et al., "Robust Power Scheduling for Smart Charging of Electric Vehicles", ECC 2025.
- Z. J. Lee et al., "Adaptive Charging Networks: A Framework for Smart Electric Vehicle Charging", arXiv:2012.02636.
- S. Boyd and L. Vandenberghe, *Convex Optimization*, Cambridge University Press, 2004.
