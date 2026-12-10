"""The terms can be added and removed, and each one does what it claims."""
import numpy as np
import pandas as pd
import pytest
from scipy.stats import norm

from evopt.data.battery import add_battery, energy_above_safe, known_wear, sample_wear
from evopt.data.demand import deliver, demand_cap, known_demand, sample_demand
from evopt.data.prices import PriceModel, known, synthetic_price_days
from evopt.metrics import evaluate
from evopt.model import make_terms, solve
from evopt.model.terms.degradation import Degradation
from evopt.model.terms.unmet_energy import expected_shortfall
from evopt.sim.plan import day_ahead

BASE = {"energy_cost": {}, "unmet_energy": {"gamma": 1.0}}


def _run(case, extra):
    sessions, site, model, test, _ = case
    schedule = solve(sessions, site, model.forecast(), make_terms({**BASE, **extra}))
    return evaluate(schedule, sessions, site, model.to_slots(test[0]))


def _delivered(plan, site):
    return site.dt * plan.sum(axis=1)


def _reachable(sessions, site):
    """Most energy each EV can physically receive: max_rate over its plug-in window."""
    return (sessions["max_rate"] * (sessions["departure"] - sessions["arrival"]) * site.dt).to_numpy()


# ---- general terms ----

def test_demand_charge_lowers_the_peak(case):
    assert _run(case, {"demand_charge": {}})["peak_kw"] < _run(case, {})["peak_kw"] - 1


def test_current_limit_is_a_hard_constraint(case):
    sessions, site, model, _, _ = case
    free = solve(sessions, site, model.forecast(), make_terms(BASE))
    capped = solve(sessions, site, model.forecast(), make_terms({**BASE, "current_limit": {}}))
    limit = sessions["p_safe"].to_numpy()[:, None]
    assert (free > limit + 1e-6).any()            # the limit matters in this case
    assert (capped <= limit + 1e-6).all()


def test_price_risk_lowers_bill_variance(case):
    # prices are known by default now, so give this term a volatile price history
    sessions, site, _, _, _ = case
    days = synthetic_price_days(np.random.default_rng(0), volatility=0.25)
    forecast = PriceModel(days, site.n_slots // days.shape[1]).forecast()

    def bill_variance(kappa):
        p = solve(sessions, site, forecast, make_terms({**BASE, "price_risk": {"kappa": kappa}}))
        return ((forecast.factor.T @ (site.dt * p.sum(axis=0))) ** 2).sum()

    assert bill_variance(1.0) < bill_variance(0.0)


def test_known_prices_have_no_risk_term(case):
    sessions, site, model, test, _ = case
    prices = known(model.to_slots(test[0]))
    with_risk = solve(sessions, site, prices, make_terms({**BASE, "price_risk": {"kappa": 1.0}}))
    without = solve(sessions, site, prices, make_terms(BASE))
    assert abs(with_risk.sum() - without.sum()) < 1e-3


def test_everything_is_delivered_when_capacity_allows(case):
    # with uncertain demand the plan hedges: at least the mean request, at most mu + 3 sd,
    # except where the charger rate and plug-in window make that much unreachable. Risk-neutral
    # on wear: a risk-averse planner may give up energy (see test_variance_risk_grows_with_the_fleet).
    sessions, site, model, _, _ = case
    terms = make_terms({"energy_cost": {}, "unmet_energy": {"gamma": 5.0}, "demand_charge": {},
                        "degradation": {"kappa": 0.0}, "equal_sharing": {"eps": 1e-7}})
    plan = day_ahead(sessions, site, model, terms)
    delivered = _delivered(plan, site)
    mean = sessions["energy_requested"].to_numpy()
    assert (delivered >= np.minimum(mean, _reachable(sessions, site)) - 1e-2).all()
    assert (delivered <= demand_cap(sessions) + 1e-2).all()


# ---- Gaussian demand ----

def test_sessions_carry_a_demand_sd(case):
    sessions = case[0]
    assert np.allclose(sessions["energy_sd"], 0.2 * sessions["energy_requested"])


def test_zero_sd_recovers_the_deterministic_problem(case):
    sessions, site, model, _, _ = case
    sure = known_demand(sessions)
    plan = solve(sure, site, model.forecast(), make_terms(BASE))
    assert np.allclose(_delivered(plan, site), np.minimum(sessions["energy_requested"], _reachable(sessions, site)),
                       atol=1e-2)


def test_expected_shortfall_matches_monte_carlo():
    rng = np.random.default_rng(0)
    mu, sd, d = 20.0, 5.0, np.array([12.0, 20.0, 27.0])
    draws = rng.normal(mu, sd, 400_000)
    mc = np.array([np.maximum(draws - x, 0).mean() for x in d])
    assert np.allclose(expected_shortfall(d, mu, sd), mc, atol=0.03)


def test_more_demand_uncertainty_means_planning_more_energy(case):
    sessions, site, model, _, _ = case
    low = solve(sessions.assign(energy_sd=0.05 * sessions["energy_requested"]), site, model.forecast(), make_terms(BASE))
    high = solve(sessions.assign(energy_sd=0.40 * sessions["energy_requested"]), site, model.forecast(), make_terms(BASE))
    assert high.sum() > low.sum()


def test_a_larger_unmet_penalty_hedges_more(case):
    # at the optimum P(R > d) is about (marginal cost) / gamma, so a larger gamma plans more
    sessions, site, model, _, _ = case

    def planned(gamma):
        plan = solve(sessions, site, model.forecast(), make_terms({"energy_cost": {}, "unmet_energy": {"gamma": gamma}}))
        return _delivered(plan, site).sum()

    assert planned(1.0) < planned(5.0) - 1 < planned(20.0) - 1


def test_quantile_mode_plans_the_gaussian_quantile(case):
    sessions, site, model, _, _ = case
    terms = make_terms({"energy_cost": {}, "unmet_energy": {"gamma": 5.0, "mode": "quantile", "eps": 0.05}})
    plan = solve(sessions, site, model.forecast(), terms)
    target = sessions["energy_requested"] + norm.ppf(0.95) * sessions["energy_sd"]
    cap = demand_cap(sessions)
    assert (_delivered(plan, site) <= cap + 1e-6).all()
    assert np.allclose(_delivered(plan, site), np.minimum(np.minimum(target, cap), _reachable(sessions, site)), atol=1e-2)


def test_ev_stops_charging_when_full():
    schedule = np.array([[10.0, 10.0, 10.0, 10.0]])
    out = deliver(schedule, 1.0, np.array([25.0]))
    assert np.allclose(out, [[10.0, 10.0, 5.0, 0.0]])


def test_evaluation_uses_the_realized_demand(case):
    sessions, site, model, test, terms = case
    plan = solve(sessions, site, model.forecast(), terms)
    prices = model.to_slots(test[0])
    mean = sessions["energy_requested"].to_numpy()
    short = evaluate(plan, sessions, site, prices, realized_demand=np.minimum(0.5 * mean, _reachable(sessions, site)))
    long = evaluate(plan, sessions, site, prices, realized_demand=2.0 * mean)
    assert short["unmet_kwh"] < 1e-6 < long["unmet_kwh"]
    assert short["energy_cost_usd"] < long["energy_cost_usd"]


def test_sample_demand_is_gaussian_with_the_stated_moments(case):
    sessions = case[0].iloc[[0]].assign(energy_requested=40.0, energy_sd=4.0)
    draws = np.array([sample_demand(sessions, np.random.default_rng(s))[0] for s in range(4000)])
    assert abs(draws.mean() - 40) < 0.4 and abs(draws.std() - 4) < 0.3


# ---- battery wear ----

def _wear_variance(plan, sessions, site):
    """Variance of the wear cost w @ D under the one-factor model, for a fixed plan."""
    D = energy_above_safe(plan, sessions, site.dt)
    shared, own = sessions["wear_shared"].to_numpy(), sessions["wear_own"].to_numpy()
    return (shared @ D) ** 2 + ((own * D) ** 2).sum()


def test_wear_penalty_moves_charging_below_safe_power(case):
    free = _run(case, {})
    penalized = _run(case, {"degradation": {"kappa": 0.0}})
    assert free["kwh_above_safe"] > 1                              # the penalty matters in this case
    assert penalized["kwh_above_safe"] < free["kwh_above_safe"] - 1
    assert penalized["unmet_kwh"] <= free["unmet_kwh"] + 1e-2       # wear < gamma: still delivers


def test_wear_rate_above_gamma_acts_like_the_hard_cap(case):
    # exact penalty: once a kWh above p_safe costs more than leaving it unmet, the planner never
    # charges above p_safe, and the penalty reproduces the hard cap
    sessions, site, model, _, _ = case
    steep = sessions.assign(wear_mean=5.0, wear_shared=0.0, wear_own=0.0)
    soft = solve(steep, site, model.forecast(), make_terms({**BASE, "degradation": {}}))
    hard = solve(steep, site, model.forecast(), make_terms({**BASE, "current_limit": {}}))
    assert energy_above_safe(soft, steep, site.dt).sum() < 1e-3
    assert abs(_delivered(soft, site).sum() - _delivered(hard, site).sum()) < 1e-2


@pytest.mark.parametrize("risk", ["variance", "std"])
def test_risk_aversion_lowers_wear_cost_variance(case, risk):
    sessions, site, model, _, _ = case
    noisy = sessions.assign(wear_shared=0.03, wear_own=0.03)      # wear rate 0.05 +/- 0.042

    def plan(kappa):
        terms = make_terms({**BASE, "degradation": {"kappa": kappa, "risk": risk}})
        return solve(noisy, site, model.forecast(), terms)

    neutral, averse = plan(0.0), plan(200.0 if risk == "variance" else 10.0)
    assert _wear_variance(averse, noisy, site) < 0.95 * _wear_variance(neutral, noisy, site)


def test_variance_risk_grows_with_the_fleet(case):
    # kappa * Var(w @ D) is quadratic in D, so its marginal cost per kWh grows with the fleet's
    # total energy above p_safe; kappa * Std(w @ D) is homogeneous, its marginal cost is at most
    # kappa * sd(w_i). Same kappa, same case: the variance form gives up energy, the std form does not.
    sessions, site, model, _, _ = case
    sessions = known_demand(sessions)            # isolate the wear risk from demand uncertainty

    def unmet(risk):
        terms = make_terms({**BASE, "demand_charge": {}, "degradation": {"kappa": 20.0, "risk": risk}})
        plan = solve(sessions, site, model.forecast(), terms)
        return np.clip(sessions["energy_requested"].to_numpy() - _delivered(plan, site), 0, None).sum()

    assert unmet("std") < 1e-2 < 10 < unmet("variance")


def test_known_wear_needs_no_risk_term(case):
    sessions, site, model, _, _ = case
    sure = known_wear(sessions)
    neutral = solve(sure, site, model.forecast(), make_terms({**BASE, "degradation": {"kappa": 0.0}}))
    averse = solve(sure, site, model.forecast(), make_terms({**BASE, "degradation": {"kappa": 200.0}}))
    assert np.allclose(energy_above_safe(neutral, sure, site.dt).sum(),
                       energy_above_safe(averse, sure, site.dt).sum(), atol=1e-2)


def test_steeper_segment_discourages_charging_far_above_safe_power(case):
    sessions, site, model, _, _ = case

    def far_above(plan):     # kWh charged more than 2 kW above p_safe
        return site.dt * np.clip(plan - sessions["p_safe"].to_numpy()[:, None] - 2.0, 0, None).sum()

    flat = solve(sessions, site, model.forecast(), make_terms({**BASE, "degradation": {"kappa": 0.0}}))
    steep = solve(sessions, site, model.forecast(),
                  make_terms({**BASE, "degradation": {"kappa": 0.0, "segments": [[2.0, 3.0]]}}))
    assert far_above(flat) > 1
    assert far_above(steep) < far_above(flat) - 1


def test_energy_above_safe_adds_the_segments():
    sessions = pd.DataFrame({"p_safe": [5.0]})
    schedule = np.array([[7.0, 5.0, 6.0, 3.0]])                 # 2, 0, 1, 0 kW above p_safe
    assert np.allclose(energy_above_safe(schedule, sessions, 1.0), [3.0])
    assert np.allclose(energy_above_safe(schedule, sessions, 0.5, [(1.0, 2.0)]), [0.5 * (3.0 + 2.0 * 1.0)])


def test_degradation_rejects_bad_settings():
    with pytest.raises(ValueError):
        Degradation(segments=[[1.0, -0.5]])        # a falling slope is not convex
    with pytest.raises(ValueError):
        Degradation(risk="cvar")
    with pytest.raises(ValueError):
        add_battery(pd.DataFrame({"max_rate": [6.6]}), {"wear_corr": 1.5})


def test_sample_wear_has_the_stated_moments_and_correlation():
    sd, rho = 0.015, 0.5
    sessions = add_battery(pd.DataFrame({"max_rate": [6.6, 6.6]}),
                           {"wear_usd_per_kwh": 0.05, "wear_cv": sd / 0.05, "wear_corr": rho})
    rng = np.random.default_rng(0)
    draws = np.array([sample_wear(sessions, rng) for _ in range(20_000)])
    assert np.allclose(draws.mean(axis=0), 0.05, atol=5e-4)
    assert np.allclose(draws.std(axis=0), sd, atol=5e-4)
    assert abs(np.corrcoef(draws.T)[0, 1] - rho) < 0.03


def test_known_wear_fixes_only_the_masked_cars(case):
    sessions = case[0]
    wear = np.linspace(0.01, 0.1, len(sessions))
    mask = np.arange(len(sessions)) < 5
    out = known_wear(sessions, wear, mask)
    assert np.allclose(out["wear_mean"][mask], wear[mask])
    assert (out.loc[mask, ["wear_shared", "wear_own"]] == 0).all().all()
    assert np.allclose(out["wear_mean"][~mask], sessions["wear_mean"][~mask])
    assert (out.loc[~mask, "wear_own"] > 0).all()


def test_evaluation_charges_the_true_wear(case):
    sessions, site, model, test, _ = case
    plan = solve(sessions, site, model.forecast(), make_terms(BASE))      # charges above p_safe
    prices = model.to_slots(test[0])
    wear = np.full(len(sessions), 0.05)
    low = evaluate(plan, sessions, site, prices, realized_wear=wear)
    high = evaluate(plan, sessions, site, prices, realized_wear=2 * wear)
    assert low["wear_cost_usd"] > 0
    assert np.isclose(high["wear_cost_usd"], 2 * low["wear_cost_usd"])
    assert np.isclose(high["total_cost_usd"], low["total_cost_usd"])     # the bill is unchanged
    delivered = deliver(plan, site.dt, sessions["energy_requested"].to_numpy())    # what the cars draw
    assert np.isclose(low["wear_cost_usd"], wear @ energy_above_safe(delivered, sessions, site.dt))
