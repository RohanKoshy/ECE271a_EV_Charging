"""The online (ACN-style) scheduler: physical limits, no look-ahead, and the reveal rule."""
import numpy as np

from evopt.data.battery import sample_wear
from evopt.data.demand import demand_cap, sample_demand
from evopt.data.schema import availability
from evopt.metrics import evaluate
from evopt.sim.online_mpc import run_online


def _run(case, **kw):
    sessions, site, model, test, terms = case
    rng = np.random.default_rng(0)
    demand, wear = sample_demand(sessions, rng), sample_wear(sessions, rng)
    out = run_online(sessions, site, model, test[0], terms, realized_demand=demand,
                     realized_wear=wear, return_log=True, **kw)
    return (*out, demand)


def test_online_respects_limits(case):
    sessions, site = case[0], case[1]
    p, _, demand = _run(case)
    plugged = availability(sessions, site.n_slots)
    assert (p >= 0).all() and (p[~plugged] == 0).all()
    assert (p <= sessions["max_rate"].to_numpy()[:, None] + 1e-6).all()
    assert p.sum(axis=0).max() <= site.capacity_kw + 1e-4
    delivered = site.dt * p.sum(axis=1)
    assert (delivered <= demand + 1e-6).all()                # a car stops when full
    assert (delivered <= demand_cap(sessions) + 1e-6).all()


def test_online_resolves_at_every_arrival_and_departure(case):
    sessions, site = case[0], case[1]
    _, log, _ = _run(case, resolve_every_min=None)
    starts = {r["slot"] for r in log}
    for a in sessions["arrival"]:
        assert a in starts                                   # an arriving car always triggers a solve


def test_online_does_not_see_future_cars(case):
    """Changing a car that has not arrived yet cannot change what was applied before it arrives."""
    sessions, site, model, test, terms = case
    late = int(np.argmax(sessions["arrival"].to_numpy()))
    t_late = int(sessions["arrival"].iloc[late])
    other = sessions.copy()
    other.loc[late, "energy_requested"] *= 3
    a = run_online(sessions, site, model, test[0], terms)
    b = run_online(other, site, model, test[0], terms)
    assert np.allclose(a[:, :t_late], b[:, :t_late], atol=1e-5)


def test_reveal_rule(case):
    # k very large: revealed as soon as charging starts, so the online plan should meet demand
    # at least as well as with k = 0 (revealed only once the mean is delivered).
    sessions, site, model, test, _ = case
    early, log_early, demand = _run(case, reveal_sigmas=10.0)
    late, log_late, _ = _run(case, reveal_sigmas=0.0)
    assert max(r["revealed"] for r in log_early) >= max(r["revealed"] for r in log_late)
    prices = model.to_slots(test[0])
    unmet = lambda p: evaluate(p, sessions, site, prices, realized_demand=demand)["unmet_kwh"]
    assert unmet(early) <= unmet(late) + 1e-3


def test_triggers_are_independent(case):
    from evopt.sim.online import resolve_times
    import pytest
    sessions, site = case[0], case[1]
    arr, dep = set(sessions["arrival"]), set(sessions["departure"]) - {site.n_slots}
    assert set(resolve_times(sessions, site, True, False, None)) == arr
    assert set(resolve_times(sessions, site, False, True, None)) == dep
    clock = set(resolve_times(sessions, site, False, False, 120))
    assert clock == set(range(0, site.n_slots, 120 // site.slot_minutes))
    with pytest.raises(ValueError):
        resolve_times(sessions, site, False, False, None)


def test_default_window_is_rest_of_day(case):
    from evopt.sim.online import window_end
    sessions, site = case[0], case[1]
    active = np.ones(len(sessions), bool)
    last = int(sessions["departure"].max())
    assert window_end(sessions, active, 0, site) == last
    assert window_end(sessions, active, 0, site, max_horizon_hours=2) == min(last, round(2 / site.dt))
