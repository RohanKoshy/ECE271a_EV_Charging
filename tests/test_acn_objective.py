"""The ACN baseline objective (quick_charge + equal_sharing) in the existing offline and online setups."""
import numpy as np

from evopt.config import load_config
from evopt.data.demand import sample_demand
from evopt.data.schema import availability
from evopt.metrics import evaluate
from evopt.model import make_terms, solve
from evopt.sim.online_mpc import run_online
from evopt.sim.plan import hindsight

ACN = {"quick_charge": {}, "equal_sharing": {"eps": 1e-12}}


def test_acn_offline_meets_limits_and_charges_early(case):
    sessions, site, model, test = case[:4]
    rng = np.random.default_rng(0)
    demand = sample_demand(sessions, rng)
    p = hindsight(sessions, site, model.to_slots(test[0]), make_terms(ACN), realized_demand=demand)
    plugged = availability(sessions, site.n_slots)
    assert (p >= 0).all() and (p[~plugged] == 0).all()
    assert (p <= sessions["max_rate"].to_numpy()[:, None] + 1e-6).all()
    assert p.sum(axis=0).max() <= site.capacity_kw + 1e-4
    assert (site.dt * p.sum(axis=1) <= demand + 1e-6).all()            # (5c)


def test_quick_charge_front_loads_a_single_car(case):
    sessions, site, model = case[:3]
    one = sessions.iloc[[0]].copy()
    one["arrival"], one["departure"] = 0, site.n_slots
    one["energy_requested"], one["energy_sd"] = one["max_rate"] * site.dt * 2, 0.0   # two full slots
    p = solve(one, site, model.forecast(), make_terms(ACN))[0]
    assert np.allclose(p[:2], one["max_rate"].iloc[0], atol=1e-4) and np.allclose(p[2:], 0, atol=1e-4)


def test_acn_online_runs_and_tracks_offline(case):
    sessions, site, model, test = case[:4]
    rng = np.random.default_rng(0)
    demand = sample_demand(sessions, rng)
    terms = make_terms(ACN)
    slots = model.to_slots(test[0])
    on = run_online(sessions, site, model, test[0], terms, realized_demand=demand)
    off = hindsight(sessions, site, slots, terms, realized_demand=demand)
    met = lambda p: evaluate(p, sessions, site, slots, realized_demand=demand)["demand_met_pct"]
    assert met(on) <= met(off) + 1e-6                                   # offline has perfect information
    assert on.sum(axis=0).max() <= site.capacity_kw + 1e-4


def test_acn_configs_only_change_the_objective():
    for name in ("acn_offline", "acn_online"):
        cfg = load_config(f"configs/experiments/{name}.yaml")
        for vname, overrides in cfg["variants"].items():
            assert set(overrides) <= {"data.acn.date", "model.terms"}
            if vname.endswith("/acn"):
                assert overrides["model.terms"] == {"quick_charge": {}, "equal_sharing": {"eps": 1e-12}}
