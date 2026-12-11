"""The online setup: what the optimizer is given at a re-solve, and when to re-solve.

This file holds only the information model of an ACN-style online scheduler (Lee et al.,
"Adaptive Charging Networks", arXiv 2012.02636, Algorithm 1). The receding-horizon loop that
steps through the day, solves, and applies the plan is in sim/online_mpc.py.

Update rule (when to recalculate), `resolve_times`: three independent triggers, any combination.
    on_arrival         a car plugs in (default on)
    on_departure       a car leaves (default on)
    resolve_every_min  on a clock, even when nothing happens (default 5, as in ACN; None = off)

Setup (what a recalculation at slot t sees), `snapshot`:
    * Only the active cars: arrival <= t < departure and not full yet. Cars that have not
      arrived are unknown; cars that left are gone. A car's departure (ACN-Data's
      disconnectTime) is known exactly from the moment it plugs in, as in ACN-Sim.
    * A window from t to the latest departure among the active cars, i.e. the rest of the
      day as far as the current cars need it (the default). `max_horizon_hours` optionally
      caps it (ACN uses 12 h).
    * Remaining demand: energy already delivered is subtracted. A car whose demand is not
      revealed is planned with R_i - delivered_i ~ Normal(mu_i - delivered_i, sd_i^2); a
      revealed car has the certain remaining demand R_i - delivered_i (sd = 0).
    * The demand charge is told the peak already set earlier today (`prior_peak_kw`).
    * Battery wear rates are revealed at plug-in and price forecasts are conditioned on the
      hours seen so far, both as in sim/mpc.py.

Demand reveal rule, `update_revealed`:
    the scheduler sees only (mu_i, sd_i) while car i charges. Once the energy delivered to it
    reaches mu_i - k * sd_i (k = `reveal_sigmas`, default 2: the car has entered the central
    95% of its demand distribution), its true R_i is revealed, like data.demand.known_demand.
    Physically: near the end of a charge the battery management system tapers and the charger
    can estimate what is left. A car whose R_i is below the threshold fills up first.

Simplification: before the reveal the scheduler does not condition on what it has seen. It
uses the unconditional Gaussian shifted by the energy delivered, although strictly it knows
R_i >= delivered_i (a truncated Gaussian). For k = 2 this only matters for the about 2% of
cars with R_i < mu_i - 2 sd_i.
"""
import copy

import numpy as np

from evopt.data.battery import known_wear
from evopt.data.demand import demand_sd
from evopt.data.prices import PriceForecast
from evopt.data.schema import Site
from evopt.model.terms.demand_charge import DemandCharge


def resolve_times(sessions, site, on_arrival=True, on_departure=True, resolve_every_min=5) -> np.ndarray:
    """Sorted slots at which to recalculate, from the triggers that are switched on."""
    if not (on_arrival or on_departure or resolve_every_min):
        raise ValueError("switch on at least one trigger: on_arrival, on_departure or resolve_every_min")
    T = site.n_slots
    times = set()
    if on_arrival:
        times |= set(sessions["arrival"].tolist())
    if on_departure:
        times |= set(sessions["departure"].tolist())
    if resolve_every_min:
        times |= set(range(0, T, max(1, round(resolve_every_min / site.slot_minutes))))
    return np.array(sorted(t for t in times if 0 <= t < T), dtype=int)


def initially_revealed(sessions) -> np.ndarray:
    """A car with no demand spread is known from the start."""
    return demand_sd(sessions) <= 1e-9


def update_revealed(revealed, sessions, delivered, reveal_sigmas=2.0) -> np.ndarray:
    """Reveal rule: car i's demand becomes known once delivered_i >= mu_i - k * sd_i."""
    if reveal_sigmas < 0:
        raise ValueError(f"reveal_sigmas must be >= 0, got {reveal_sigmas}")
    mu = sessions["energy_requested"].to_numpy(dtype=float)
    return revealed | (delivered >= mu - reveal_sigmas * demand_sd(sessions) - 1e-9)


def active_cars(sessions, t, delivered, true_demand) -> np.ndarray:
    """Cars plugged in at slot t that are not full yet."""
    arrival = sessions["arrival"].to_numpy()
    departure = sessions["departure"].to_numpy()
    return (arrival <= t) & (t < departure) & (delivered < true_demand - 1e-9)


def window_end(sessions, active, t, site, max_horizon_hours=None) -> int:
    """Last slot (exclusive) the recalculation at t looks at: the latest active departure,
    optionally capped at max_horizon_hours."""
    end = min(int(sessions["departure"].to_numpy()[active].max()), site.n_slots)
    if max_horizon_hours:
        end = min(end, t + max(1, round(max_horizon_hours / site.dt)))
    return end


def snapshot(sessions, site, price_model, realized_per_period, terms, t, end, active, revealed,
             true_demand, delivered, peak_kw, realized_wear=None):
    """What the optimizer gets at slot t: (sessions, site, price forecast, terms) for slots t..end-1.

    Slot 0 of the returned problem is slot t of the day.
    """
    return (_cars(sessions, active, revealed, true_demand, delivered, t, end, realized_wear),
            _window_site(site, end - t),
            _window_forecast(price_model, realized_per_period, t, end),
            _with_prior_peak(terms, peak_kw))


def _cars(sessions, active, revealed, true_demand, delivered, t, end, realized_wear):
    s = sessions if realized_wear is None else known_wear(sessions, realized_wear, mask=active)
    mu = s["energy_requested"].to_numpy(dtype=float)
    sd = demand_sd(s)
    s = s.loc[active].copy()
    known = revealed[active]
    s["energy_requested"] = np.where(known, true_demand[active], mu[active]) - delivered[active]
    s["energy_sd"] = np.where(known, 0.0, sd[active])
    s["arrival"] = 0
    s["departure"] = np.minimum(s["departure"].to_numpy(), end) - t
    return s.reset_index(drop=True)


def _window_site(site, n_slots):
    return Site(slot_minutes=site.slot_minutes, horizon_hours=n_slots * site.dt,
                capacity_kw=site.capacity_kw,
                demand_charge_usd_per_kw_month=site.demand_charge_usd_per_kw_month,
                billing_days=site.billing_days)


def _window_forecast(price_model, realized_per_period, t, end):
    seen = () if realized_per_period is None else realized_per_period[: t // price_model.slots_per_period]
    full = price_model.forecast(seen)
    return PriceForecast(full.mean[t:end], full.factor[t:end])


def _with_prior_peak(terms, peak_kw):
    out = []
    for term in terms:
        if isinstance(term, DemandCharge):
            term = copy.copy(term)
            term.prior_peak_kw = max(term.prior_peak_kw, peak_kw)
        out.append(term)
    return out
