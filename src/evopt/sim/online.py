"""Online, event-triggered scheduling in the style of ACN's Adaptive Scheduling Algorithm.

Lee et al., "Adaptive Charging Networks" (arXiv 2012.02636), Algorithm 1: the operator does
not know future cars. Whenever something happens it re-solves an optimization over only the
cars plugged in right now, applies the result until the next re-solve, and repeats.

At each re-solve time t:

1.  Snapshot. The active set is every car with arrival <= t < departure that is not full yet.
    Cars that have not arrived are unknown and cars that left are gone. A car's departure
    (ACN-Data's disconnectTime) is known exactly from the moment it plugs in, as in ACN-Sim.
2.  Window. The problem runs from t to the latest departure in the active set, capped at
    `max_horizon_hours` (12 h, as in ACN) and at the end of the day.
3.  Remaining demand. Energy already delivered is subtracted. A car whose demand is not
    revealed yet is planned with R_i - delivered_i ~ Normal(mu_i - delivered_i, sd_i^2);
    a revealed car has the certain remaining demand R_i - delivered_i (sd = 0).
4.  Same objective. The problem is built by model.problem.build with the same terms as the
    offline methods (energy cost, demand charge, expected-shortfall unmet penalty, wear,
    tie-breaker). The demand charge is told the peak already set earlier today
    (`prior_peak_kw`), so a peak that has happened stays paid for and only exceeding it costs.
5.  Apply until the next re-solve, cut at each car's true demand (a car stops when full).

Re-solve times are the events: every arrival and every departure. With `resolve_every_min`
set (ACN: every 5 minutes), there is also a re-solve on that clock even when nothing happens.
If the 12 h cap ends a window before the next event, the window's end is a re-solve too.

Demand reveal rule. The scheduler sees only (mu_i, sd_i) while car i charges. Once the energy
delivered to it reaches mu_i - k * sd_i (`reveal_sigmas` = k, default 2: the car has entered
the central 95% of its demand distribution), its true demand R_i is revealed, like
data.demand.known_demand. Physically: near the end of a charge the battery management system
tapers and the charger can estimate what is left. A car whose true R_i is below the threshold
simply fills up and leaves the active set. The reveal is checked at each re-solve.

Simplification: before the reveal, the scheduler does not condition on what it has seen. It
keeps using the unconditional Gaussian shifted by the energy delivered, although strictly it
knows R_i >= delivered_i (a truncated Gaussian). For k = 2 the truncation only matters for
the about 2% of cars with R_i < mu_i - 2 sd_i.

Battery wear rates are revealed when a car plugs in, as in sim/mpc.py. Price forecasts are
conditioned on the hourly prices seen so far, as in sim/mpc.py.
"""
import copy

import numpy as np

from evopt.data.battery import known_wear
from evopt.data.demand import deliver, demand_sd
from evopt.data.prices import PriceForecast
from evopt.data.schema import Site
from evopt.model import solve
from evopt.model.terms.demand_charge import DemandCharge


def run_online(sessions, site, price_model, realized_per_period, terms, realized_demand=None,
               realized_wear=None, reveal_sigmas=2.0, resolve_every_min=5, max_horizon_hours=12,
               solver="CLARABEL", return_log=False):
    """Return the (N, T) schedule actually applied over the day.

    realized_demand: (N,) true demand in kWh (None: every car's true demand is its mean).
    realized_wear: (N,) true wear rates (None: never revealed).
    reveal_sigmas: k in the reveal rule delivered >= mu - k * sd.
    resolve_every_min: periodic re-solve on top of the arrival/departure events; None or 0 = events only.
    return_log: also return a list with one dict per re-solve (time, active cars, revealed cars).
    """
    if reveal_sigmas < 0:
        raise ValueError(f"reveal_sigmas must be >= 0, got {reveal_sigmas}")
    N, T, dt = len(sessions), site.n_slots, site.dt
    arrival = sessions["arrival"].to_numpy()
    departure = sessions["departure"].to_numpy()
    mu = sessions["energy_requested"].to_numpy(dtype=float)
    sd = demand_sd(sessions)
    true = mu.copy() if realized_demand is None else np.asarray(realized_demand, dtype=float)
    threshold = mu - reveal_sigmas * sd
    horizon = max(1, round(max_horizon_hours / dt))

    events = set(arrival.tolist()) | set(departure.tolist())
    if resolve_every_min:
        events |= set(range(0, T, max(1, round(resolve_every_min / site.slot_minutes))))
    events = np.array(sorted(e for e in events if 0 <= e < T), dtype=int)

    applied = np.zeros((N, T))
    delivered = np.zeros(N)
    revealed = sd <= 1e-9                     # a car with no demand spread is known from the start
    peak, log = 0.0, []
    t = int(events[0]) if len(events) else T
    while t < T:
        later = events[events > t]
        next_event = int(later[0]) if len(later) else T
        revealed |= delivered >= threshold - 1e-9
        full = delivered >= true - 1e-9
        active = (arrival <= t) & (t < departure) & ~full
        if not active.any():
            t = next_event
            continue

        end = min(int(departure[active].max()), t + horizon, T)
        stop = min(next_event, end)
        snapshot = _snapshot(sessions, active, revealed, true, delivered, t, end, realized_wear)
        window = Site(slot_minutes=site.slot_minutes, horizon_hours=(end - t) * dt,
                      capacity_kw=site.capacity_kw,
                      demand_charge_usd_per_kw_month=site.demand_charge_usd_per_kw_month,
                      billing_days=site.billing_days)
        plan = solve(snapshot, window, _window_forecast(price_model, realized_per_period, t, end),
                     _with_prior_peak(terms, peak), solver=solver)

        chunk = deliver(plan[:, : stop - t], dt, true[active] - delivered[active])
        applied[active, t:stop] = chunk
        delivered[active] += dt * chunk.sum(axis=1)
        peak = max(peak, float(applied[:, t:stop].sum(axis=0).max()))
        log.append({"slot": t, "until": stop, "active": int(active.sum()),
                    "revealed": int((active & revealed).sum())})
        t = stop
    return (applied, log) if return_log else applied


def _snapshot(sessions, active, revealed, true, delivered, t, end, realized_wear):
    """Session table of the active cars, re-indexed so slot 0 is now, with remaining demand."""
    s = sessions if realized_wear is None else known_wear(sessions, realized_wear, mask=active)
    mu = s["energy_requested"].to_numpy(dtype=float)
    sd = demand_sd(s)
    s = s.loc[active].copy()
    known = revealed[active]
    s["energy_requested"] = np.where(known, true[active], mu[active]) - delivered[active]
    s["energy_sd"] = np.where(known, 0.0, sd[active])
    s["arrival"] = 0
    s["departure"] = np.minimum(s["departure"].to_numpy(), end) - t
    return s.reset_index(drop=True)


def _window_forecast(price_model, realized_per_period, t, end):
    """Price forecast for slots t..end-1, conditioned on the hours already seen."""
    seen = () if realized_per_period is None else realized_per_period[: t // price_model.slots_per_period]
    full = price_model.forecast(seen)
    return PriceForecast(full.mean[t:end], full.factor[t:end])


def _with_prior_peak(terms, peak):
    """Copy of the terms where the demand charge knows the peak already set today."""
    out = []
    for term in terms:
        if isinstance(term, DemandCharge):
            term = copy.copy(term)
            term.prior_peak_kw = max(term.prior_peak_kw, peak)
        out.append(term)
    return out
