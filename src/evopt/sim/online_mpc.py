"""Online MPC: the receding-horizon loop that runs the online setup through a day.

At each recalculation time from sim/online.py (arrivals, departures and/or a clock):
apply the reveal rule, take the snapshot of the active cars, solve it with the same problem
builder and terms as the offline methods (model.solve), apply the plan until the next
recalculation (each car cut off at its true demand: it stops when full), update the energy
delivered and the running peak, and repeat. If a capped window (max_horizon_hours) ends before
the next trigger, its end is a recalculation too.
"""
import numpy as np

from evopt.data.demand import deliver
from evopt.model import solve
from evopt.sim import online


def run_online(sessions, site, price_model, realized_per_period, terms, realized_demand=None,
               realized_wear=None, reveal_sigmas=2.0, on_arrival=True, on_departure=True,
               resolve_every_min=5, max_horizon_hours=None,
               solver="CLARABEL", return_log=False):
    """Return the (N, T) schedule actually applied over the day.

    realized_demand: (N,) true demand in kWh (None: every car's true demand is its mean).
    realized_wear: (N,) true wear rates (None: never revealed).
    reveal_sigmas, on_arrival, on_departure, resolve_every_min, max_horizon_hours: see sim/online.py.
    return_log: also return one dict per recalculation (slot, active cars, revealed cars).
    """
    N, T, dt = len(sessions), site.n_slots, site.dt
    true = (sessions["energy_requested"].to_numpy(dtype=float) if realized_demand is None
            else np.asarray(realized_demand, dtype=float))
    times = online.resolve_times(sessions, site, on_arrival, on_departure, resolve_every_min)

    applied = np.zeros((N, T))
    delivered = np.zeros(N)
    revealed = online.initially_revealed(sessions)
    peak, log = 0.0, []
    t = int(times[0]) if len(times) else T
    while t < T:
        later = times[times > t]
        next_time = int(later[0]) if len(later) else T
        revealed = online.update_revealed(revealed, sessions, delivered, reveal_sigmas)
        active = online.active_cars(sessions, t, delivered, true)
        if not active.any():
            t = next_time
            continue

        end = online.window_end(sessions, active, t, site, max_horizon_hours)
        stop = min(next_time, end)
        problem = online.snapshot(sessions, site, price_model, realized_per_period, terms, t, end,
                                  active, revealed, true, delivered, peak, realized_wear)
        plan = solve(*problem, solver=solver)

        chunk = deliver(plan[:, : stop - t], dt, true[active] - delivered[active])
        applied[active, t:stop] = chunk
        delivered[active] += dt * chunk.sum(axis=1)
        peak = max(peak, float(applied[:, t:stop].sum(axis=0).max()))
        log.append({"slot": t, "until": stop, "active": int(active.sum()),
                    "revealed": int((active & revealed).sum())})
        t = stop
    return (applied, log) if return_log else applied
