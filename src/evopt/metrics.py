"""The one evaluator. Every method is scored here, from its schedule alone."""
import numpy as np

from evopt.data.battery import energy_above_safe
from evopt.data.demand import deliver


def evaluate(schedule, sessions, site, realized_prices, realized_demand=None, realized_wear=None,
             segments=()) -> dict:
    """Score an (N, T) kW schedule against the prices, demands and wear rates that occurred.

    realized_demand (N,) kWh: each EV stops charging once it has this much. None uses the
    requested (mean) energy.
    realized_wear (N,) USD per kWh above safe power: each car's true wear rate that day.
    None uses the mean wear rate. `segments` are the degradation term's steeper segments.
    Everything, wear included, is scored on the power the cars actually draw.
    """
    request = (sessions["energy_requested"].to_numpy(dtype=float) if realized_demand is None
               else np.asarray(realized_demand, dtype=float))
    schedule = deliver(schedule, site.dt, request)
    fleet_kw = schedule.sum(axis=0)
    delivered = site.dt * schedule.sum(axis=1)
    unmet = np.clip(request - delivered, 0, None)
    excess = np.clip(schedule - sessions["p_safe"].to_numpy()[:, None], 0, None)
    wear = (sessions["wear_mean"].to_numpy(dtype=float) if realized_wear is None
            else np.asarray(realized_wear, dtype=float))

    energy_cost = site.dt * float(realized_prices @ fleet_kw)
    demand_charge = site.demand_charge_per_day * float(fleet_kw.max())
    wear_cost = float(wear @ energy_above_safe(schedule, sessions, site.dt, segments))
    return {
        "energy_cost_usd": energy_cost,
        "demand_charge_usd": demand_charge,
        "total_cost_usd": energy_cost + demand_charge,          # the electricity bill
        "wear_cost_usd": wear_cost,                             # battery wear, at the true wear rates
        "total_with_wear_usd": energy_cost + demand_charge + wear_cost,
        "peak_kw": float(fleet_kw.max()),
        "demand_met_pct": 100 * delivered.sum() / max(request.sum(), 1e-9),
        "unmet_kwh": float(unmet.sum()),
        "fully_charged_pct": 100 * float(np.mean(unmet < 1e-3)),
        "kwh_above_safe": site.dt * float(excess.sum()),
        "capacity_violation_kw": float(max(fleet_kw.max() - site.capacity_kw, 0)),
    }


def summarize(metrics):
    """Average each metric per variant and method; add the day-to-day spread of cost."""
    keys = ["variant", "method"]
    summary = metrics.drop(columns=["scenario", "day"]).groupby(keys, sort=False).mean()
    # Spread across simulated days (demand and wear-rate draws), within a scenario: this is the risk.
    for column in ["total_cost_usd", "total_with_wear_usd"]:
        spread = metrics.groupby(keys + ["scenario"], sort=False)[column].std()
        summary[column.replace("_usd", "_std_usd")] = spread.groupby(keys, sort=False).mean()
    return summary.reset_index()
