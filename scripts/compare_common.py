"""Shared code of the four comparison scripts: ours vs the ACN paper's objective.

    scripts/offline_day.py     power (kW) per 5-minute slot of the offline setups on one day
    scripts/offline_month.py   average daily cost and wear cost of the offline setups over a month
    scripts/online_day.py      the same day plot for the online setups
    scripts/online_month.py    the same month chart for the online setups

Each day is simulated once (one draw of every car's true demand and wear rate, seeded by the
date) and every setup is scored on that same draw with metrics.evaluate.

Setups (no 5-minute timer anywhere: online re-solves are event-triggered only):
  offline
    acn_offline        ACN objective (ASA-QC), one solve that takes each car's mean demand as exact
    fifs               first-in first-served at full rate until the car is full
    ours_day_ahead     our objective, one solve before the day from each car's (mu, sd)
    ours_hindsight     the same solve as ours_day_ahead with every true demand known (sd = 0).
                       Nothing else changes: wear rates stay uncertain and prices are the same.
  online (sim/online_mpc.py)
    acn_online         ACN objective, re-solve when a car arrives or leaves
    mpc_arrival        our objective, re-solve when a car arrives
    mpc_arr_dep        our objective, re-solve when a car arrives or leaves

Writes to results/<experiment.name>/: <mode>_day_<date>_<limit>kW.npz and .csv, <mode>_month_metrics_<month>_<limit>kW.csv
(appended day by day, so a stopped run resumes), <mode>_month_summary_<month>_<limit>kW.csv and .tex, and figures/.
"""
import argparse
import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from evopt import baselines as _baselines  # noqa: F401  (registers the baselines)
from evopt.config import load_config, with_overrides
from evopt.data import load_sessions
from evopt.data.battery import sample_wear
from evopt.data.demand import deliver, known_demand, sample_demand
from evopt.data.prices import PriceModel, load_price_days
from evopt.data.schema import Site
from evopt.metrics import evaluate
from evopt.model import make_terms
from evopt.model.terms.degradation import Degradation
from evopt.registry import BASELINES
from evopt.sim.online_mpc import run_online
from evopt.sim.plan import day_ahead
from evopt.viz.style import save

SETUPS = {   # name: (label, colour)
    "acn_offline":    ("ACN baseline", "#6250d6"),
    "fifs":           ("FIFS", "#eda100"),
    "ours_day_ahead": ("Day-ahead", "#eb6834"),
    "ours_hindsight": ("Hindsight optimum", "#1baf7a"),
    "acn_online":     ("ACN baseline", "#e87ba4"),
    "mpc_arrival":    ("MPC, on arrival", "#2a78d6"),
    "mpc_arr_dep":    ("MPC, on arrival + departure", "#008300"),
}
OFFLINE = ["acn_offline", "fifs", "ours_day_ahead", "ours_hindsight"]
ONLINE = ["acn_online", "mpc_arrival", "mpc_arr_dep"]
EVENTS = {"arrival": dict(on_arrival=True, on_departure=False),
          "arr_dep": dict(on_arrival=True, on_departure=True)}


def total_usd(score, gamma):
    """Electricity bill + wear + gamma * undelivered kWh. gamma is the highest energy price of the day,
    as in Calafiore et al. (ECC 2025). It only scores: the planner keeps its own unmet_energy gamma."""
    return score["total_cost_usd"] + score["wear_cost_usd"] + gamma * score["unmet_kwh"]


def simulate_day(cfg, date, setups, log=print):
    """Schedules and metrics of each setup on one ACN day. Returns (schedules, rows, context)."""
    seed = cfg["experiment"].get("seed", 0)
    site = Site(**cfg["site"])
    train, test = load_price_days(cfg["prices"], np.random.default_rng(seed))
    price_model = PriceModel(train, site.n_slots // train.shape[1], cfg["prices"].get("shrinkage", 0.1))
    realized = test[0]
    prices = price_model.to_slots(realized)

    rng = np.random.default_rng([seed, pd.Timestamp(date).toordinal()])
    sessions = load_sessions(with_overrides(cfg, {"data.acn.date": date})["data"], site, rng)
    demand, wear = sample_demand(sessions, rng), sample_wear(sessions, rng)

    ours = make_terms(cfg["model"]["terms"])
    acn = make_terms(cfg["model"]["acn_terms"])
    segments = next((t.segments for t in ours if isinstance(t, Degradation)), ())
    online_cfg = {**cfg["model"].get("online", {}), "resolve_every_min": None}   # events only, no timer
    known = dict(realized_demand=demand, realized_wear=wear)

    def online(terms, events):
        return run_online(sessions, site, price_model, realized, terms, **known, **{**online_cfg, **EVENTS[events]})

    make = {
        # ACN has no model of uncertainty: it takes the mean demand as if it were exact (sd = 0)
        "acn_offline":    lambda: day_ahead(known_demand(sessions), site, price_model, acn),
        "fifs":           lambda: BASELINES.create("fifs").schedule(known_demand(sessions, demand), site),
        "ours_day_ahead": lambda: day_ahead(sessions, site, price_model, ours),
        # day_ahead with the true demands: the only difference from ours_day_ahead
        "ours_hindsight": lambda: day_ahead(known_demand(sessions, demand), site, price_model, ours),
        "acn_online":     lambda: online(acn, "arr_dep"),
        "mpc_arrival":    lambda: online(ours, "arrival"),
        "mpc_arr_dep":    lambda: online(ours, "arr_dep"),
    }
    schedules, rows = {}, []
    for name in setups:
        start = time.time()
        schedules[name] = make[name]()
        score = evaluate(schedules[name], sessions, site, prices, segments=segments, **known)
        rows.append({"date": date, "setup": name, "n_sessions": len(sessions), "solve_s": time.time() - start,
                     **score, "total_usd": total_usd(score, prices.max())})
    log(f"{date}: {len(sessions)} sessions, " + ", ".join(f"{r['setup']} {r['solve_s']:.1f}s" for r in rows))
    return schedules, rows, {"site": site, "prices": prices, "sessions": sessions, "demand": demand}


# ---------------------------------------------------------------- figures

def power_plot(schedules, ctx, setups, title):
    """Power delivered (kW) in each 5-minute slot, one line per setup."""
    site = ctx["site"]
    hours = np.arange(site.n_slots + 1) * site.dt
    fig, ax = plt.subplots(figsize=(9, 5))
    for name in setups:
        fleet = deliver(schedules[name], site.dt, ctx["demand"]).sum(axis=0)   # a full car stops drawing
        # ACN is dashed and drawn on top: it often coincides with FIFS (with no binding site limit,
        # "charge as early as possible" is charging at full rate on arrival).
        acn = name.startswith("acn")
        ax.step(hours, np.append(fleet, fleet[-1]), where="post", color=SETUPS[name][1], linewidth=1.6,
                linestyle="--" if acn else "-", zorder=3 if acn else 2, label=SETUPS[name][0])
    ax.set_xticks(np.arange(0, 25, 3))
    ax.set_xticklabels([f"{h:02d}:00" for h in range(0, 25, 3)])
    ax.set_xlim(0, site.horizon_hours)
    ax.set_ylim(bottom=0)
    ax.set(title=title, xlabel="Time", ylabel="Power delivered (kW)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=len(setups), frameon=False)  # below the axes
    fig.tight_layout()
    return fig


# (metric, aggregate over days, terminal/CSV header, LaTeX header, decimals)
MONTH_COLUMNS = [
    ("total_cost_usd", "mean", "Avg daily electricity cost (USD)", r"\shortstack{Cost\\(\$/day)}", 2),
    ("wear_cost_usd",  "mean", "Avg daily wear cost (USD)",        r"\shortstack{Wear\\(\$/day)}", 2),
    ("demand_met_pct", "mean", "Avg daily energy delivered (%)",   r"\shortstack{Avg.\ delivered\\(\%)}", 2),
    ("demand_met_pct", "min",  "Worst-day energy delivered (%)",   r"\shortstack{Worst-day\\delivered (\%)}", 2),
    ("peak_kw",        "mean", "Avg daily peak (kW)",              r"\shortstack{Avg.\ peak\\(kW)}", 1),
    ("peak_kw",        "max",  "Max peak (kW)",                    r"\shortstack{Max peak\\(kW)}", 1),
    ("total_usd",      "mean", "Avg daily final cost (USD)",       r"\textbf{\shortstack{Final cost\\(\$/day)}}", 2),   # last column, bold
]


def month_table(metrics, setups):
    """One row per setup: the MONTH_COLUMNS, each aggregated over the days of the month."""
    grouped = metrics.groupby("setup")
    table = pd.DataFrame({head: grouped[col].agg(how) for col, how, head, _, _ in MONTH_COLUMNS}).reindex(setups)
    table.index = [SETUPS[s][0] for s in table.index]
    table.index.name = "Setup"
    return table


def month_cells(values):
    """LaTeX cells of one MONTH_COLUMNS row; the last one (final cost) is bold."""
    cells = [f"{value:.{dec}f}" for value, (_, _, _, _, dec) in zip(values, MONTH_COLUMNS)]
    return cells[:-1] + [rf"\textbf{{{cells[-1]}}}"]


def fit_tabular(spec, body):
    """A tabular scaled to the column width, so it never runs into the next column. Needs graphicx."""
    return [r"\resizebox{\linewidth}{!}{%", rf"\begin{{tabular}}{{{spec}}}", r"\hline", *body,
            r"\hline", r"\end{tabular}}"]


def latex_table(table, caption):
    body = [" & ".join(["Setup"] + [tex for _, _, _, tex, _ in MONTH_COLUMNS]) + r" \\", r"\hline"]
    body += [" & ".join([name] + month_cells(row)) + r" \\" for name, row in table.iterrows()]
    return "\n".join([r"\begin{table}[t]", r"\centering", rf"\caption{{{caption}}}",
                      *fit_tabular("l" + "r" * len(MONTH_COLUMNS), body), r"\end{table}"]) + "\n"


# ---------------------------------------------------------------- commands

GROUPS = {"offline": OFFLINE, "online": ONLINE}
DEFAULT_CONFIG = "configs/experiments/acn_compare.yaml"


def run_day(cfg, out, mode, date):
    setups = GROUPS[mode]
    tag = f"{date}_{cfg['site']['capacity_kw']:g}kW"      # one file per day and site limit
    schedules, rows, ctx = simulate_day(cfg, date, setups)
    np.savez_compressed(out / f"{mode}_day_{tag}.npz", prices=ctx["prices"], demand=ctx["demand"], **schedules)
    pd.DataFrame(rows).to_csv(out / f"{mode}_day_{tag}.csv", index=False)
    title = f"{mode.capitalize()} Simulation - {len(ctx['sessions'])} Cars, {cfg['site']['capacity_kw']:g} kW Site Demand"
    save(power_plot(schedules, ctx, setups, title),
         out / "figures", f"{mode}_day_{tag}")
    print(pd.DataFrame(rows).set_index("setup")[["total_cost_usd", "wear_cost_usd", "demand_met_pct",
                                                  "peak_kw", "total_usd"]].round(2).to_string())


def run_month(cfg, out, mode, month):
    setups = GROUPS[mode]
    tag = f"{month}_{cfg['site']['capacity_kw']:g}kW"     # one file per month and site limit, so resume never mixes limits
    path = out / f"{mode}_month_metrics_{tag}.csv"
    done = pd.read_csv(path) if path.exists() else pd.DataFrame(columns=["date", "setup"])
    first = pd.Timestamp(month + "-01")
    for date in pd.date_range(first, first + pd.offsets.MonthEnd(0)).strftime("%Y-%m-%d"):
        todo = [s for s in setups if not ((done["date"] == date) & (done["setup"] == s)).any()]
        if not todo:
            continue
        try:
            _, rows, _ = simulate_day(cfg, date, todo)
        except ValueError as err:          # a day with no sessions
            print(f"{date}: skipped ({err})")
            continue
        done = pd.concat([done, pd.DataFrame(rows)], ignore_index=True)
        done.to_csv(path, index=False)
    metrics = done[done["setup"].isin(setups) & done["date"].str.startswith(month)]
    table = month_table(metrics, setups)
    table.round(2).to_csv(out / f"{mode}_month_summary_{tag}.csv")
    n_days = metrics["date"].nunique()
    caption = (f"{mode.capitalize()} simulation, {pd.Timestamp(month + '-01'):%B %Y} ({n_days} days, "
               f"{cfg['site']['capacity_kw']:g} kW site limit): averages over the days, worst day and max peak per setup.")
    (out / f"{mode}_month_summary_{tag}.tex").write_text(latex_table(table, caption))
    print(f"{caption}\n")
    print(table.round(2).to_string())


def main(mode, kind):
    """Entry point of the four scripts: mode is offline | online, kind is day | month."""
    doc = sys.modules["__main__"].__doc__ or ""
    parser = argparse.ArgumentParser(description=doc.strip().splitlines()[0] if doc.strip() else None)
    parser.add_argument("--config", default=DEFAULT_CONFIG)
    parser.add_argument("--out", default="results")
    parser.add_argument("--site-limit", type=float, metavar="KW",
                        help="site capacity in kW (default: site.capacity_kw in the config)")
    if kind == "day":
        parser.add_argument("--date", help="YYYY-MM-DD (default: compare.day in the config)")
    else:
        parser.add_argument("--month", help="YYYY-MM (default: compare.month in the config)")
    args = parser.parse_args()
    cfg = load_config(args.config)
    if args.site_limit is not None:
        cfg = with_overrides(cfg, {"site.capacity_kw": args.site_limit})
    out = Path(args.out) / cfg["experiment"]["name"]
    out.mkdir(parents=True, exist_ok=True)
    if kind == "day":
        run_day(cfg, out, mode, args.date or cfg["compare"]["day"])
    else:
        run_month(cfg, out, mode, args.month or cfg["compare"]["month"])
