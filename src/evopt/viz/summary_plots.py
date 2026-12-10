"""Figures drawn from the metrics table (one row per variant, scenario, simulated day, method)."""
import matplotlib.pyplot as plt
import numpy as np

from evopt.metrics import summarize
from evopt.viz.style import INK, color, label

COMPARED = {"total_with_wear_usd": "Bill + battery wear (USD)", "peak_kw": "Peak (kW)",
            "kwh_above_safe": "Energy above safe power (kWh)", "demand_met_pct": "Demand met (%)"}


def _name(row, many_variants, many_methods):
    parts = ([row["variant"]] if many_variants else []) + ([label(row["method"])] if many_methods else [])
    return "\n".join(parts) or label(row["method"])


def _flags(summary):
    return summary["variant"].nunique() > 1, summary["method"].nunique() > 1


def cost_breakdown(metrics):
    """Average daily cost split into energy, demand charge and battery wear (at the true wear rates)."""
    summary = summarize(metrics)
    names = [_name(row, *_flags(summary)) for _, row in summary.iterrows()]
    x = np.arange(len(summary))
    fig, ax = plt.subplots(figsize=(max(6, 1.1 * len(x) + 2), 4))
    energy, demand, wear = summary["energy_cost_usd"], summary["demand_charge_usd"], summary["wear_cost_usd"]
    ax.bar(x, energy, width=0.6, color="#2a78d6", edgecolor="white", linewidth=2, label="Energy")
    ax.bar(x, demand, width=0.6, bottom=energy, color="#eb6834", edgecolor="white", linewidth=2, label="Demand charge")
    ax.bar(x, wear, width=0.6, bottom=energy + demand, color="#6250d6", edgecolor="white", linewidth=2,
           label="Battery wear")
    for xi, total in zip(x, energy + demand + wear):
        ax.annotate(f"{total:,.0f}", (xi, total), xytext=(0, 3), textcoords="offset points",
                    ha="center", color=INK, fontsize=9)
    crowded = len(x) > 5
    if crowded:      # one line per bar, slanted, and the legend moves out of their way
        ax.set_xticks(x, [n.replace("\n", " · ") for n in names], rotation=30, ha="right")
        ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0))
    else:
        ax.set_xticks(x, names)
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=3)
    ax.grid(axis="x", visible=False)
    ax.set(title="Average daily cost", ylabel="USD per day")
    fig.tight_layout()
    return fig


def risk_frontier(metrics, skip=()):
    """Average bill + wear against its day-to-day spread: lower-left is better.

    Prices are known, so the spread comes from the uncertain wear rates (and, for methods that
    re-plan, from how they react to them). `skip` leaves methods out, e.g. baselines far off
    the frontier that would squash it."""
    summary = summarize(metrics)
    summary = summary[~summary["method"].isin(skip)] if len(set(summary["method"]) - set(skip)) else summary
    many_variants = summary["variant"].nunique() > 1
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for method, group in summary.groupby("method", sort=False):
        x, y = group["total_with_wear_std_usd"].to_numpy(), group["total_with_wear_usd"].to_numpy()
        same_everywhere = np.allclose(x, x[0]) and np.allclose(y, y[0])   # e.g. hindsight, a baseline
        if same_everywhere:
            x, y = x[:1], y[:1]
        ax.plot(x, y, "o-", color=color(method), markersize=9, markeredgecolor="white",
                markeredgewidth=2, linewidth=1.2, label=label(method))
        if many_variants and not same_everywhere:
            # variants that land on the same point share one label
            points = []
            for xi, yi, variant in zip(x, y, group["variant"]):
                if points and np.isclose(xi, points[-1][0], atol=1e-3) and np.isclose(yi, points[-1][1], atol=1e-3):
                    points[-1][2].append(variant)
                else:
                    points.append((xi, yi, [variant]))
            for i, (xi, yi, variants) in enumerate(points):
                ax.annotate(", ".join(variants), (xi, yi), xytext=(8, 8 if i % 2 == 0 else -14),
                            textcoords="offset points", ha="left", color=INK, fontsize=8)
    ax.margins(0.2)
    ax.set(title="Cost against wear-cost risk", xlabel="Std of daily bill + wear across simulated days (USD)",
           ylabel="Average daily bill + wear (USD)")
    ax.legend(loc="best")
    fig.tight_layout()
    return fig


def cost_distribution(metrics):
    """Daily bill + battery wear across scenarios and simulated days, per method."""
    groups = list(metrics.groupby(["variant", "method"], sort=False))
    many_variants = metrics["variant"].nunique() > 1
    many_methods = metrics["method"].nunique() > 1
    fig, ax = plt.subplots(figsize=(max(6, 1.1 * len(groups) + 2), 4))
    for x, ((variant, method), group) in enumerate(groups):
        ax.boxplot(group["total_with_wear_usd"], positions=[x], widths=0.5, patch_artist=True,
                   boxprops={"facecolor": color(method), "alpha": 0.35, "edgecolor": color(method)},
                   medianprops={"color": color(method), "linewidth": 2},
                   whiskerprops={"color": color(method)}, capprops={"color": color(method)},
                   flierprops={"markeredgecolor": color(method), "markersize": 4})
    names = [_name({"variant": v, "method": m}, many_variants, many_methods) for (v, m), _ in groups]
    ax.set_xticks(range(len(groups)), names)
    ax.grid(axis="x", visible=False)
    ax.set(title="Daily bill + battery wear across simulated days", ylabel="USD per day")
    fig.tight_layout()
    return fig


def variant_comparison(metrics):
    """Key metrics across variants (ablations and sweeps), one panel per metric."""
    summary = summarize(metrics)
    variants = list(summary["variant"].unique())
    fig, axes = plt.subplots(1, len(COMPARED), figsize=(3.2 * len(COMPARED), 3.6))
    for ax, (column, title) in zip(axes, COMPARED.items()):
        for method, group in summary.groupby("method", sort=False):
            x = [variants.index(v) for v in group["variant"]]
            ax.plot(x, group[column], "o-", color=color(method), markeredgecolor="white",
                    markersize=7, label=label(method))
        ax.set_xticks(range(len(variants)), variants, rotation=30, ha="right")
        ax.set_title(title)
        ax.ticklabel_format(axis="y", useOffset=False)
        if column == "demand_met_pct":
            ax.set_ylim(0, 105)
    axes[0].legend(loc="best", fontsize=8)
    fig.tight_layout()
    return fig
