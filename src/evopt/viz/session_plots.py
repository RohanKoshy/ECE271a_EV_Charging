"""Figures drawn from the session tables alone: no optimization needed."""
import matplotlib.pyplot as plt

from evopt.data.schema import availability
from evopt.viz.style import clock_axis, hours

# Session days are not methods, so they get their own colours.
DAY_COLORS = ["#0d366b", "#5598e7", "#9a9890", "#e87ba4", "#008300", "#6250d6"]


def plugged_in(example):
    """How many cars are plugged in through the day, one line per session day (variant).

    Uses example["variant_sessions"] ({variant name: session table}) when present, otherwise
    example["sessions"]. All variants are drawn on example["site"]'s time grid.
    """
    site = example["site"]
    days = example.get("variant_sessions") or {"default": example["sessions"]}
    t = hours(site)
    fig, ax = plt.subplots(figsize=(6.5, 4))
    for i, (name, sessions) in enumerate(days.items()):
        count = availability(sessions, site.n_slots).sum(axis=0)
        text = f"{len(sessions)} sessions" if name == "default" else f"{name}: {len(sessions)} sessions"
        ax.step(t, count, where="post", color=DAY_COLORS[i % len(DAY_COLORS)], linewidth=1.8, label=text)
    ax.set(title="Cars plugged in", ylabel="Cars")
    ax.set_ylim(bottom=0)
    clock_axis(ax, site)
    ax.legend(loc="upper left", frameon=False)   # mornings are empty, so the legend sits there
    fig.tight_layout()
    return fig
