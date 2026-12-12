"""Build the paper's results figures and tables from saved runs (nothing is simulated here).

    PYTHONPATH=src python scripts/paper_results.py --date 2018-06-05 --month 2018-07 --limits 160 60 40

Per mode (online, offline): one full-width figure with a panel per site limit, and one full-width
table with the single day and the month side by side. Reads the files written by
{offline,online}_{day,month}.py and writes to results/acn_compare/paper/. Needs \\usepackage{booktabs}.
"""
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from compare_common import GROUPS, SETUPS
from evopt.data.demand import deliver
from evopt.viz.style import save

# The two MPC lines nearly coincide: a wide line under a thin one keeps both visible.
WIDTH = {"mpc_arrival": 2.6, "mpc_arr_dep": 1.0}


def figure(folder, mode, date, limits):
    with plt.rc_context({"font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "axes.titleweight": "normal"}):
        fig, axes = plt.subplots(1, len(limits), figsize=(7.16, 2.25))
        for ax, limit, letter in zip(np.atleast_1d(axes), limits, "abcdef"):
            with np.load(folder / f"{mode}_day_{date}_{limit:g}kW.npz") as day:
                for name in GROUPS[mode]:
                    plan = day[name]
                    fleet = deliver(plan, 24 / plan.shape[1], day["demand"]).sum(axis=0)   # a full car stops drawing
                    acn = name.startswith("acn")
                    ax.step(np.linspace(0, 24, len(fleet) + 1), np.append(fleet, fleet[-1]), where="post",
                            color=SETUPS[name][1], linewidth=WIDTH.get(name, 1.1), linestyle="--" if acn else "-",
                            zorder=3 if acn else 2, label=SETUPS[name][0])
            ax.set(title=f"({letter}) {limit:g} kW site limit", xlabel="Time of day (h)", xlim=(0, 24))
            ax.set_xticks(range(0, 25, 6))
            ax.set_ylim(0, limit * 1.05)
        np.atleast_1d(axes)[0].set_ylabel("Power delivered (kW)")
        handles, labels = ax.get_legend_handles_labels()
        fig.tight_layout(rect=(0, 0.1, 1, 1))
        fig.legend(handles, labels, loc="lower center", ncol=len(labels), frameon=False)
        save(fig, folder / "paper", f"{mode}_day")


def table(folder, mode, date, month, limits):
    day_name, month_name = f"{pd.Timestamp(date):%B} {pd.Timestamp(date).day}", f"{pd.Timestamp(month + '-01'):%B %Y}"
    lines = [r"\begin{table*}[t]", r"\centering",
             rf"\caption{{{mode.capitalize()} results: {day_name} and daily averages over {month_name}}}",
             rf"\label{{tab:{mode}}}", r"\footnotesize", r"\begin{tabular}{@{}llrrrrrrrrrrrr@{}}", r"\toprule",
             rf"& & \multicolumn{{5}}{{c}}{{{day_name}}} & \multicolumn{{7}}{{c}}{{{month_name}}} \\",
             r"\cmidrule(lr){3-7}\cmidrule(l){8-14}",
             r"& & Cost & Wear & Delivered & Peak & \textbf{Final cost} & Cost & Wear & \multicolumn{2}{c}{Delivered (\%)} "
             r"& \multicolumn{2}{c}{Peak (kW)} & \textbf{Final cost} \\",
             r"Limit & Setup & (\$) & (\$) & (\%) & (kW) & \textbf{(\$)} & (\$/day) & (\$/day) & Avg. & Worst & Avg. & Max & \textbf{(\$/day)} \\"]
    for limit in limits:
        lines.append(r"\midrule")
        day = pd.read_csv(folder / f"{mode}_day_{date}_{limit:g}kW.csv").set_index("setup")
        days = pd.read_csv(folder / f"{mode}_month_metrics_{month}_{limit:g}kW.csv").groupby("setup")
        for i, name in enumerate(GROUPS[mode]):
            d, m = day.loc[name], days.get_group(name)
            cells = [f"{d.total_cost_usd:.2f}", f"{d.wear_cost_usd:.2f}", f"{d.demand_met_pct:.1f}", f"{d.peak_kw:.1f}", rf"\textbf{{{d.total_usd:.2f}}}",
                     f"{m.total_cost_usd.mean():.2f}", f"{m.wear_cost_usd.mean():.2f}",
                     f"{m.demand_met_pct.mean():.1f}", f"{m.demand_met_pct.min():.1f}",
                     f"{m.peak_kw.mean():.1f}", f"{m.peak_kw.max():.1f}",
                     rf"\textbf{{{m.total_usd.mean():.2f}}}"]
            lines.append(" & ".join([f"{limit:g} kW" if i == 0 else "", SETUPS[name][0]] + cells) + r" \\")
    return "\n".join(lines + [r"\bottomrule", r"\end{tabular}", r"\end{table*}"]) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--date", default="2018-06-05")
    parser.add_argument("--month", default="2018-07")
    parser.add_argument("--limits", nargs="+", type=float, default=[160, 60, 40], help="site limits in kW")
    parser.add_argument("--folder", type=Path, default=Path("results/acn_compare"))
    args = parser.parse_args()
    out = args.folder / "paper"
    out.mkdir(parents=True, exist_ok=True)
    parts = ["% Needs \\usepackage{booktabs} and \\usepackage{graphicx}\n"]
    for mode in ("online", "offline"):
        figure(args.folder, mode, args.date, args.limits)
        with np.load(args.folder / f"{mode}_day_{args.date}_{args.limits[0]:g}kW.npz") as day:
            cars = len(day["demand"])
        when = pd.Timestamp(args.date)
        parts.append("\n".join([
            r"\begin{figure*}[t]", r"\centering", rf"\includegraphics[width=\textwidth]{{{mode}_day.pdf}}",
            rf"\caption{{{mode.capitalize()} simulation on {when:%B} {when.day}, {when.year} ({cars} cars) at three site "
            r"limits. The vertical scale differs between panels.}" if len(args.limits) == 3 else
            rf"\caption{{{mode.capitalize()} simulation on {when:%B} {when.day}, {when.year} ({cars} cars).}}",
            rf"\label{{fig:{mode}}}", r"\end{figure*}"]) + "\n")
        parts.append(table(args.folder, mode, args.date, args.month, args.limits))
    (out / "results.tex").write_text("\n".join(parts))
    print(f"Written to {out}/: results.tex, online_day.pdf, offline_day.pdf")


if __name__ == "__main__":
    main()
