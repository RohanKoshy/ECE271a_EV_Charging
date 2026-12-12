"""LaTeX tables for the paper: one month table (online, then offline), then the small day tables.

    PYTHONPATH=src python scripts/month_latex.py --limits 160 60 40

Reads results/acn_compare/<mode>_month_summary_<month>_<limit>kW.csv (written by offline_month.py
and online_month.py) and writes results/acn_compare/month_tables_<month>.tex.
The day tables are scaled to one column of the paper, which needs \\usepackage{graphicx}.
"""
import argparse
from pathlib import Path

import pandas as pd

from compare_common import MONTH_COLUMNS, SETUPS, fit_tabular, month_cells

def table(folder, month, limits):
    """One full-width month table: the online rows, then the offline rows."""
    width = len(MONTH_COLUMNS) + 2
    lines = [r"\begin{table*}[!t]", r"\centering",
             rf"\caption{{Full-month simulation, {pd.Timestamp(month + '-01'):%B %Y}: daily averages}}",
             r"\label{tab:month}", r"\footnotesize", r"\begin{tabular}{ll" + "r" * len(MONTH_COLUMNS) + "}", r"\hline",
             " & ".join(["Site Limit", "Setup"] + [tex for _, _, _, tex, _ in MONTH_COLUMNS]) + r" \\", r"\hline"]
    for mode in ("online", "offline"):
        lines += [rf"\multicolumn{{{width}}}{{c}}{{\textbf{{{mode.capitalize()}}}}} \\", r"\hline"]
        for limit in limits:
            rows = pd.read_csv(Path(folder) / f"{mode}_month_summary_{month}_{limit:g}kW.csv", index_col="Setup")
            rows = rows[[head for _, _, head, _, _ in MONTH_COLUMNS]]
            lines += [" & ".join([f"{limit:g} kW", name] + month_cells(row)) + r" \\" for name, row in rows.iterrows()]
            lines.append(r"\hline")
    return "\n".join(lines + [r"\end{tabular}", r"\end{table*}"]) + "\n"


def day_table(folder, mode, date, limit):
    """Small table to put under a day graph."""
    rows = pd.read_csv(Path(folder) / f"{mode}_day_{date}_{limit:g}kW.csv")
    body = [rf"\multicolumn{{6}}{{c}}{{{limit:g} kW, {date}}} \\", r"\hline",
            r"Setup & Cost (\$) & Wear (\$) & Met (\%) & Peak (kW) & \textbf{Final cost (\$)} \\", r"\hline"]
    body += [f"{SETUPS[r.setup][0]} & {r.total_cost_usd:.2f} & {r.wear_cost_usd:.2f} & {r.demand_met_pct:.2f} & "
             rf"{r.peak_kw:.2f} & \textbf{{{r.total_usd:.2f}}} \\" for r in rows.itertuples()]
    return "\n".join([f"% {mode}, {limit:g} kW", *fit_tabular("lrrrrr", body)]) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--limits", nargs="+", type=float, default=[160, 60, 40], help="site limits in kW")
    parser.add_argument("--month", default="2018-07")
    parser.add_argument("--date", default="2018-06-05", help="day for the small tables under the day graphs")
    parser.add_argument("--folder", default="results/acn_compare")
    args = parser.parse_args()
    text = table(args.folder, args.month, args.limits)
    text += "\n" + "\n".join(day_table(args.folder, mode, args.date, k) for mode in ("offline", "online") for k in args.limits)
    path = Path(args.folder) / f"month_tables_{args.month}.tex"
    path.write_text(text)
    print(text)
    print(f"Written to {path}")


if __name__ == "__main__":
    main()
