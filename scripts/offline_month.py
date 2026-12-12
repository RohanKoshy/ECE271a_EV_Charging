"""Run every day of a month (default compare.month) and tabulate the average daily cost and wear cost of each setup.

    PYTHONPATH=src python scripts/offline_month.py [--site-limit KW] [--config configs/experiments/acn_compare.yaml]

Setups and outputs: see scripts/compare_common.py.
"""
from compare_common import main

if __name__ == "__main__":
    main("offline", "month")
