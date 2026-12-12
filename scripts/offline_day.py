"""Plot the power (kW) in each 5-minute slot of the offline setups on one day (default compare.day).

    PYTHONPATH=src python scripts/offline_day.py [--site-limit KW] [--config configs/experiments/acn_compare.yaml]

Setups and outputs: see scripts/compare_common.py.
"""
from compare_common import main

if __name__ == "__main__":
    main("offline", "day")
