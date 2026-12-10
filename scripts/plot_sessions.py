"""Plot how many cars are plugged in through the day, without running the optimizer.

    python scripts/plot_sessions.py configs/experiments/acn_days.yaml

Loads the first scenario's sessions of every variant the same way run_experiment.py does
and writes results/<name>/figures/plugged_in.pdf and .png. Takes a few seconds.
"""
import argparse
from pathlib import Path

import numpy as np

from evopt import viz
from evopt.config import load_config, with_overrides
from evopt.data import load_sessions
from evopt.data.prices import load_price_days
from evopt.data.schema import Site


def first_sessions(cfg):
    """The first scenario's sessions, drawn from the same random stream as the runner."""
    rng = np.random.default_rng(cfg["experiment"].get("seed", 0))
    site = Site(**cfg["site"])
    load_price_days(cfg["prices"], rng)    # the runner draws prices first; keep the stream aligned
    return load_sessions(cfg["data"], site, rng), site


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("config", help="path to an experiment YAML file")
    parser.add_argument("--out", default="results", help="output folder")
    args = parser.parse_args()

    cfg = load_config(args.config)
    sessions, site = {}, None
    for name, overrides in (cfg.get("variants") or {"default": {}}).items():
        sessions[name], variant_site = first_sessions(with_overrides(cfg, overrides))
        site = site or variant_site
        print(f"{name}: {len(sessions[name])} sessions")

    example = {"site": site, "sessions": next(iter(sessions.values())), "variant_sessions": sessions}
    folder = Path(args.out) / cfg["experiment"]["name"] / "figures"
    viz.save(viz.plugged_in(example), folder, "plugged_in")
    print(f"Saved {folder / 'plugged_in.png'}")


if __name__ == "__main__":
    main()
