"""Battery attributes of each car: a safe charging power and an uncertain wear rate.

Charging a car above its safe power p_safe wears its battery. The wear cost is w_i USD per
kWh charged above p_safe, and w_i is unknown because the car's battery health is unknown.
It is modeled as a one-factor Gaussian:

    w_i = wear_mean_i + wear_shared_i * z0 + wear_own_i * z_i,    z0, z_i ~ Normal(0, 1),

where z0 is common to every car (for example one battery chemistry ageing the same way) and
z_i is specific to car i. With a spread sd = cv * mean and a correlation rho between cars,
wear_shared = sd * sqrt(rho) and wear_own = sd * sqrt(1 - rho).

The planner sees only (wear_mean, wear_shared, wear_own). The true w_i is drawn once per
simulated day and, in MPC, becomes known when the car plugs in (its battery management
system reports it). Every value in data.battery is an assumption: there is no dataset with
battery health for these sessions.
"""
import numpy as np
import pandas as pd


def add_battery(sessions: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Attach p_safe, wear_mean, wear_shared and wear_own unless the source already gave them."""
    s = sessions.copy()
    if "p_safe" not in s:      # absent = no safe-power limit below the charger rate
        s["p_safe"] = float(cfg.get("p_safe_kw", s["max_rate"].max()))
    mean = float(cfg.get("wear_usd_per_kwh", 0.0))
    sd = float(cfg.get("wear_cv", 0.0)) * mean
    rho = float(cfg.get("wear_corr", 0.0))
    if not 0.0 <= rho <= 1.0:
        raise ValueError(f"data.battery.wear_corr must be between 0 and 1, got {rho}")
    if "wear_mean" not in s:
        s["wear_mean"] = mean
    if "wear_shared" not in s:
        s["wear_shared"] = sd * np.sqrt(rho)
    if "wear_own" not in s:
        s["wear_own"] = sd * np.sqrt(1.0 - rho)
    return s


def sample_wear(sessions: pd.DataFrame, rng) -> np.ndarray:
    """One realization of every car's wear rate (USD per kWh above safe power), truncated at 0."""
    common = rng.standard_normal()
    own = rng.standard_normal(len(sessions))
    w = (sessions["wear_mean"].to_numpy(float) + sessions["wear_shared"].to_numpy(float) * common
         + sessions["wear_own"].to_numpy(float) * own)
    return np.maximum(w, 0.0)


def known_wear(sessions: pd.DataFrame, wear=None, mask=None) -> pd.DataFrame:
    """Sessions whose wear rate is certain: the true `wear`, or the mean if None.

    `mask` limits this to some cars (those already plugged in, in MPC).
    """
    s = sessions.copy()
    mask = np.ones(len(s), bool) if mask is None else np.asarray(mask)
    if wear is not None:
        s.loc[mask, "wear_mean"] = np.asarray(wear, float)[mask]
    s.loc[mask, ["wear_shared", "wear_own"]] = 0.0
    return s


def energy_above_safe(schedule: np.ndarray, sessions: pd.DataFrame, dt: float, segments=()) -> np.ndarray:
    """Energy each car is charged above its safe power (kWh), weighted by the steeper segments.

    This is D_i in the degradation term, computed from numbers instead of variables:
    D_i = dt * sum_t [ (p - p_safe)+ + sum_k extra_k * (p - p_safe - above_k)+ ].
    """
    excess = np.asarray(schedule, float) - sessions["p_safe"].to_numpy(float)[:, None]
    weighted = np.clip(excess, 0.0, None)
    for above, extra in segments:
        weighted = weighted + extra * np.clip(excess - above, 0.0, None)
    return dt * weighted.sum(axis=1)
