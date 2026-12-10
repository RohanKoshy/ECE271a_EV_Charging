"""Battery degradation: a piecewise-linear penalty on charging above safe power, with an
uncertain wear rate per car.

The penalty is the deadzone-linear function of Boyd & Vandenberghe sec. 6.1.2: no cost up
to the car's safe power p_safe, then a cost per kWh above it. Optional steeper segments
make it a convex piecewise-linear function with increasing slopes. For car i,

    D_i = dt * sum_t [ (p_it - p_safe_i)+ + sum_k extra_k * (p_it - p_safe_i - above_k)+ ],

written with epigraph variables u >= p - threshold, u >= 0, so D is linear in u.

The wear cost w @ D has a random rate w (data/battery.py: mean, a shared factor and an own
factor). This term adds its mean plus a risk penalty (sec. 4.4.1, "LP with random cost"):

    risk = "variance":  mean @ D + kappa * Var(w @ D)          (a QP; kappa in 1/USD)
    risk = "std":       mean @ D + kappa * Std(w @ D)          (an SOCP; kappa unitless)

with Var(w @ D) = (shared @ D)^2 + sum_i (own_i * D_i)^2. kappa = 0 is the risk-neutral LP.
A very large mean wear rate reproduces the hard current_limit constraint.
"""
import cvxpy as cp
import numpy as np

from evopt.model.terms.base import Term
from evopt.registry import TERMS


@TERMS.register("degradation")
class Degradation(Term):
    def __init__(self, kappa=0.0, risk="variance", segments=()):
        if risk not in ("variance", "std"):
            raise ValueError(f"degradation risk must be 'variance' or 'std', got '{risk}'")
        self.kappa = float(kappa)
        self.risk = risk
        # Each segment is [kW above p_safe where it starts, extra slope as a multiple of the base rate].
        self.segments = [(float(above), float(extra)) for above, extra in segments]
        if any(above < 0 or extra < 0 for above, extra in self.segments):
            raise ValueError("degradation segments need above >= 0 and extra >= 0, or the penalty is not convex")

    def build(self, ctx):
        s, dt = ctx.sessions, ctx.site.dt
        N, T = ctx.p.shape
        safe = np.repeat(s["p_safe"].to_numpy(float)[:, None], T, axis=1)
        constraints, D = [], 0
        for j, (above, slope) in enumerate([(0.0, 1.0)] + self.segments):
            u = cp.Variable((N, T), nonneg=True, name=f"above_safe_{j}")
            constraints.append(u >= ctx.p - (safe + above))
            D = D + slope * dt * cp.sum(u, axis=1)

        cost = s["wear_mean"].to_numpy(float) @ D
        shared, own = s["wear_shared"].to_numpy(float), s["wear_own"].to_numpy(float)
        if self.kappa > 0 and (shared.any() or own.any()):
            spread = cp.hstack([cp.reshape(shared @ D, (1,), order="C"), cp.multiply(own, D)])
            risk = cp.sum_squares(spread) if self.risk == "variance" else cp.norm(spread, 2)
            cost = cost + self.kappa * risk
        return constraints, cost
