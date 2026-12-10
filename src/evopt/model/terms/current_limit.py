"""Hard battery cap: no EV is charged above its safe power p_safe.

A hard constraint, not a penalty; the `degradation` term is the soft version (it prices
energy above p_safe instead of forbidding it). Use one or the other. p_safe (kW) is a
column of the session table (one value from `data.battery.p_safe_kw`, see
`evopt.data.battery`). Slots already delivered (MPC `past`) are not constrained again.
"""
from evopt.model.terms.base import Term
from evopt.registry import TERMS


@TERMS.register("current_limit")
class CurrentLimit(Term):
    def build(self, ctx):
        limit = ctx.sessions["p_safe"].to_numpy(dtype=float)[:, None]
        return [ctx.p_future <= limit], 0
