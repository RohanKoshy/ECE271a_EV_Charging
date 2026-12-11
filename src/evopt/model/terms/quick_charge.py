"""Charge quickly: u_QC of Lee et al., "Adaptive Charging Networks" (arXiv 2012.02636), Sec. V-B.

    u_QC(r) = sum_t (T - t + 1) / T * sum_i r_i(t),   t = 1..T

The reward for a kWh falls linearly over the horizon, so energy is delivered as early as the
limits allow, which frees capacity for later arrivals. It is a utility (to be maximized), so the
cost returned is -dt * u_QC, in kWh-weighted units rather than USD. This is the same function as
adacharge.quick_charge in the authors' code.

The ACN baseline is the paper's ASA-QC objective, U_QC = u_QC + 1e-12 * u_ES (Sec. VI-C), with
the base constraints of model/problem.py ((5a)-(5c), and one site limit in place of the
three-phase limits (5d)). Select it in a config, in any existing setup (hindsight = offline,
online = sim/online_mpc.py):

    model:
      terms:
        quick_charge: {}
        equal_sharing: {eps: 1.0e-12}

See configs/experiments/acn_offline.yaml and acn_online.yaml.

T is the length of the problem being solved (in the online loop, the current window), as in the
paper, where OPT has no notion of the current time.
"""
import numpy as np

from evopt.model.terms.base import Term
from evopt.registry import TERMS


@TERMS.register("quick_charge")
class QuickCharge(Term):
    def __init__(self, weight=1.0):
        self.weight = weight

    def build(self, ctx):
        T = ctx.site.n_slots
        w = (T - np.arange(T)) / T          # (T - t + 1) / T with t counted from 1
        return [], -self.weight * ctx.site.dt * (w @ ctx.fleet_kw)
