from __future__ import annotations

import numpy as np

from bond_lattice.instrument import Bond
from bond_lattice.rate_tree import BinomialRateTree


class BondValuator:
    """Price bonds via backward induction on a calibrated rate tree.

    Parameters
    ----------
    rate_tree : BinomialRateTree
        A calibrated binomial interest rate tree.
    """

    def __init__(self, rate_tree: BinomialRateTree) -> None:
        self.tree = rate_tree

    def price(self, bond: Bond) -> float:
        """Price a bond using backward induction.

        Handles option-free, callable, and putable bonds.

        At maturity T: V = par + coupon
        At time t (1..T-1):
          1. discounted = 0.5*(V_up + V_down)/(1+r)
          2. Apply call/put to the ex-coupon value:
             - If callable: discounted = min(discounted, call_price)
             - If putable:  discounted = max(discounted, put_price)
          3. V = coupon + discounted
        At time 0: V = 0.5*(V_up + V_down)/(1+r)

        The coupon is always received; the call/put decision applies to
        the bond's clean (ex-coupon) value. When called, the issuer
        redeems at the call price and the coupon due is still paid.
        """
        T = bond.maturity
        coupon = bond.coupon

        if T > self.tree.n_periods:
            raise ValueError(
                f"Bond maturity ({T}) exceeds tree periods ({self.tree.n_periods})"
            )

        # Terminal values at maturity
        values = np.full(T + 1, bond.par + coupon)

        # Backward induction
        for t in range(T - 1, -1, -1):
            n_nodes = t + 1
            new_values = np.empty(n_nodes)

            for j in range(n_nodes):
                r = self.tree.get_rate(t, j)
                discounted = 0.5 * (values[j + 1] + values[j]) / (1.0 + r)

                # Apply embedded options to ex-coupon value
                if t in bond.call_schedule:
                    discounted = min(discounted, bond.call_schedule[t])
                if t in bond.put_schedule:
                    discounted = max(discounted, bond.put_schedule[t])

                if t > 0:
                    node_value = coupon + discounted
                else:
                    node_value = discounted

                new_values[j] = node_value

            values = new_values

        return values[0]
