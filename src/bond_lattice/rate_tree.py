from __future__ import annotations

import copy

import numpy as np
from scipy.optimize import brentq

from bond_lattice.yield_curve import YieldCurve


class BinomialRateTree:
    """Lognormal binomial interest rate tree calibrated to on-the-run par bonds.

    At each time step t, there are t+1 nodes with short rates:
        r(t, j) = r_low(t) * exp(2 * j * sigma)   for j = 0, 1, ..., t

    The tree is calibrated so that each on-the-run par bond prices at exactly
    100 when valued via backward induction through the tree.

    Parameters
    ----------
    yield_curve : YieldCurve
        Yield curve with par yields, spot rates, and forward rates.
    volatility : float
        Annual rate volatility (sigma), e.g. 0.10 for 10%.
    """

    def __init__(self, yield_curve: YieldCurve, volatility: float) -> None:
        self.yield_curve = yield_curve
        self.volatility = volatility
        self.n_periods = len(yield_curve.maturities)
        self.rates: list[np.ndarray] = []
        self._calibrate()

    def _calibrate(self) -> None:
        """Calibrate the tree period by period."""
        # Period 0: the 1-year spot rate
        self.rates = [np.array([self.yield_curve.spot_rates[0]])]

        # Period t (for t = 1, ..., n_periods - 1)
        for t in range(1, self.n_periods):
            r_low = self._calibrate_period(t)
            rates_t = r_low * np.exp(
                2.0 * np.arange(t + 1) * self.volatility
            )
            self.rates.append(rates_t)

    def _calibrate_period(self, t: int) -> float:
        """Find r_low for period t so that the (t+1)-year par bond prices at 100.

        Uses Brent's method for root-finding.
        """

        def objective(r_low: float) -> float:
            return self._price_par_bond(t, r_low) - 100.0

        return brentq(objective, 1e-8, 1.0, xtol=1e-12)

    def _price_par_bond(self, t: int, r_low: float) -> float:
        """Price a par bond maturing at time t+1 using the tree.

        The par bond has maturity = t+1 years and coupon = par_yield[t] * 100.
        Rates for periods 0..t-1 are already calibrated; period t uses trial r_low.
        """
        maturity = t + 1
        coupon = self.yield_curve.par_yields[t] * 100.0

        # Trial rates for period t
        trial_rates = r_low * np.exp(
            2.0 * np.arange(t + 1) * self.volatility
        )

        # Terminal values at maturity: par + coupon
        values = np.full(maturity + 1, 100.0 + coupon)

        # Backward induction from period t down to 0
        for k in range(t, -1, -1):
            rates_k = trial_rates if k == t else self.rates[k]
            n_nodes = k + 1
            new_values = np.empty(n_nodes)

            for j in range(n_nodes):
                discounted = (
                    0.5 * (values[j + 1] + values[j]) / (1.0 + rates_k[j])
                )
                new_values[j] = discounted if k == 0 else coupon + discounted

            values = new_values

        return values[0]

    def get_rate(self, t: int, j: int) -> float:
        """Get the short rate at time step t, node j (j=0 is lowest)."""
        return self.rates[t][j]

    def with_spread(self, spread: float) -> BinomialRateTree:
        """Return a copy of this tree with a constant spread added to all rates.

        Used for OAS computation. Does NOT recalibrate.
        """
        new_tree = copy.copy(self)
        new_tree.rates = [rates + spread for rates in self.rates]
        return new_tree
