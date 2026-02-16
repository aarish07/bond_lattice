from __future__ import annotations

from scipy.optimize import brentq

from bond_lattice.instrument import Bond
from bond_lattice.rate_tree import BinomialRateTree
from bond_lattice.valuation import BondValuator
from bond_lattice.yield_curve import YieldCurve


class BondAnalytics:
    """Compute OAS, effective duration, and effective convexity.

    Parameters
    ----------
    yield_curve : YieldCurve
        The base yield curve.
    volatility : float
        Annual rate volatility (sigma).
    """

    def __init__(self, yield_curve: YieldCurve, volatility: float) -> None:
        self.yield_curve = yield_curve
        self.volatility = volatility

    def oas(self, bond: Bond, market_price: float) -> float:
        """Compute the Option-Adjusted Spread.

        Finds the constant spread added to every rate in the calibrated tree
        such that the model price equals the market price.

        Parameters
        ----------
        bond : Bond
            The bond to value.
        market_price : float
            Observed market price.

        Returns
        -------
        float
            OAS as a decimal (e.g., 0.005 for 50bp).
        """
        base_tree = BinomialRateTree(self.yield_curve, self.volatility)

        def objective(spread: float) -> float:
            shifted_tree = base_tree.with_spread(spread)
            valuator = BondValuator(shifted_tree)
            return valuator.price(bond) - market_price

        return brentq(objective, -0.50, 0.50, xtol=1e-10)

    def effective_duration(
        self, bond: Bond, delta_y: float = 0.0025
    ) -> float:
        """Compute effective duration via parallel yield curve shifts.

        Duration = (V_minus - V_plus) / (2 * V_0 * delta_y)

        The entire yield curve is shifted and the tree is recalibrated
        for each shifted curve.

        Parameters
        ----------
        bond : Bond
            The bond to analyze.
        delta_y : float
            Parallel shift size in decimal (default 25bp).
        """
        v_0 = self._price_with_curve(bond, self.yield_curve)
        v_plus = self._price_with_curve(bond, self.yield_curve.shifted(delta_y))
        v_minus = self._price_with_curve(bond, self.yield_curve.shifted(-delta_y))
        return (v_minus - v_plus) / (2.0 * v_0 * delta_y)

    def effective_convexity(
        self, bond: Bond, delta_y: float = 0.0025
    ) -> float:
        """Compute effective convexity via parallel yield curve shifts.

        Convexity = (V_plus + V_minus - 2*V_0) / (V_0 * delta_y^2)

        Parameters
        ----------
        bond : Bond
            The bond to analyze.
        delta_y : float
            Parallel shift size in decimal (default 25bp).
        """
        v_0 = self._price_with_curve(bond, self.yield_curve)
        v_plus = self._price_with_curve(bond, self.yield_curve.shifted(delta_y))
        v_minus = self._price_with_curve(bond, self.yield_curve.shifted(-delta_y))
        return (v_plus + v_minus - 2.0 * v_0) / (v_0 * delta_y**2)

    def _price_with_curve(self, bond: Bond, yield_curve: YieldCurve) -> float:
        """Build a tree from the given curve and price the bond."""
        tree = BinomialRateTree(yield_curve, self.volatility)
        valuator = BondValuator(tree)
        return valuator.price(bond)
