from __future__ import annotations

import numpy as np


class YieldCurve:
    """Bootstrap spot rates from par yields and derive forward rates.

    Parameters
    ----------
    maturities : array-like
        Integer maturities in years, e.g. [1, 2, 3].
    par_yields : array-like
        Par yield rates as decimals, e.g. [0.035, 0.04, 0.045].
    """

    def __init__(
        self,
        maturities: np.ndarray | list[int],
        par_yields: np.ndarray | list[float],
    ) -> None:
        self.maturities = np.asarray(maturities, dtype=int)
        self.par_yields = np.asarray(par_yields, dtype=float)

        if len(self.maturities) != len(self.par_yields):
            raise ValueError("maturities and par_yields must have the same length")
        if not np.all(np.diff(self.maturities) > 0):
            raise ValueError("maturities must be strictly increasing")

        self.spot_rates = self._bootstrap_spot_rates()
        self.forward_rates = self._compute_forward_rates()

    def _bootstrap_spot_rates(self) -> np.ndarray:
        """Bootstrap spot rates from par yields.

        For maturity T with par yield c_T and known spot rates s(1)..s(T-1):
            s(T) = [(1 + c_T) / (1 - c_T * PV_annuity)]^(1/T) - 1
        where PV_annuity = sum_{t=1}^{T-1} 1/(1+s(t))^t
        """
        n = len(self.maturities)
        spots = np.empty(n)

        # First spot rate equals first par yield (single-period instrument)
        spots[0] = self.par_yields[0]

        for i in range(1, n):
            c = self.par_yields[i]
            t = self.maturities[i]

            # PV of coupon annuity using already-known spot rates
            pv_annuity = 0.0
            for j in range(i):
                t_j = self.maturities[j]
                pv_annuity += 1.0 / (1.0 + spots[j]) ** t_j

            # Solve for s(T): (1+s)^T = (1+c) / (1 - c * PV_annuity)
            spots[i] = ((1.0 + c) / (1.0 - c * pv_annuity)) ** (1.0 / t) - 1.0

        return spots

    def _compute_forward_rates(self) -> np.ndarray:
        """Derive 1-period forward rates from spot rates.

        f(0,1) = s(1)
        f(t, t+1) = [(1+s(t+1))^(t+1) / (1+s(t))^t] - 1
        """
        n = len(self.maturities)
        forwards = np.empty(n)

        forwards[0] = self.spot_rates[0]

        for i in range(1, n):
            t_prev = self.maturities[i - 1]
            t_curr = self.maturities[i]
            forwards[i] = (
                (1.0 + self.spot_rates[i]) ** t_curr
                / (1.0 + self.spot_rates[i - 1]) ** t_prev
            ) - 1.0

        return forwards

    def shifted(self, delta: float) -> YieldCurve:
        """Return a new YieldCurve with all par yields shifted by delta.

        Parameters
        ----------
        delta : float
            Parallel shift in decimal (e.g., 0.0025 for +25bp).
        """
        return YieldCurve(self.maturities, self.par_yields + delta)
