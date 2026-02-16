"""Tests for yield curve bootstrapping and forward rates.

Verification values from Table 1 and Table A of KWF 1993.
"""

import numpy as np
import pytest

from bond_lattice import YieldCurve


class TestSpotRates:
    """Verify bootstrapped spot rates match the paper's Table 1."""

    def test_spot_rate_year_1(self, paper_yield_curve):
        assert paper_yield_curve.spot_rates[0] == pytest.approx(0.035, abs=1e-10)

    def test_spot_rate_year_2(self, paper_yield_curve):
        # Paper: 4.010%
        assert paper_yield_curve.spot_rates[1] == pytest.approx(0.04010, abs=1e-4)

    def test_spot_rate_year_3(self, paper_yield_curve):
        # Paper: 4.531%
        assert paper_yield_curve.spot_rates[2] == pytest.approx(0.04531, abs=1e-4)

    def test_spot_rates_increasing(self, paper_yield_curve):
        """Spot rates should be increasing for an upward-sloping yield curve."""
        diffs = np.diff(paper_yield_curve.spot_rates)
        assert np.all(diffs > 0)


class TestForwardRates:
    """Verify derived forward rates match the paper's Table A."""

    def test_forward_rate_year_0(self, paper_yield_curve):
        # First forward rate equals the 1-year spot rate
        assert paper_yield_curve.forward_rates[0] == pytest.approx(0.035, abs=1e-10)

    def test_forward_rate_year_1(self, paper_yield_curve):
        # Paper: 4.5138% (small rounding differences possible)
        assert paper_yield_curve.forward_rates[1] == pytest.approx(0.04523, abs=2e-4)

    def test_forward_rate_year_2(self, paper_yield_curve):
        # Paper: 5.5805%
        assert paper_yield_curve.forward_rates[2] == pytest.approx(0.05580, abs=2e-4)

    def test_forward_rates_increasing(self, paper_yield_curve):
        diffs = np.diff(paper_yield_curve.forward_rates)
        assert np.all(diffs > 0)


class TestParBondRepricing:
    """Par bonds must price at exactly 100 using the bootstrapped spot rates."""

    @pytest.mark.parametrize("i", [0, 1, 2])
    def test_par_bond_at_par(self, paper_yield_curve, i):
        c = paper_yield_curve.par_yields[i]
        t = paper_yield_curve.maturities[i]
        spots = paper_yield_curve.spot_rates

        # PV of coupon stream + par
        pv = sum(c * 100 / (1 + spots[k]) ** paper_yield_curve.maturities[k] for k in range(i))
        pv += (100 + c * 100) / (1 + spots[i]) ** t
        assert pv == pytest.approx(100.0, abs=1e-10)


class TestShiftedCurve:
    def test_shifted_par_yields(self, paper_yield_curve):
        shifted = paper_yield_curve.shifted(0.0025)
        expected = paper_yield_curve.par_yields + 0.0025
        np.testing.assert_array_almost_equal(shifted.par_yields, expected, decimal=10)

    def test_shifted_spot_rates_increase(self, paper_yield_curve):
        shifted = paper_yield_curve.shifted(0.0025)
        assert np.all(shifted.spot_rates > paper_yield_curve.spot_rates)

    def test_negative_shift(self, paper_yield_curve):
        shifted = paper_yield_curve.shifted(-0.0025)
        assert np.all(shifted.spot_rates < paper_yield_curve.spot_rates)


class TestEdgeCases:
    def test_single_maturity(self):
        yc = YieldCurve([1], [0.05])
        assert yc.spot_rates[0] == pytest.approx(0.05)
        assert yc.forward_rates[0] == pytest.approx(0.05)

    def test_mismatched_lengths_raises(self):
        with pytest.raises(ValueError, match="same length"):
            YieldCurve([1, 2], [0.05])

    def test_non_increasing_maturities_raises(self):
        with pytest.raises(ValueError, match="strictly increasing"):
            YieldCurve([2, 1], [0.05, 0.04])
