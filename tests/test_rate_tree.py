"""Tests for binomial interest rate tree calibration.

Verification values from Figures A, B, D, E of KWF 1993.
"""

import numpy as np
import pytest

from bond_lattice import BinomialRateTree, Bond, BondValuator, YieldCurve


class TestCalibratedRates:
    """Verify calibrated tree rates match the paper's figures."""

    def test_time_0_rate(self, paper_rate_tree):
        # The 1-year spot rate: 3.500%
        assert paper_rate_tree.get_rate(0, 0) == pytest.approx(0.035, abs=1e-10)

    def test_time_1_lower_rate(self, paper_rate_tree):
        # Paper Figure D: ~4.074%
        assert paper_rate_tree.get_rate(1, 0) == pytest.approx(0.04074, abs=1e-4)

    def test_time_1_upper_rate(self, paper_rate_tree):
        # Paper Figure D: ~4.976%
        assert paper_rate_tree.get_rate(1, 1) == pytest.approx(0.04976, abs=1e-4)

    def test_time_2_lower_rate(self, paper_rate_tree):
        # Paper Figure E: ~4.530%
        assert paper_rate_tree.get_rate(2, 0) == pytest.approx(0.04530, abs=1e-4)

    def test_time_2_middle_rate(self, paper_rate_tree):
        # Paper Figure E: ~5.532%
        assert paper_rate_tree.get_rate(2, 1) == pytest.approx(0.05532, abs=1e-4)

    def test_time_2_upper_rate(self, paper_rate_tree):
        # Paper Figure E: ~6.757%
        assert paper_rate_tree.get_rate(2, 2) == pytest.approx(0.06757, abs=1e-4)


class TestLognormalSpacing:
    """The ratio between adjacent rates should be exp(2*sigma)."""

    def test_time_1_ratio(self, paper_rate_tree, paper_volatility):
        ratio = paper_rate_tree.get_rate(1, 1) / paper_rate_tree.get_rate(1, 0)
        expected = np.exp(2.0 * paper_volatility)
        assert ratio == pytest.approx(expected, rel=1e-12)

    def test_time_2_ratios(self, paper_rate_tree, paper_volatility):
        expected = np.exp(2.0 * paper_volatility)
        ratio_01 = paper_rate_tree.get_rate(2, 1) / paper_rate_tree.get_rate(2, 0)
        ratio_12 = paper_rate_tree.get_rate(2, 2) / paper_rate_tree.get_rate(2, 1)
        assert ratio_01 == pytest.approx(expected, rel=1e-12)
        assert ratio_12 == pytest.approx(expected, rel=1e-12)


class TestParBondCalibration:
    """Each on-the-run par bond must price at exactly 100 through the tree."""

    @pytest.mark.parametrize("maturity,coupon_rate", [(1, 0.035), (2, 0.040), (3, 0.045)])
    def test_par_bond_prices_at_par(self, paper_rate_tree, maturity, coupon_rate):
        bond = Bond(coupon_rate=coupon_rate, maturity=maturity)
        valuator = BondValuator(paper_rate_tree)
        assert valuator.price(bond) == pytest.approx(100.0, abs=1e-8)


class TestTreeShape:
    def test_number_of_periods(self, paper_rate_tree):
        assert paper_rate_tree.n_periods == 3

    def test_nodes_per_period(self, paper_rate_tree):
        for t in range(paper_rate_tree.n_periods):
            assert len(paper_rate_tree.rates[t]) == t + 1


class TestWithSpread:
    def test_spread_adds_to_all_rates(self, paper_rate_tree):
        spread = 0.005  # 50bp
        shifted = paper_rate_tree.with_spread(spread)
        for t in range(paper_rate_tree.n_periods):
            for j in range(t + 1):
                expected = paper_rate_tree.get_rate(t, j) + spread
                assert shifted.get_rate(t, j) == pytest.approx(expected, abs=1e-15)

    def test_zero_spread_unchanged(self, paper_rate_tree):
        shifted = paper_rate_tree.with_spread(0.0)
        for t in range(paper_rate_tree.n_periods):
            np.testing.assert_array_equal(shifted.rates[t], paper_rate_tree.rates[t])

    def test_spread_does_not_modify_original(self, paper_rate_tree):
        original_rate = paper_rate_tree.get_rate(0, 0)
        _ = paper_rate_tree.with_spread(0.01)
        assert paper_rate_tree.get_rate(0, 0) == original_rate


class TestLargerTree:
    """Test calibration with a longer yield curve."""

    def test_five_year_tree(self):
        maturities = np.array([1, 2, 3, 4, 5])
        par_yields = np.array([0.03, 0.035, 0.04, 0.042, 0.044])
        yc = YieldCurve(maturities, par_yields)
        tree = BinomialRateTree(yc, 0.10)

        assert tree.n_periods == 5
        valuator = BondValuator(tree)

        # All on-the-run par bonds must price at 100
        for i, (m, c) in enumerate(zip(maturities, par_yields)):
            bond = Bond(coupon_rate=c, maturity=m)
            assert valuator.price(bond) == pytest.approx(100.0, abs=1e-7)
