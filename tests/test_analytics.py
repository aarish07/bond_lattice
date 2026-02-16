"""Tests for OAS, effective duration, and effective convexity.

Verification using round-trip tests and sanity checks from KWF 1993.
"""

import pytest

from bond_lattice import Bond, BondAnalytics, BondValuator, BinomialRateTree


@pytest.fixture
def analytics(paper_yield_curve, paper_volatility):
    return BondAnalytics(paper_yield_curve, paper_volatility)


class TestOAS:
    def test_round_trip_option_free(self, analytics, paper_rate_tree, option_free_bond):
        """Price a bond, then recover OAS ~ 0."""
        valuator = BondValuator(paper_rate_tree)
        model_price = valuator.price(option_free_bond)
        oas = analytics.oas(option_free_bond, model_price)
        assert oas == pytest.approx(0.0, abs=1e-8)

    def test_round_trip_callable(self, analytics, paper_rate_tree, callable_bond):
        """Price a callable, then recover OAS ~ 0."""
        valuator = BondValuator(paper_rate_tree)
        model_price = valuator.price(callable_bond)
        oas = analytics.oas(callable_bond, model_price)
        assert oas == pytest.approx(0.0, abs=1e-8)

    def test_round_trip_putable(self, analytics, paper_rate_tree, putable_bond):
        """Price a putable, then recover OAS ~ 0."""
        valuator = BondValuator(paper_rate_tree)
        model_price = valuator.price(putable_bond)
        oas = analytics.oas(putable_bond, model_price)
        assert oas == pytest.approx(0.0, abs=1e-8)

    def test_positive_oas_for_cheap_bond(self, analytics, option_free_bond):
        """A bond priced below model value should have positive OAS."""
        oas = analytics.oas(option_free_bond, 101.0)
        assert oas > 0

    def test_negative_oas_for_expensive_bond(self, analytics, option_free_bond):
        """A bond priced above model value should have negative OAS."""
        oas = analytics.oas(option_free_bond, 103.0)
        assert oas < 0

    def test_oas_consistency(self, analytics, paper_yield_curve, paper_volatility, option_free_bond):
        """Pricing with OAS spread should recover the market price."""
        market_price = 101.0
        oas = analytics.oas(option_free_bond, market_price)

        tree = BinomialRateTree(paper_yield_curve, paper_volatility)
        shifted_tree = tree.with_spread(oas)
        valuator = BondValuator(shifted_tree)
        recovered_price = valuator.price(option_free_bond)
        assert recovered_price == pytest.approx(market_price, abs=1e-6)


class TestEffectiveDuration:
    def test_option_free_duration(self, analytics, option_free_bond):
        dur = analytics.effective_duration(option_free_bond)
        # 3-year bond should have duration roughly 2.5-3.0
        assert 2.0 < dur < 3.5

    def test_callable_shorter_duration(self, analytics, option_free_bond, callable_bond):
        """Callable bonds have shorter effective duration."""
        dur_of = analytics.effective_duration(option_free_bond)
        dur_call = analytics.effective_duration(callable_bond)
        assert dur_call < dur_of

    def test_putable_shorter_duration(self, analytics, option_free_bond, putable_bond):
        """Putable bonds have shorter effective duration than option-free."""
        dur_of = analytics.effective_duration(option_free_bond)
        dur_put = analytics.effective_duration(putable_bond)
        assert dur_put < dur_of

    def test_positive_duration(self, analytics, option_free_bond):
        assert analytics.effective_duration(option_free_bond) > 0

    def test_duration_sensitivity_to_shift_size(self, analytics, option_free_bond):
        """Duration should be similar for different small shift sizes."""
        dur_25bp = analytics.effective_duration(option_free_bond, delta_y=0.0025)
        dur_10bp = analytics.effective_duration(option_free_bond, delta_y=0.0010)
        assert dur_25bp == pytest.approx(dur_10bp, rel=0.05)


class TestEffectiveConvexity:
    def test_option_free_positive_convexity(self, analytics, option_free_bond):
        """Option-free bonds have positive convexity."""
        conv = analytics.effective_convexity(option_free_bond)
        assert conv > 0

    def test_callable_lower_convexity(self, analytics, option_free_bond, callable_bond):
        """Callable bonds have lower convexity than option-free."""
        conv_of = analytics.effective_convexity(option_free_bond)
        conv_call = analytics.effective_convexity(callable_bond)
        assert conv_call < conv_of

    def test_putable_convexity(self, analytics, putable_bond):
        """Putable bonds should have positive convexity."""
        conv = analytics.effective_convexity(putable_bond)
        assert conv > 0


class TestDurationConvexityFormulas:
    """Verify the formulas match the paper's definitions."""

    def test_duration_formula(self, paper_yield_curve, paper_volatility, option_free_bond):
        """Manually verify duration = (V- - V+) / (2 * V0 * dy)."""
        delta_y = 0.0025
        analytics = BondAnalytics(paper_yield_curve, paper_volatility)

        tree_base = BinomialRateTree(paper_yield_curve, paper_volatility)
        tree_up = BinomialRateTree(paper_yield_curve.shifted(delta_y), paper_volatility)
        tree_down = BinomialRateTree(paper_yield_curve.shifted(-delta_y), paper_volatility)

        v0 = BondValuator(tree_base).price(option_free_bond)
        v_plus = BondValuator(tree_up).price(option_free_bond)
        v_minus = BondValuator(tree_down).price(option_free_bond)

        expected_dur = (v_minus - v_plus) / (2.0 * v0 * delta_y)
        assert analytics.effective_duration(option_free_bond, delta_y) == pytest.approx(
            expected_dur, rel=1e-10
        )

    def test_convexity_formula(self, paper_yield_curve, paper_volatility, option_free_bond):
        """Manually verify convexity = (V+ + V- - 2*V0) / (V0 * dy^2)."""
        delta_y = 0.0025
        analytics = BondAnalytics(paper_yield_curve, paper_volatility)

        tree_base = BinomialRateTree(paper_yield_curve, paper_volatility)
        tree_up = BinomialRateTree(paper_yield_curve.shifted(delta_y), paper_volatility)
        tree_down = BinomialRateTree(paper_yield_curve.shifted(-delta_y), paper_volatility)

        v0 = BondValuator(tree_base).price(option_free_bond)
        v_plus = BondValuator(tree_up).price(option_free_bond)
        v_minus = BondValuator(tree_down).price(option_free_bond)

        expected_conv = (v_plus + v_minus - 2.0 * v0) / (v0 * delta_y**2)
        assert analytics.effective_convexity(option_free_bond, delta_y) == pytest.approx(
            expected_conv, rel=1e-10
        )
