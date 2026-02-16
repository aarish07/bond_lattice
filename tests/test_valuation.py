"""Tests for bond valuation via backward induction.

Verification values from Figures F, G, H of KWF 1993.
"""

import pytest

from bond_lattice import Bond, BondValuator


class TestOptionFreeBond:
    """Figure F: option-free 5.25% coupon, 3-year bond."""

    def test_price(self, paper_valuator, option_free_bond):
        # Paper Figure F: approximately $102.075
        price = paper_valuator.price(option_free_bond)
        assert price == pytest.approx(102.075, abs=0.05)

    def test_above_par(self, paper_valuator, option_free_bond):
        """A bond with coupon > yield should price above par."""
        assert paper_valuator.price(option_free_bond) > 100.0


class TestCallableBond:
    """Figure G: callable 5.25% coupon, 3-year, callable at par years 1&2."""

    def test_price(self, paper_valuator, callable_bond):
        price = paper_valuator.price(callable_bond)
        # Callable should be below option-free but reasonable
        assert 100.0 < price < 103.0

    def test_callable_leq_option_free(self, paper_valuator, option_free_bond, callable_bond):
        """Callable bond value <= option-free bond value."""
        assert paper_valuator.price(callable_bond) <= paper_valuator.price(option_free_bond)

    def test_call_option_value_positive(self, paper_valuator, option_free_bond, callable_bond):
        call_value = paper_valuator.price(option_free_bond) - paper_valuator.price(callable_bond)
        assert call_value > 0


class TestPutableBond:
    """Figure H: putable 5.25% coupon, 3-year, putable at par years 1&2."""

    def test_price(self, paper_valuator, putable_bond):
        price = paper_valuator.price(putable_bond)
        assert price > 100.0

    def test_putable_geq_option_free(self, paper_valuator, option_free_bond, putable_bond):
        """Putable bond value >= option-free bond value."""
        assert paper_valuator.price(putable_bond) >= paper_valuator.price(option_free_bond)

    def test_put_option_value_positive(self, paper_valuator, option_free_bond, putable_bond):
        put_value = paper_valuator.price(putable_bond) - paper_valuator.price(option_free_bond)
        assert put_value > 0


class TestOptionRelationships:
    """Verify fundamental option pricing relationships."""

    def test_value_ordering(self, paper_valuator, option_free_bond, callable_bond, putable_bond):
        """callable <= option-free <= putable."""
        v_call = paper_valuator.price(callable_bond)
        v_of = paper_valuator.price(option_free_bond)
        v_put = paper_valuator.price(putable_bond)
        assert v_call <= v_of <= v_put

    def test_deep_in_the_money_call(self, paper_rate_tree):
        """A high-coupon callable bond should be called at every opportunity."""
        bond = Bond(coupon_rate=0.20, maturity=3, call_schedule={1: 100, 2: 100})
        valuator = BondValuator(paper_rate_tree)
        price = valuator.price(bond)
        # Even with high coupon, callable at par limits upside
        assert price < 130.0

    def test_deep_out_of_money_put(self, paper_rate_tree):
        """A high-coupon putable bond — put is worthless, equals option-free."""
        bond_of = Bond(coupon_rate=0.20, maturity=3)
        bond_put = Bond(coupon_rate=0.20, maturity=3, put_schedule={1: 100, 2: 100})
        valuator = BondValuator(paper_rate_tree)
        # Put at 100 is deep out-of-money for a bond worth well above par
        assert valuator.price(bond_put) == pytest.approx(valuator.price(bond_of), abs=1e-10)


class TestParBondPricing:
    def test_par_bond_at_par(self, paper_valuator, par_bond_3yr):
        assert paper_valuator.price(par_bond_3yr) == pytest.approx(100.0, abs=1e-8)


class TestMaturityMismatch:
    def test_maturity_exceeds_tree(self, paper_rate_tree):
        bond = Bond(coupon_rate=0.05, maturity=5)
        valuator = BondValuator(paper_rate_tree)
        with pytest.raises(ValueError, match="exceeds tree periods"):
            valuator.price(bond)
