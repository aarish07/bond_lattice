import numpy as np
import pytest

from bond_lattice import BinomialRateTree, Bond, BondValuator, YieldCurve


@pytest.fixture
def paper_maturities():
    """Maturities from Table 1 of KWF 1993."""
    return np.array([1, 2, 3])


@pytest.fixture
def paper_par_yields():
    """Par yields from Table 1 of KWF 1993."""
    return np.array([0.035, 0.040, 0.045])


@pytest.fixture
def paper_yield_curve(paper_maturities, paper_par_yields):
    return YieldCurve(paper_maturities, paper_par_yields)


@pytest.fixture
def paper_volatility():
    """10% volatility assumed in the paper."""
    return 0.10


@pytest.fixture
def paper_rate_tree(paper_yield_curve, paper_volatility):
    return BinomialRateTree(paper_yield_curve, paper_volatility)


@pytest.fixture
def paper_valuator(paper_rate_tree):
    return BondValuator(paper_rate_tree)


@pytest.fixture
def option_free_bond():
    """5.25% coupon, 3-year, option-free bond (Figure F)."""
    return Bond(coupon_rate=0.0525, maturity=3)


@pytest.fixture
def callable_bond():
    """5.25% coupon, 3-year, callable at par in years 1 and 2 (Figure G)."""
    return Bond(coupon_rate=0.0525, maturity=3, call_schedule={1: 100, 2: 100})


@pytest.fixture
def putable_bond():
    """5.25% coupon, 3-year, putable at par in years 1 and 2 (Figure H)."""
    return Bond(coupon_rate=0.0525, maturity=3, put_schedule={1: 100, 2: 100})


@pytest.fixture
def par_bond_3yr():
    """On-the-run 3-year par bond (4.5% coupon)."""
    return Bond(coupon_rate=0.045, maturity=3)
