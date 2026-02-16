from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class Bond:
    """A fixed-coupon bond with optional embedded call/put options.

    Parameters
    ----------
    coupon_rate : float
        Annual coupon rate as a decimal (e.g., 0.0525 for 5.25%).
    maturity : int
        Maturity in years (integer number of periods).
    par : float
        Par (face) value, default 100.
    call_schedule : dict[int, float]
        Maps year -> call price. E.g., {1: 100, 2: 100} means callable
        at par in years 1 and 2.
    put_schedule : dict[int, float]
        Maps year -> put price.
    """

    coupon_rate: float
    maturity: int
    par: float = 100.0
    call_schedule: dict[int, float] = field(default_factory=dict)
    put_schedule: dict[int, float] = field(default_factory=dict)

    @property
    def coupon(self) -> float:
        """Dollar coupon per period."""
        return self.coupon_rate * self.par

    @property
    def is_callable(self) -> bool:
        return len(self.call_schedule) > 0

    @property
    def is_putable(self) -> bool:
        return len(self.put_schedule) > 0
