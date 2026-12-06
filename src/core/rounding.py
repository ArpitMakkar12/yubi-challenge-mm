from __future__ import annotations

import math
from numbers import Real

from src.core.types import Side

EPSILON = 1e-7


def is_positive_finite(value: object) -> bool:
    if isinstance(value, bool) or not isinstance(value, Real):
        return False
    try:
        number = float(value)
    except OverflowError:
        return False
    return math.isfinite(number) and number > 0.0


def to_ticks(price: float, tick_size: float, side: Side) -> int:
    units = float(price) / tick_size
    if side is Side.BUY:
        return math.floor(units + EPSILON)
    return math.ceil(units - EPSILON)
