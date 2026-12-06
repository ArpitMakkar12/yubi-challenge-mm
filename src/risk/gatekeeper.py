from __future__ import annotations

import math
from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass

from src.core.rounding import is_positive_finite, to_ticks
from src.core.types import Quote, QuoteDecision, Side
from src.engine.exchange import LiveOrder


@dataclass(frozen=True)
class RiskLimits:
    max_position: int = 50
    max_order_size: int = 10
    collar_ticks: int = 100
    max_drawdown: float = 50.0


@dataclass(frozen=True)
class Instruction:
    side: Side
    price: int
    size: int
    ioc: bool


@dataclass(frozen=True)
class RiskPlan:
    cancels: tuple[int, ...]
    orders: tuple[Instruction, ...]


class RiskGatekeeper:
    def __init__(self, limits: RiskLimits, tick_size: float) -> None:
        self.limits = limits
        self.tick_size = tick_size
        self.peak_equity = 0.0
        self.killed = False
        self.rejections: Counter[str] = Counter()

    def observe_equity(self, equity: float) -> None:
        self.peak_equity = max(self.peak_equity, equity)
        if self.peak_equity - equity > self.limits.max_drawdown:
            self.killed = True

    def review(self, decision: object, position: int, live: Mapping[int, LiveOrder], reference: float) -> RiskPlan:
        if not isinstance(decision, QuoteDecision):
            self.rejections["malformed"] += 1
            decision = QuoteDecision()
        take = decision.take is True
        bid = self._normalise(decision.bid, Side.BUY, reference)
        ask = self._normalise(decision.ask, Side.SELL, reference)
        if bid is not None and ask is not None and bid[0] >= ask[0]:
            self.rejections["crossed"] += 1
            bid = ask = None
        cancels: list[int] = []
        orders: list[Instruction] = []
        for side, target in ((Side.BUY, bid), (Side.SELL, ask)):
            self._plan_side(side, target, take, position, live, cancels, orders)
        return RiskPlan(tuple(cancels), tuple(orders))

    def _normalise(self, quote: object, side: Side, reference: float) -> tuple[int, int] | None:
        if quote is None:
            return None
        if not isinstance(quote, Quote) or not is_positive_finite(quote.price) or not is_positive_finite(quote.size):
            self.rejections["invalid"] += 1
            return None
        if int(quote.size) != quote.size:
            self.rejections["invalid"] += 1
            return None
        if not math.isfinite(reference):
            self.rejections["no_reference"] += 1
            return None
        units = float(quote.price) / self.tick_size
        if not math.isfinite(units) or abs(units - reference) > self.limits.collar_ticks:
            self.rejections["collar"] += 1
            return None
        price = to_ticks(quote.price, self.tick_size, side)
        if price <= 0:
            self.rejections["invalid"] += 1
            return None
        return price, min(int(quote.size), self.limits.max_order_size)

    def _plan_side(
        self,
        side: Side,
        target: tuple[int, int] | None,
        take: bool,
        position: int,
        live: Mapping[int, LiveOrder],
        cancels: list[int],
        orders: list[Instruction],
    ) -> None:
        working = [o for o in live.values() if o.side is side]
        exposure = sum(o.remaining for o in working)
        signed_position = side * position
        if self.killed:
            capacity = -signed_position - exposure
        else:
            capacity = self.limits.max_position - signed_position - exposure
        keep: LiveOrder | None = None
        if target is not None and not take:
            for order in working:
                if not order.cancel_requested and order.price == target[0] and order.remaining <= target[1]:
                    keep = order
                    break
        if self.killed and keep is not None and exposure > max(0, -signed_position):
            keep = None
        cancels.extend(o.order_id for o in working if o is not keep and not o.cancel_requested)
        if target is None or keep is not None:
            return
        size = min(target[1], capacity)
        if size <= 0:
            self.rejections["kill_switch" if self.killed else "position_limit"] += 1
            return
        orders.append(Instruction(side, target[0], size, take))
