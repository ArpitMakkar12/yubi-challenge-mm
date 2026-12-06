from __future__ import annotations

import math
from collections.abc import Sequence

from src.agents.base import BaseAgent
from src.core.types import NO_QUOTE, FillReport, Quote, QuoteDecision, Snapshot


def valid_book(snapshot: Snapshot) -> bool:
    bid, ask = snapshot.bid_price, snapshot.ask_price
    return math.isfinite(bid) and math.isfinite(ask) and 0.0 < bid < ask


class FixedSpreadMarketMaker(BaseAgent):
    def __init__(self, name: str = "fixed_spread", half_spread_ticks: float = 3.087, size: int = 9) -> None:
        super().__init__(name)
        self.half_spread_ticks = half_spread_ticks
        self.size = size

    def on_tick(self, snapshot: Snapshot, fills: Sequence[FillReport]) -> QuoteDecision:
        if not valid_book(snapshot):
            return NO_QUOTE
        mid = 0.5 * (snapshot.bid_price + snapshot.ask_price)
        offset = self.half_spread_ticks * snapshot.tick_size
        return QuoteDecision(Quote(mid - offset, self.size), Quote(mid + offset, self.size))


class InventorySkewMarketMaker(BaseAgent):
    def __init__(
        self,
        name: str = "inventory_skew",
        half_spread_ticks: float = 4.433,
        skew_ticks_per_lot: float = 0.252,
        size: int = 3,
    ) -> None:
        super().__init__(name)
        self.half_spread_ticks = half_spread_ticks
        self.skew_ticks_per_lot = skew_ticks_per_lot
        self.size = size

    def on_tick(self, snapshot: Snapshot, fills: Sequence[FillReport]) -> QuoteDecision:
        if not valid_book(snapshot):
            return NO_QUOTE
        tick = snapshot.tick_size
        mid = 0.5 * (snapshot.bid_price + snapshot.ask_price)
        centre = mid - snapshot.position * self.skew_ticks_per_lot * tick
        offset = self.half_spread_ticks * tick
        return QuoteDecision(Quote(centre - offset, self.size), Quote(centre + offset, self.size))
