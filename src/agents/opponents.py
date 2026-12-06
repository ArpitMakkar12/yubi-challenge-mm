from __future__ import annotations

import math
from collections.abc import Callable, Sequence

import numpy as np

from src.agents.base import BaseAgent
from src.agents.baselines import valid_book
from src.core.types import NO_QUOTE, FillReport, Quote, QuoteDecision, Side, Snapshot

Signal = Callable[[], float]


def aggress(side: Side, price: float, size: int) -> QuoteDecision:
    quote = Quote(price, size)
    return QuoteDecision(bid=quote, take=True) if side is Side.BUY else QuoteDecision(ask=quote, take=True)


class AnchorLiquidityProvider(BaseAgent):
    def __init__(
        self,
        name: str,
        signal: Signal,
        rng: np.random.Generator,
        half_spread_ticks: int,
        size: int,
        refresh: int,
        presence: float = 1.0,
    ) -> None:
        super().__init__(name)
        self.signal = signal
        self.rng = rng
        self.half_spread_ticks = half_spread_ticks
        self.size = size
        self.refresh = refresh
        self.presence = presence
        self._decision = NO_QUOTE

    def on_tick(self, snapshot: Snapshot, fills: Sequence[FillReport]) -> QuoteDecision:
        if snapshot.tick % self.refresh == 0:
            present = self.rng.random() < self.presence
            noise = self.rng.normal(0.0, 0.7)
            if present:
                unit = snapshot.tick_size
                centre = self.signal() + noise - 0.01 * snapshot.position
                self._decision = QuoteDecision(
                    Quote((centre - self.half_spread_ticks) * unit, self.size),
                    Quote((centre + self.half_spread_ticks) * unit, self.size),
                )
            else:
                self._decision = NO_QUOTE
        return self._decision


class NoiseTrader(BaseAgent):
    def __init__(self, name: str, rng: np.random.Generator, intensity: float, max_size: int = 6) -> None:
        super().__init__(name)
        self.rng = rng
        self.intensity = intensity
        self.max_size = max_size

    def on_tick(self, snapshot: Snapshot, fills: Sequence[FillReport]) -> QuoteDecision:
        arrival, direction, magnitude = self.rng.random(3)
        if arrival >= self.intensity or not valid_book(snapshot):
            return NO_QUOTE
        position_bias = 0.5 - snapshot.position / 400.0
        side = Side.BUY if direction < position_bias else Side.SELL
        touch = snapshot.ask_price if side is Side.BUY else snapshot.bid_price
        return aggress(side, touch + side * 3 * snapshot.tick_size, 1 + int(magnitude * self.max_size))


class ToxicSniper(BaseAgent):
    def __init__(
        self,
        name: str,
        signal: Signal,
        rng: np.random.Generator,
        edge_ticks: float = 2.0,
        noise_ticks: float = 0.5,
        size: int = 8,
    ) -> None:
        super().__init__(name)
        self.signal = signal
        self.rng = rng
        self.edge_ticks = edge_ticks
        self.noise_ticks = noise_ticks
        self.size = size

    def on_tick(self, snapshot: Snapshot, fills: Sequence[FillReport]) -> QuoteDecision:
        estimate = self.signal() + self.rng.normal(0.0, self.noise_ticks)
        if not valid_book(snapshot):
            return NO_QUOTE
        unit = snapshot.tick_size
        if estimate - snapshot.ask_price / unit > self.edge_ticks:
            return aggress(Side.BUY, max(snapshot.ask_price, (estimate - self.edge_ticks) * unit), self.size)
        if snapshot.bid_price / unit - estimate > self.edge_ticks:
            return aggress(Side.SELL, min(snapshot.bid_price, (estimate + self.edge_ticks) * unit), self.size)
        if snapshot.position:
            side = Side.SELL if snapshot.position > 0 else Side.BUY
            touch = snapshot.ask_price if side is Side.BUY else snapshot.bid_price
            if side * (estimate - touch / unit) > -1.0:
                return aggress(side, touch, min(self.size, abs(snapshot.position)))
        return NO_QUOTE


class MomentumSweeper(BaseAgent):
    def __init__(self, name: str, threshold_ticks: float = 4.0, size: int = 10, hold: int = 8) -> None:
        super().__init__(name)
        self.threshold_ticks = threshold_ticks
        self.size = size
        self.hold = hold
        self._average = math.nan
        self._last_entry = -hold

    def on_tick(self, snapshot: Snapshot, fills: Sequence[FillReport]) -> QuoteDecision:
        if not valid_book(snapshot):
            return NO_QUOTE
        unit = snapshot.tick_size
        mid = 0.5 * (snapshot.bid_price + snapshot.ask_price) / unit
        if not math.isfinite(self._average):
            self._average = mid
        impulse = mid - self._average
        self._average += 0.1 * impulse
        if abs(impulse) > self.threshold_ticks:
            side = Side.BUY if impulse > 0 else Side.SELL
            self._last_entry = snapshot.tick
        elif snapshot.position and snapshot.tick - self._last_entry >= self.hold:
            side = Side.SELL if snapshot.position > 0 else Side.BUY
        else:
            return NO_QUOTE
        touch = snapshot.ask_price if side is Side.BUY else snapshot.bid_price
        return aggress(side, touch + side * 5 * unit, self.size)


class PennyJumper(BaseAgent):
    def __init__(self, name: str, size: int = 3, minimum_spread: int = 4) -> None:
        super().__init__(name)
        self.size = size
        self.minimum_spread = minimum_spread

    def on_tick(self, snapshot: Snapshot, fills: Sequence[FillReport]) -> QuoteDecision:
        if not valid_book(snapshot):
            return NO_QUOTE
        unit = snapshot.tick_size
        if (snapshot.ask_price - snapshot.bid_price) / unit < self.minimum_spread:
            return NO_QUOTE
        bid = Quote(snapshot.bid_price + unit, self.size) if snapshot.position < 20 else None
        ask = Quote(snapshot.ask_price - unit, self.size) if snapshot.position > -20 else None
        return QuoteDecision(bid, ask)
