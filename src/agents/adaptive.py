from __future__ import annotations

import math
from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass

from src.agents.base import BaseAgent
from src.agents.baselines import valid_book
from src.core.types import NO_QUOTE, FillReport, Quote, QuoteDecision, Side, Snapshot


@dataclass(frozen=True)
class AdaptiveConfig:
    base_half_spread: float = 2.448
    volatility_coefficient: float = 1.076
    toxicity_coefficient: float = 0.709
    inventory_skew: float = 0.106
    trend_coefficient: float = 0.08
    microprice_weight: float = 0.35
    markout_horizon: int = 3
    toxicity_alpha: float = 0.25
    toxicity_decay: float = 0.96
    volatility_alpha: float = 0.06
    fast_alpha: float = 0.3
    slow_alpha: float = 0.05
    shock_sigmas: float = 4.0
    shock_minimum: float = 6.0
    shock_cooldown: int = 6
    flow_alpha: float = 0.35
    flow_threshold: float = 0.25
    flow_widening: float = 0.449
    flow_shift: float = 0.25
    pull_threshold: float = 0.65
    flow_cooldown_ticks: int = 3
    reducing_discount: float = 0.15
    toxicity_size_throttle: float = 1.155
    size: int = 10
    soft_position: int = 35
    glitch_ticks: float = 300.0
    glitch_confirmations: int = 3

    def __post_init__(self) -> None:
        if (
            self.flow_shift < 0.0
            or self.toxicity_coefficient < 0.0
            or self.toxicity_size_throttle < 0.0
            or self.flow_widening < 0.0
            or self.inventory_skew <= 0.0
            or self.flow_cooldown_ticks < 0
        ):
            raise ValueError("invalid sign constraint in AdaptiveConfig")


class ToxicityAdaptiveMarketMaker(BaseAgent):
    def __init__(self, name: str = "toxicity_adaptive", config: AdaptiveConfig = AdaptiveConfig()) -> None:
        super().__init__(name)
        self.config = config
        self.variance = 1.0
        self.fast: float | None = None
        self.slow: float | None = None
        self.last_mid: float | None = None
        self.cooldown = 0
        self.suspect_ticks = 0
        self.d_flow = 0.0
        self._previous_touch: tuple[float, int, float, int] | None = None
        self.toxicity = {Side.BUY: 0.0, Side.SELL: 0.0}
        self.flow_cooldown = {Side.BUY: 0, Side.SELL: 0}
        self._pending: deque[tuple[int, Side, float]] = deque()

    def on_tick(self, snapshot: Snapshot, fills: Sequence[FillReport]) -> QuoteDecision:
        unit = snapshot.tick_size
        for fill in fills:
            if fill.is_maker and math.isfinite(fill.price):
                self._pending.append((fill.tick, fill.side, fill.price / unit))
        if not valid_book(snapshot):
            return NO_QUOTE
        bid = snapshot.bid_price / unit
        ask = snapshot.ask_price / unit
        mid = 0.5 * (bid + ask)
        if not self._accept(mid):
            return NO_QUOTE
        self._update_flow(bid, snapshot.bid_size, ask, snapshot.ask_size, snapshot.signed_volume)
        self._update_market_state(mid)
        self._update_toxicity(snapshot.tick, mid)
        return self._quote(snapshot, bid, ask, mid)

    def _accept(self, mid: float) -> bool:
        if self.last_mid is None or abs(mid - self.last_mid) <= self.config.glitch_ticks:
            self.suspect_ticks = 0
            return True
        self.suspect_ticks += 1
        if self.suspect_ticks < self.config.glitch_confirmations:
            return False
        self.suspect_ticks = 0
        self.last_mid = None
        self._previous_touch = None
        self.d_flow = 0.0
        self.flow_cooldown = {Side.BUY: 0, Side.SELL: 0}
        self._pending.clear()
        return True

    def _update_flow(self, bid: float, bid_size: int, ask: float, ask_size: int, signed_volume: int) -> None:
        for side in self.flow_cooldown:
            if self.flow_cooldown[side] > 0:
                self.flow_cooldown[side] -= 1
        previous, self._previous_touch = self._previous_touch, (bid, bid_size, ask, ask_size)
        if previous is None:
            return
        old_bid, old_bid_size, old_ask, old_ask_size = previous
        imbalance = (
            (bid_size if bid >= old_bid else 0)
            - (old_bid_size if bid <= old_bid else 0)
            - (ask_size if ask <= old_ask else 0)
            + (old_ask_size if ask >= old_ask else 0)
        )
        depth = bid_size + old_bid_size + ask_size + old_ask_size
        book_flow = max(-1.0, min(1.0, 2.0 * imbalance / depth)) if depth > 0 else 0.0
        trade_flow = signed_volume / (abs(signed_volume) + self.config.size)
        self.d_flow += self.config.flow_alpha * (0.5 * (book_flow + trade_flow) - self.d_flow)
        if -self.d_flow > self.config.pull_threshold:
            self.flow_cooldown[Side.BUY] = self.config.flow_cooldown_ticks
        if self.d_flow > self.config.pull_threshold:
            self.flow_cooldown[Side.SELL] = self.config.flow_cooldown_ticks

    def _update_market_state(self, mid: float) -> None:
        cfg = self.config
        if self.cooldown:
            self.cooldown -= 1
        if self.last_mid is None:
            self.fast = self.slow = mid
        else:
            move = mid - self.last_mid
            if abs(move) > max(cfg.shock_minimum, cfg.shock_sigmas * math.sqrt(self.variance)):
                self.cooldown = cfg.shock_cooldown
            self.variance += cfg.volatility_alpha * (min(move * move, 100.0) - self.variance)
            self.fast += cfg.fast_alpha * (mid - self.fast)
            self.slow += cfg.slow_alpha * (mid - self.slow)
        self.last_mid = mid

    def _update_toxicity(self, tick: int, mid: float) -> None:
        cfg = self.config
        for side in self.toxicity:
            self.toxicity[side] *= cfg.toxicity_decay
        while self._pending and tick - self._pending[0][0] >= cfg.markout_horizon:
            _, side, price = self._pending.popleft()
            adverse = max(0.0, side * (price - mid))
            self.toxicity[side] += cfg.toxicity_alpha * (min(adverse, 20.0) - self.toxicity[side])

    def _quote(self, snapshot: Snapshot, bid: float, ask: float, mid: float) -> QuoteDecision:
        cfg = self.config
        unit = snapshot.tick_size
        position = snapshot.position
        depth = snapshot.bid_size + snapshot.ask_size
        micro = (bid * snapshot.ask_size + ask * snapshot.bid_size) / depth if depth > 0 else mid
        sigma = math.sqrt(self.variance)
        trend = max(-10.0, min(10.0, self.fast - self.slow))
        fair = (
            mid
            + cfg.microprice_weight * (micro - mid)
            + cfg.trend_coefficient * trend
            + cfg.flow_shift * self.d_flow
        )
        centre = fair - cfg.inventory_skew * position * max(1.0, sigma)
        base = cfg.base_half_spread + cfg.volatility_coefficient * sigma
        mean_toxicity = 0.5 * (self.toxicity[Side.BUY] + self.toxicity[Side.SELL])
        quotes: dict[Side, Quote | None] = {}
        for side, touch in ((Side.BUY, ask), (Side.SELL, bid)):
            reducing = side * position < 0
            pressure = max(0.0, -side * self.d_flow - cfg.flow_threshold)
            side_toxicity = self.toxicity[side]
            penalty = cfg.toxicity_coefficient * side_toxicity + cfg.flow_widening * pressure
            if reducing:
                penalty *= cfg.reducing_discount
            price = centre - side * (base + penalty)
            price = min(price, touch - 1.0) if side is Side.BUY else max(price, touch + 1.0)
            inventory_room = 1.0 - max(0, side * position) / cfg.soft_position
            regime_toxicity = max(side_toxicity, mean_toxicity)
            throttle = 1.0 if reducing else 1.0 + cfg.toxicity_size_throttle * regime_toxicity
            if inventory_room <= 0.0:
                size = 0
            else:
                size = max(1, int(cfg.size * inventory_room / throttle))
            exposed = (-side * self.d_flow > cfg.pull_threshold) or (self.flow_cooldown[side] > 0)
            if (self.cooldown and side * position >= 0) or (exposed and not reducing):
                size = 0
            quotes[side] = Quote(price * unit, size) if size > 0 and price > 0 else None
        return QuoteDecision(quotes[Side.BUY], quotes[Side.SELL])