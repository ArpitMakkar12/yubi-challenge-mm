from __future__ import annotations

import heapq
from dataclasses import dataclass

from src.core.types import Side


@dataclass
class RestingOrder:
    order_id: int
    owner: str
    side: Side
    price: int
    remaining: int


@dataclass(frozen=True)
class Match:
    maker_order_id: int
    maker: str
    price: int
    size: int


@dataclass(frozen=True)
class MatchResult:
    matches: tuple[Match, ...]
    remaining: int
    self_cancelled: tuple[int, ...]


class LimitOrderBook:
    def __init__(self) -> None:
        self._levels: dict[Side, dict[int, dict[int, RestingOrder]]] = {Side.BUY: {}, Side.SELL: {}}
        self._heaps: dict[Side, list[int]] = {Side.BUY: [], Side.SELL: []}
        self._heaped: dict[Side, set[int]] = {Side.BUY: set(), Side.SELL: set()}
        self._orders: dict[int, RestingOrder] = {}

    def __contains__(self, order_id: int) -> bool:
        return order_id in self._orders

    def orders(self) -> tuple[RestingOrder, ...]:
        return tuple(self._orders.values())

    def best_price(self, side: Side) -> int | None:
        heap = self._heaps[side]
        levels = self._levels[side]
        while heap:
            price = -side * heap[0]
            if price in levels:
                return price
            heapq.heappop(heap)
            self._heaped[side].discard(price)
        return None

    def best_excluding(self, side: Side, owner: str) -> tuple[int, int] | None:
        levels = self._levels[side]
        top = self.best_price(side)
        if top is None:
            return None
        size = sum(o.remaining for o in levels[top].values() if o.owner != owner)
        if size:
            return top, size
        for price in sorted(levels, reverse=side is Side.BUY):
            size = sum(o.remaining for o in levels[price].values() if o.owner != owner)
            if size:
                return price, size
        return None

    def add(self, order: RestingOrder) -> None:
        if order.remaining <= 0:
            raise ValueError("resting size must be positive")
        if order.order_id in self._orders:
            raise ValueError("duplicate order id")
        opposite = self.best_price(Side(-order.side))
        if opposite is not None and order.side * (order.price - opposite) >= 0:
            raise ValueError("resting order would cross the book")
        self._levels[order.side].setdefault(order.price, {})[order.order_id] = order
        self._orders[order.order_id] = order
        if order.price not in self._heaped[order.side]:
            heapq.heappush(self._heaps[order.side], -order.side * order.price)
            self._heaped[order.side].add(order.price)

    def cancel(self, order_id: int) -> bool:
        order = self._orders.pop(order_id, None)
        if order is None:
            return False
        level = self._levels[order.side][order.price]
        del level[order_id]
        if not level:
            del self._levels[order.side][order.price]
        return True

    def match(self, owner: str, side: Side, limit_price: int, size: int) -> MatchResult:
        opposite = Side(-side)
        matches: list[Match] = []
        self_cancelled: list[int] = []
        remaining = size
        while remaining > 0:
            price = self.best_price(opposite)
            if price is None or side * (limit_price - price) < 0:
                break
            maker = next(iter(self._levels[opposite][price].values()))
            if maker.owner == owner:
                self.cancel(maker.order_id)
                self_cancelled.append(maker.order_id)
                continue
            traded = min(remaining, maker.remaining)
            maker.remaining -= traded
            remaining -= traded
            matches.append(Match(maker.order_id, maker.owner, price, traded))
            if maker.remaining == 0:
                self.cancel(maker.order_id)
        return MatchResult(tuple(matches), remaining, tuple(self_cancelled))
