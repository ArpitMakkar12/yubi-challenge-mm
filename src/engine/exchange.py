from __future__ import annotations

from dataclasses import dataclass

from src.core.types import CancelOrder, NewOrder, Side, Trade
from src.engine.book import LimitOrderBook, RestingOrder
from src.engine.latency import LatencyQueue, Message
from src.engine.ledger import FeeSchedule, Ledger


@dataclass
class LiveOrder:
    order_id: int
    side: Side
    price: int
    remaining: int
    ioc: bool
    cancel_requested: bool = False


class Exchange:
    def __init__(self, fees: FeeSchedule = FeeSchedule()) -> None:
        self.book = LimitOrderBook()
        self.ledger = Ledger(fees)
        self._queue = LatencyQueue()
        self._live: dict[str, dict[int, LiveOrder]] = {}
        self._next_id = 1
        self._trades: list[Trade] = []
        self.post_only_rejects = 0

    def live_orders(self, owner: str) -> dict[int, LiveOrder]:
        return self._live.setdefault(owner, {})

    def open_quantity(self, owner: str, side: Side) -> int:
        return sum(o.remaining for o in self.live_orders(owner).values() if o.side is side)

    def submit(self, owner: str, side: Side, price: int, size: int, ioc: bool, tick: int, latency: int) -> int:
        order_id = self._next_id
        self._next_id += 1
        self.live_orders(owner)[order_id] = LiveOrder(order_id, side, price, size, ioc)
        self._send(NewOrder(order_id, owner, side, price, size, ioc), tick, latency)
        return order_id

    def cancel(self, owner: str, order_id: int, tick: int, latency: int) -> None:
        live = self.live_orders(owner).get(order_id)
        if live is None or live.cancel_requested:
            return
        live.cancel_requested = True
        self._send(CancelOrder(order_id, owner), tick, latency)

    def advance(self, tick: int) -> None:
        while (message := self._queue.pop_due(tick)) is not None:
            self._process(message, tick)

    def drain_trades(self) -> list[Trade]:
        trades, self._trades = self._trades, []
        return trades

    def _send(self, message: Message, tick: int, latency: int) -> None:
        if latency <= 0:
            self._process(message, tick)
        else:
            self._queue.push(tick + latency, message)

    def _process(self, message: Message, tick: int) -> None:
        if isinstance(message, CancelOrder):
            self.book.cancel(message.order_id)
            self.live_orders(message.owner).pop(message.order_id, None)
            return
        live = self.live_orders(message.owner)
        if not message.ioc:
            opposite = self.book.best_price(Side(-message.side))
            if opposite is not None and message.side * (message.price - opposite) >= 0:
                self.post_only_rejects += 1
                live.pop(message.order_id, None)
                return
            self.book.add(RestingOrder(message.order_id, message.owner, message.side, message.price, message.size))
            return
        result = self.book.match(message.owner, message.side, message.price, message.size)
        for order_id in result.self_cancelled:
            live.pop(order_id, None)
        for match in result.matches:
            trade = Trade(tick, match.price, match.size, match.maker, message.owner, message.side,
                          match.maker_order_id, message.order_id)
            self.ledger.apply(trade)
            self._trades.append(trade)
            maker_orders = self.live_orders(match.maker)
            resting = maker_orders[match.maker_order_id]
            resting.remaining -= match.size
            if resting.remaining == 0:
                del maker_orders[match.maker_order_id]
        live.pop(message.order_id, None)
