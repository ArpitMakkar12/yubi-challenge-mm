from __future__ import annotations

import pytest

from src.core.rounding import to_ticks
from src.core.types import Side, Trade
from src.core.rng import make_rng
from src.engine.book import LimitOrderBook, RestingOrder
from src.engine.exchange import Exchange
from src.engine.ledger import FeeSchedule, Ledger


def resting(order_id: int, side: Side, price: int, size: int, owner: str = "") -> RestingOrder:
    return RestingOrder(order_id, owner or f"o{order_id}", side, price, size)


def test_price_then_time_priority() -> None:
    book = LimitOrderBook()
    book.add(resting(1, Side.SELL, 101, 5))
    book.add(resting(2, Side.SELL, 100, 5))
    book.add(resting(3, Side.SELL, 100, 5))
    result = book.match("taker", Side.BUY, 101, 12)
    assert [(m.maker_order_id, m.price, m.size) for m in result.matches] == [(2, 100, 5), (3, 100, 5), (1, 101, 2)]
    assert result.remaining == 0


def test_partial_fill_keeps_queue_priority() -> None:
    book = LimitOrderBook()
    book.add(resting(1, Side.BUY, 99, 5))
    book.add(resting(2, Side.BUY, 99, 5))
    book.match("taker", Side.SELL, 99, 2)
    result = book.match("taker", Side.SELL, 99, 4)
    assert [(m.maker_order_id, m.size) for m in result.matches] == [(1, 3), (2, 1)]


def test_limit_price_is_respected() -> None:
    book = LimitOrderBook()
    book.add(resting(1, Side.SELL, 105, 5))
    result = book.match("taker", Side.BUY, 104, 5)
    assert result.matches == () and result.remaining == 5


def test_cancel_and_level_reuse() -> None:
    book = LimitOrderBook()
    book.add(resting(1, Side.BUY, 99, 5))
    book.add(resting(2, Side.BUY, 98, 5))
    assert book.cancel(1) and not book.cancel(1)
    assert book.best_price(Side.BUY) == 98
    book.add(resting(3, Side.BUY, 99, 1))
    assert book.best_price(Side.BUY) == 99


def test_self_trade_prevention_cancels_resting_order() -> None:
    book = LimitOrderBook()
    book.add(resting(1, Side.SELL, 100, 5, "me"))
    book.add(resting(2, Side.SELL, 101, 5, "other"))
    result = book.match("me", Side.BUY, 101, 3)
    assert result.self_cancelled == (1,)
    assert [m.maker for m in result.matches] == ["other"]


def test_book_rejects_crossing_duplicate_and_empty_orders() -> None:
    book = LimitOrderBook()
    book.add(resting(1, Side.SELL, 100, 5))
    for bad in (resting(2, Side.BUY, 100, 1), resting(1, Side.SELL, 101, 1), resting(3, Side.BUY, 90, 0)):
        with pytest.raises(ValueError):
            book.add(bad)


def test_best_excluding_hides_own_liquidity() -> None:
    book = LimitOrderBook()
    book.add(resting(1, Side.BUY, 99, 5, "me"))
    book.add(resting(2, Side.BUY, 97, 4, "other"))
    assert book.best_excluding(Side.BUY, "me") == (97, 4)
    assert book.best_excluding(Side.BUY, "other") == (99, 5)
    assert book.best_excluding(Side.SELL, "me") is None


def test_ledger_conserves_cash_and_inventory() -> None:
    ledger = Ledger(FeeSchedule())
    rng = make_rng(7, "ledger")
    names = ["a", "b", "c", "d"]
    for tick in range(5_000):
        maker, taker = rng.choice(names, 2, replace=False)
        side = Side.BUY if rng.random() < 0.5 else Side.SELL
        ledger.apply(Trade(tick, int(rng.integers(90, 110)), int(rng.integers(1, 9)), str(maker), str(taker), side, 1, 2))
        assert ledger.is_conserved()


def test_exchange_latency_delays_arrival_and_cancel() -> None:
    exchange = Exchange()
    order_id = exchange.submit("mm", Side.SELL, 100, 5, False, tick=0, latency=2)
    exchange.advance(1)
    assert order_id not in exchange.book
    exchange.advance(2)
    assert order_id in exchange.book
    exchange.cancel("mm", order_id, tick=2, latency=2)
    exchange.submit("sniper", Side.BUY, 100, 3, True, tick=3, latency=0)
    exchange.advance(4)
    assert exchange.ledger.account("sniper").position == 3
    assert order_id not in exchange.book and not exchange.live_orders("mm")


def test_post_only_order_that_would_cross_is_rejected() -> None:
    exchange = Exchange()
    exchange.submit("a", Side.SELL, 100, 5, False, 0, 0)
    exchange.submit("b", Side.BUY, 100, 5, False, 0, 0)
    assert exchange.post_only_rejects == 1
    assert exchange.drain_trades() == [] and not exchange.live_orders("b")


def test_rounding_never_improves_aggressiveness() -> None:
    assert to_ticks(100.009, 0.01, Side.BUY) == 10_000
    assert to_ticks(100.001, 0.01, Side.SELL) == 10_001
    assert to_ticks(100.01, 0.01, Side.BUY) == to_ticks(100.01, 0.01, Side.SELL) == 10_001


def test_book_matches_naive_reference_model() -> None:
    book = LimitOrderBook()
    reference: dict[int, list] = {}
    rng = make_rng(11, "reference")
    for order_id in range(1, 20_001):
        action = rng.random()
        side = Side.BUY if rng.random() < 0.5 else Side.SELL
        price = int(rng.integers(95, 106))
        size = int(rng.integers(1, 10))
        owner = f"t{int(rng.integers(5))}"
        if action < 0.2 and reference:
            victim = list(reference)[int(rng.integers(len(reference)))]
            assert book.cancel(victim)
            del reference[victim]
            continue
        eligible = sorted(
            (i for i, o in reference.items() if o[0] is not side and side * (price - o[1]) >= 0),
            key=lambda i: (side * reference[i][1], i),
        )
        expected, remaining = [], size
        for i in eligible:
            if not remaining:
                break
            if reference[i][3] == owner:
                del reference[i]
                continue
            traded = min(remaining, reference[i][2])
            expected.append((i, traded))
            remaining -= traded
            reference[i][2] -= traded
            if not reference[i][2]:
                del reference[i]
        result = book.match(owner, side, price, size)
        assert [(m.maker_order_id, m.size) for m in result.matches] == expected
        assert result.remaining == remaining
        if result.remaining:
            book.add(RestingOrder(order_id, owner, side, price, result.remaining))
            reference[order_id] = [side, price, result.remaining, owner]
        assert {o.order_id: o.remaining for o in book.orders()} == {i: o[2] for i, o in reference.items()}
