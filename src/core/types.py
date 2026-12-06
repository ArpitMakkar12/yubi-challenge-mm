from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum


class Side(IntEnum):
    BUY = 1
    SELL = -1


@dataclass(frozen=True)
class Quote:
    price: float
    size: int


@dataclass(frozen=True)
class QuoteDecision:
    bid: Quote | None = None
    ask: Quote | None = None
    take: bool = False


NO_QUOTE = QuoteDecision()


@dataclass(frozen=True)
class Snapshot:
    tick: int
    bid_price: float
    bid_size: int
    ask_price: float
    ask_size: int
    last_price: float
    signed_volume: int
    position: int
    tick_size: float


@dataclass(frozen=True)
class FillReport:
    tick: int
    side: Side
    price: float
    size: int
    is_maker: bool


@dataclass(frozen=True)
class NewOrder:
    order_id: int
    owner: str
    side: Side
    price: int
    size: int
    ioc: bool


@dataclass(frozen=True)
class CancelOrder:
    order_id: int
    owner: str


@dataclass(frozen=True)
class Trade:
    tick: int
    price: int
    size: int
    maker: str
    taker: str
    taker_side: Side
    maker_order_id: int
    taker_order_id: int
