from __future__ import annotations

from dataclasses import dataclass

from src.core.types import Side, Trade

SCALE = 1000


@dataclass(frozen=True)
class FeeSchedule:
    maker_milli: int = -100
    taker_milli: int = 300


@dataclass
class Account:
    position: int = 0
    cash_milli: int = 0
    volume: int = 0
    maker_volume: int = 0
    fees_milli: int = 0


class Ledger:
    def __init__(self, fees: FeeSchedule) -> None:
        self.fees = fees
        self.fee_pot_milli = 0
        self._accounts: dict[str, Account] = {}

    def account(self, owner: str) -> Account:
        account = self._accounts.get(owner)
        if account is None:
            account = self._accounts[owner] = Account()
        return account

    def apply(self, trade: Trade) -> None:
        buyer, seller = (trade.taker, trade.maker) if trade.taker_side is Side.BUY else (trade.maker, trade.taker)
        notional = trade.price * trade.size * SCALE
        self.account(buyer).position += trade.size
        self.account(buyer).cash_milli -= notional
        self.account(seller).position -= trade.size
        self.account(seller).cash_milli += notional
        for owner, rate in ((trade.maker, self.fees.maker_milli), (trade.taker, self.fees.taker_milli)):
            account = self.account(owner)
            fee = rate * trade.size
            account.cash_milli -= fee
            account.fees_milli += fee
            account.volume += trade.size
            self.fee_pot_milli += fee
        self.account(trade.maker).maker_volume += trade.size

    def equity_milli(self, owner: str, mark_ticks: float) -> float:
        account = self.account(owner)
        return account.cash_milli + account.position * mark_ticks * SCALE

    def is_conserved(self) -> bool:
        positions = sum(a.position for a in self._accounts.values())
        cash = sum(a.cash_milli for a in self._accounts.values())
        return positions == 0 and cash + self.fee_pot_milli == 0
