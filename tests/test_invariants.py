from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np
import pytest

from src.agents.adaptive import ToxicityAdaptiveMarketMaker
from src.agents.base import BaseAgent
from src.core.rng import make_rng
from src.core.types import FillReport, Quote, QuoteDecision, Side, Snapshot
from src.engine.market import REGIMES
from src.engine.simulation import Participant, Simulation
from src.risk.gatekeeper import RiskGatekeeper, RiskLimits

JUNK = (math.nan, math.inf, -math.inf, 0.0, -5.0, 1e308, 10**400, None, "100", True, 2.5)
LIMITS = RiskLimits(max_position=25, max_order_size=9, max_drawdown=20.0)


class ChaosAgent(BaseAgent):
    def __init__(self, name: str, rng: np.random.Generator) -> None:
        super().__init__(name)
        self.rng = rng

    def _value(self, base: float) -> object:
        if self.rng.random() < 0.15:
            return JUNK[int(self.rng.integers(len(JUNK)))]
        return base

    def on_tick(self, snapshot: Snapshot, fills: Sequence[FillReport]) -> QuoteDecision:
        roll = self.rng.random()
        if roll < 0.02:
            raise RuntimeError("agent crash")
        if roll < 0.04:
            return None
        anchor = snapshot.last_price
        bid = Quote(self._value(anchor + self.rng.normal(0.0, 0.05)), self._value(int(self.rng.integers(1, 40))))
        ask = Quote(self._value(anchor + self.rng.normal(0.0, 0.05)), self._value(int(self.rng.integers(1, 40))))
        return QuoteDecision(bid, ask, take=bool(self.rng.random() < 0.4))


def assert_invariants(simulation: Simulation) -> None:
    exchange = simulation.exchange
    assert exchange.ledger.is_conserved()
    best_bid = exchange.book.best_price(Side.BUY)
    best_ask = exchange.book.best_price(Side.SELL)
    assert best_bid is None or best_ask is None or best_bid < best_ask
    for order in exchange.book.orders():
        live = exchange.live_orders(order.owner)[order.order_id]
        assert (live.side, live.price, live.remaining) == (order.side, order.price, order.remaining)
        assert order.remaining > 0
    for seat in simulation.seats:
        limit = seat.participant.limits.max_position
        position = exchange.ledger.account(seat.name).position
        assert abs(position) <= limit
        assert position + exchange.open_quantity(seat.name, Side.BUY) <= limit
        assert position - exchange.open_quantity(seat.name, Side.SELL) >= -limit


@pytest.mark.parametrize("index,regime", list(enumerate(REGIMES)))
def test_invariants_hold_on_every_fuzzed_tick(index: int, regime) -> None:
    steps = 1_500
    contenders = [
        Participant(ChaosAgent(f"chaos_{latency}", make_rng(index, f"chaos_{latency}")), latency, LIMITS)
        for latency in (0, 1, 4)
    ]
    contenders.append(Participant(ToxicityAdaptiveMarketMaker(), 2, RiskLimits()))
    simulation = Simulation(regime, 100 + index, steps, contenders)
    while simulation.tick < steps:
        simulation.step()
        assert_invariants(simulation)
    results = simulation.results()
    assert sum(results[f"chaos_{latency}"].volume for latency in (0, 1, 4)) > 0
    assert results["toxicity_adaptive"].agent_errors == 0


def test_same_seed_is_bit_for_bit_deterministic() -> None:
    def run() -> tuple:
        simulation = Simulation(REGIMES[5], 3, 800, [Participant(ToxicityAdaptiveMarketMaker())])
        trades = []
        while simulation.tick < simulation.steps:
            trades.extend(simulation.step())
        return tuple(trades), simulation.results()

    assert run() == run()


@pytest.mark.parametrize("value", JUNK[:-1])
def test_gatekeeper_rejects_junk_prices_and_sizes(value: object) -> None:
    gate = RiskGatekeeper(RiskLimits(), 0.01)
    for quote in (Quote(value, 5), Quote(100.0, value)):
        plan = gate.review(QuoteDecision(bid=quote), 0, {}, 10_000.0)
        assert all(0 < order.size <= 10 and abs(order.price - 10_000) <= 100 for order in plan.orders)
        if isinstance(value, (str, bool, type(None))):
            assert plan.orders == ()


def test_gatekeeper_rejects_crossed_and_unreferenced_quotes() -> None:
    gate = RiskGatekeeper(RiskLimits(), 0.01)
    assert gate.review(QuoteDecision(Quote(100.02, 1), Quote(100.01, 1)), 0, {}, 10_000.0).orders == ()
    assert gate.review(QuoteDecision(Quote(100.0, 1)), 0, {}, math.nan).orders == ()
    assert gate.rejections["crossed"] == 1 and gate.rejections["no_reference"] == 1
