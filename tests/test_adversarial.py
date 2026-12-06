from __future__ import annotations

import math

import pytest

from src.agents.adaptive import AdaptiveConfig, ToxicityAdaptiveMarketMaker
from src.agents.baselines import FixedSpreadMarketMaker
from src.core.rng import make_rng
from src.core.types import NO_QUOTE, FillReport, Quote, QuoteDecision, Side, Snapshot
from src.engine.exchange import LiveOrder
from src.engine.market import REGIMES, Regime
from src.engine.simulation import Participant, Simulation
from src.risk.gatekeeper import RiskGatekeeper, RiskLimits

BY_NAME = {regime.name: regime for regime in REGIMES}


def snapshot(tick: int, bid: float = 99.97, ask: float = 100.03, position: int = 0, flow: int = 0) -> Snapshot:
    return Snapshot(tick, bid, 10, ask, 10, 100.0, flow, position, 0.01)


def warmed(ticks: int = 100) -> ToxicityAdaptiveMarketMaker:
    agent = ToxicityAdaptiveMarketMaker()
    for tick in range(ticks):
        agent.on_tick(snapshot(tick), ())
    return agent


@pytest.mark.parametrize(
    "bid,ask",
    [
        (math.nan, math.nan),
        (99.97, math.inf),
        (-99.97, 100.03),
        (100.03, 99.97),
        (0.0, 0.0),
    ],
)
def test_unusable_feed_pulls_quotes(bid: float, ask: float) -> None:
    for agent in (warmed(), FixedSpreadMarketMaker()):
        assert agent.on_tick(snapshot(101, bid, ask), ()) == NO_QUOTE


def test_scaled_feed_glitch_does_not_poison_state() -> None:
    agent, control = warmed(), warmed()
    assert agent.on_tick(snapshot(100, 999.7, 1000.3), ()) == NO_QUOTE
    assert agent.on_tick(snapshot(101), ()) == control.on_tick(snapshot(101), ())


def test_persistent_price_gap_is_eventually_accepted() -> None:
    agent = warmed()
    decisions = [agent.on_tick(snapshot(tick, 89.97, 90.03), ()) for tick in range(100, 120)]
    assert decisions[0] == NO_QUOTE and decisions[1] == NO_QUOTE
    assert decisions[-1].bid is not None and 89.9 < decisions[-1].bid.price < 90.0


def test_adverse_fills_widen_the_attacked_side() -> None:
    attacked, control = warmed(), warmed()
    for tick in range(100, 130):
        fills = (FillReport(tick, Side.BUY, 100.15, 5, True),)
        hit = attacked.on_tick(snapshot(tick), fills)
        calm = control.on_tick(snapshot(tick), ())
    assert attacked.toxicity[Side.BUY] > 3.0 > attacked.toxicity[Side.SELL]
    assert hit.bid.price < calm.bid.price
    assert hit.bid.size < calm.bid.size


def push_sell_flow(agent: ToxicityAdaptiveMarketMaker, position: int) -> QuoteDecision:
    for tick in range(100, 112):
        decision = agent.on_tick(snapshot(tick, position=position, flow=-30), ())
    return decision


def test_directional_sell_flow_shades_only_the_exposed_bid() -> None:
    config = AdaptiveConfig(flow_widening=4.0, flow_threshold=0.1, flow_shift=0.0, pull_threshold=2.0)
    attacked, control = ToxicityAdaptiveMarketMaker(config=config), ToxicityAdaptiveMarketMaker(config=config)
    for tick in range(100):
        attacked.on_tick(snapshot(tick), ())
        control.on_tick(snapshot(tick), ())
    hit = push_sell_flow(attacked, 0)
    for tick in range(100, 112):
        calm = control.on_tick(snapshot(tick), ())
    assert -1.0 <= attacked.d_flow < -0.1
    assert hit.bid.price < calm.bid.price - 0.01
    assert hit.ask.price == pytest.approx(calm.ask.price)


def test_extreme_flow_pulls_the_exposed_side_but_never_the_reducing_side() -> None:
    config = AdaptiveConfig(pull_threshold=0.2)
    flat, short = ToxicityAdaptiveMarketMaker(config=config), ToxicityAdaptiveMarketMaker(config=config)
    for tick in range(100):
        flat.on_tick(snapshot(tick), ())
        short.on_tick(snapshot(tick), ())
    pulled = push_sell_flow(flat, 0)
    covering = push_sell_flow(short, -20)
    assert pulled.bid is None and pulled.ask is not None
    assert covering.bid is not None


def test_flow_signal_stays_bounded_under_random_books() -> None:
    agent = ToxicityAdaptiveMarketMaker()
    rng = make_rng(3, "flow")
    for tick in range(5_000):
        bid = 100.0 + float(rng.integers(-50, 50)) / 100
        book = Snapshot(tick, bid, int(rng.integers(0, 500)), bid + 0.02, int(rng.integers(0, 500)), bid,
                        int(rng.integers(-1_000, 1_000)), 0, 0.01)
        agent.on_tick(book, ())
        assert -1.0 <= agent.d_flow <= 1.0


@pytest.mark.parametrize("regime", ["toxic", "volatile", "corrupt_feed"])
def test_every_strategy_faces_the_same_exogenous_market(regime: str) -> None:
    paths = []
    for agent in (FixedSpreadMarketMaker(), ToxicityAdaptiveMarketMaker()):
        simulation = Simulation(BY_NAME[regime], 31, 500, [Participant(agent)])
        path = []
        while simulation.tick < simulation.steps:
            simulation.step()
            path.append(simulation.fair_value())
        paths.append(path)
    assert paths[0] == paths[1]


def test_price_shock_withdraws_the_adding_side() -> None:
    agent = warmed()
    decision = agent.on_tick(snapshot(100, 99.67, 99.73, position=10), ())
    assert decision.bid is None and decision.ask is not None


def test_full_inventory_only_quotes_the_reducing_side() -> None:
    decision = warmed().on_tick(snapshot(100, position=50), ())
    assert decision.bid is None and decision.ask is not None


def test_kill_switch_latches_and_only_reduces() -> None:
    gate = RiskGatekeeper(RiskLimits(max_drawdown=5.0), 0.01)
    gate.observe_equity(10.0)
    gate.observe_equity(4.0)
    gate.observe_equity(100.0)
    assert gate.killed
    both = QuoteDecision(Quote(99.99, 10), Quote(100.01, 10))
    live = {1: LiveOrder(1, Side.BUY, 9_999, 5, False)}
    plan = gate.review(both, 3, live, 10_000.0)
    assert plan.cancels == (1,)
    assert [(o.side, o.size) for o in plan.orders] == [(Side.SELL, 3)]
    assert gate.review(both, 0, {}, 10_000.0).orders == ()


@pytest.mark.parametrize("regime", ["flash_crash", "toxic", "corrupt_feed", "illiquid"])
@pytest.mark.parametrize("seed", [21, 22, 23])
def test_adaptive_survives_stress_regimes(regime: str, seed: int) -> None:
    agent = ToxicityAdaptiveMarketMaker()
    simulation = Simulation(BY_NAME[regime], seed, 1_500, [Participant(agent)])
    result = simulation.run()[agent.name]
    assert result.agent_errors == 0
    assert result.max_abs_position <= 50
    assert result.max_drawdown < 50.0 or result.killed
    assert simulation.exchange.ledger.is_conserved()


def test_momentum_sweep_and_sniper_swarm_respect_limits() -> None:
    brutal = Regime("brutal", volatility=3.0, drift=0.8, jump_probability=0.08, jump_size=20.0,
                    snipers=6, noise_intensity=0.1, liquidity_presence=0.3, feed_corruption=0.2)
    limits = RiskLimits(max_position=20, max_drawdown=10.0)
    agents = [ToxicityAdaptiveMarketMaker(), FixedSpreadMarketMaker()]
    simulation = Simulation(brutal, 5, 2_000, [Participant(a, 3, limits) for a in agents])
    for result in simulation.run().values():
        assert result.max_abs_position <= 20
        assert result.agent_errors == 0


def test_tripped_kill_switch_only_ever_shrinks_inventory() -> None:
    latency = 3
    agent = FixedSpreadMarketMaker()
    participant = Participant(agent, latency, RiskLimits(max_drawdown=2.0))
    simulation = Simulation(BY_NAME["flash_crash"], 22, 1_500, [participant])
    gate = next(seat.gate for seat in simulation.seats if seat.name == agent.name)
    tripped_at = None
    previous = 0
    checked = 0
    while simulation.tick < simulation.steps:
        simulation.step()
        position = simulation.exchange.ledger.account(agent.name).position
        if gate.killed and tripped_at is None:
            tripped_at = simulation.tick
        if tripped_at is not None and simulation.tick > tripped_at + latency + 1:
            assert abs(position) <= abs(previous)
            assert position * previous >= 0
            checked += 1
        previous = position
    assert checked > 100

def test_two_sided_adverse_fills_widen_both_sides_without_cancellation() -> None:
    attacked, control = warmed(), warmed()
    for tick in range(100, 130):
        fills = (
            FillReport(tick, Side.BUY, 100.15, 5, True),
            FillReport(tick, Side.SELL, 99.85, 5, True),
        )
        hit = attacked.on_tick(snapshot(tick), fills)
        calm = control.on_tick(snapshot(tick), ())
    assert attacked.toxicity[Side.BUY] > 3.0 and attacked.toxicity[Side.SELL] > 3.0
    assert hit.bid.price < calm.bid.price
    assert hit.ask.price > calm.ask.price
    assert hit.bid.size < calm.bid.size and hit.ask.size < calm.ask.size


def test_config_rejects_negative_flow_shift() -> None:
    with pytest.raises(ValueError):
        AdaptiveConfig(flow_shift=-0.5)