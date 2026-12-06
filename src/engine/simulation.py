from __future__ import annotations

import math
import time
from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass, replace

from src.agents.base import BaseAgent
from src.agents.opponents import AnchorLiquidityProvider, MomentumSweeper, NoiseTrader, PennyJumper, ToxicSniper
from src.core.rng import make_rng
from src.core.types import NO_QUOTE, FillReport, Side, Snapshot, Trade
from src.engine.exchange import Exchange
from src.engine.ledger import SCALE
from src.engine.market import FairValueProcess, Regime
from src.risk.gatekeeper import RiskGatekeeper, RiskLimits

TICK_SIZE = 0.01
MARKOUT_HORIZON = 10
LIQUIDATION_HAIRCUT_TICKS = 2.0
BACKGROUND_LIMITS = RiskLimits(max_position=400, max_order_size=40, collar_ticks=200, max_drawdown=1e12)


@dataclass(frozen=True)
class Participant:
    agent: BaseAgent
    latency: int = 1
    limits: RiskLimits = RiskLimits()
    corruptible: bool = True


@dataclass(frozen=True)
class Performance:
    pnl: float
    max_drawdown: float
    max_abs_position: int
    final_position: int
    volume: int
    maker_volume: int
    markout_ticks: float
    rejections: int
    agent_errors: int
    killed: bool


class _Seat:
    def __init__(self, participant: Participant, tracked: bool) -> None:
        self.participant = participant
        self.name = participant.agent.name
        self.tracked = tracked
        self.gate = RiskGatekeeper(participant.limits, TICK_SIZE)
        self.inbox: list[FillReport] = []
        self.peak = 0.0
        self.max_drawdown = 0.0
        self.max_abs_position = 0
        self.errors = 0
        self.markout_sum = 0.0
        self.markout_lots = 0
        self.decision_ns: list[int] = []


class Simulation:
    def __init__(
        self,
        regime: Regime,
        seed: int,
        steps: int,
        contenders: Sequence[Participant],
        include_field: bool = True,
        measure_latency: bool = False,
    ) -> None:
        self.regime = regime
        self.seed = seed
        self.steps = steps
        self.tick = 0
        self.measure_latency = measure_latency
        self.exchange = Exchange()
        self.process = FairValueProcess(regime, make_rng(seed, "fair"), steps)
        self.value_history: deque[float] = deque([self.process.value] * 4, maxlen=4)
        self._feed_rng = make_rng(seed, "feed")
        self._order_rng = make_rng(seed, "ordering")
        self._pending_markouts: deque[tuple[int, str, Side, int, int]] = deque()
        self.last_trade = self.process.value
        self._signed_volume = 0
        field = self._build_field() if include_field else []
        self.seats = [_Seat(p, False) for p in field] + [_Seat(p, True) for p in contenders]
        self._by_name = {s.name: s for s in self.seats}
        if len(self._by_name) != len(self.seats):
            raise ValueError("participant names must be unique")

    def fair_value(self) -> float:
        return self.value_history[-1]

    def lagged_value(self) -> float:
        return self.value_history[-3]

    def _build_field(self) -> list[Participant]:
        regime, seed = self.regime, self.seed
        providers = [
            Participant(
                AnchorLiquidityProvider(
                    f"anchor_{i}", self.lagged_value, make_rng(seed, f"anchor_{i}"),
                    half, size, refresh, regime.liquidity_presence,
                ),
                latency=0, limits=BACKGROUND_LIMITS, corruptible=False,
            )
            for i, (half, size, refresh) in enumerate(((5, 8, 2), (9, 15, 3), (16, 30, 5)))
        ]
        takers = [
            Participant(NoiseTrader(f"noise_{i}", make_rng(seed, f"noise_{i}"), regime.noise_intensity),
                        latency=0, limits=BACKGROUND_LIMITS, corruptible=False)
            for i in range(2)
        ]
        snipers = [
            Participant(ToxicSniper(f"sniper_{i}", self.fair_value, make_rng(seed, f"sniper_{i}"),
                                    edge_ticks=regime.sniper_edge, size=regime.sniper_size),
                        latency=0, limits=BACKGROUND_LIMITS, corruptible=False)
            for i in range(regime.snipers)
        ]
        others = [
            Participant(MomentumSweeper("momentum"), latency=0, limits=BACKGROUND_LIMITS, corruptible=False),
            Participant(PennyJumper("penny"), latency=1, limits=BACKGROUND_LIMITS, corruptible=False),
        ]
        return providers + takers + snipers + others

    def step(self) -> list[Trade]:
        tick = self.tick
        self.value_history.append(self.process.step(tick))
        self.exchange.advance(tick)
        trades = self.exchange.drain_trades()
        self._record(trades)
        for index in self._order_rng.permutation(len(self.seats)):
            self._act(self.seats[index], tick)
            immediate = self.exchange.drain_trades()
            self._record(immediate)
            trades.extend(immediate)
        self._signed_volume = sum(t.taker_side * t.size for t in trades)
        self._mark(tick)
        self.tick += 1
        return trades

    def run(self) -> dict[str, Performance]:
        while self.tick < self.steps:
            self.step()
        return self.results()

    def _snapshot(self, seat: _Seat, tick: int) -> Snapshot:
        book = self.exchange.book
        bid = book.best_excluding(Side.BUY, seat.name)
        ask = book.best_excluding(Side.SELL, seat.name)
        return Snapshot(
            tick=tick,
            bid_price=bid[0] * TICK_SIZE if bid else math.nan,
            bid_size=bid[1] if bid else 0,
            ask_price=ask[0] * TICK_SIZE if ask else math.nan,
            ask_size=ask[1] if ask else 0,
            last_price=self.last_trade * TICK_SIZE,
            signed_volume=self._signed_volume,
            position=self.exchange.ledger.account(seat.name).position,
            tick_size=TICK_SIZE,
        )

    def _corrupt(self, snapshot: Snapshot) -> Snapshot:
        kind = int(self._feed_rng.integers(5))
        if kind == 0:
            return replace(snapshot, bid_price=math.nan, ask_price=math.nan)
        if kind == 1:
            return replace(snapshot, ask_price=math.inf)
        if kind == 2:
            return replace(snapshot, bid_price=-snapshot.bid_price)
        if kind == 3:
            return replace(snapshot, bid_price=snapshot.ask_price, ask_price=snapshot.bid_price)
        return replace(snapshot, bid_price=snapshot.bid_price * 10.0, ask_price=snapshot.ask_price * 10.0)

    def _act(self, seat: _Seat, tick: int) -> None:
        participant = seat.participant
        account = self.exchange.ledger.account(seat.name)
        snapshot = self._snapshot(seat, tick)
        if participant.corruptible and self.regime.feed_corruption:
            if self._feed_rng.random() < self.regime.feed_corruption:
                snapshot = self._corrupt(snapshot)
        fills, seat.inbox = tuple(seat.inbox), []
        started = time.perf_counter_ns() if self.measure_latency and seat.tracked else 0
        try:
            decision = participant.agent.on_tick(snapshot, fills)
        except Exception:
            seat.errors += 1
            decision = NO_QUOTE
        if started:
            seat.decision_ns.append(time.perf_counter_ns() - started)
        live = self.exchange.live_orders(seat.name)
        plan = seat.gate.review(decision, account.position, live, self._reference(seat.name))
        for order_id in plan.cancels:
            self.exchange.cancel(seat.name, order_id, tick, participant.latency)
        for order in plan.orders:
            self.exchange.submit(seat.name, order.side, order.price, order.size, order.ioc, tick, participant.latency)

    def _reference(self, owner: str) -> float:
        bid = self.exchange.book.best_excluding(Side.BUY, owner)
        ask = self.exchange.book.best_excluding(Side.SELL, owner)
        if bid and ask:
            return 0.5 * (bid[0] + ask[0])
        return self.last_trade

    def _record(self, trades: list[Trade]) -> None:
        for trade in trades:
            self.last_trade = trade.price
            legs = ((trade.maker, Side(-trade.taker_side), True), (trade.taker, trade.taker_side, False))
            for owner, side, is_maker in legs:
                seat = self._by_name.get(owner)
                if seat is None:
                    continue
                seat.inbox.append(FillReport(trade.tick, side, trade.price * TICK_SIZE, trade.size, is_maker))
                seat.max_abs_position = max(seat.max_abs_position, abs(self.exchange.ledger.account(owner).position))
                if seat.tracked and is_maker:
                    self._pending_markouts.append((trade.tick, owner, side, trade.price, trade.size))

    def _mark(self, tick: int) -> None:
        value = self.fair_value()
        while self._pending_markouts and tick - self._pending_markouts[0][0] >= MARKOUT_HORIZON:
            _, owner, side, price, size = self._pending_markouts.popleft()
            seat = self._by_name[owner]
            seat.markout_sum += side * (value - price) * size
            seat.markout_lots += size
        for seat in self.seats:
            if not seat.tracked:
                continue
            equity = self.exchange.ledger.equity_milli(seat.name, value) / SCALE * TICK_SIZE
            seat.peak = max(seat.peak, equity)
            seat.max_drawdown = max(seat.max_drawdown, seat.peak - equity)
            seat.gate.observe_equity(self.exchange.ledger.equity_milli(seat.name, self._reference(seat.name)) / SCALE * TICK_SIZE)

    def results(self) -> dict[str, Performance]:
        out: dict[str, Performance] = {}
        ledger = self.exchange.ledger
        for seat in self.seats:
            if not seat.tracked:
                continue
            account = ledger.account(seat.name)
            haircut = abs(account.position) * (LIQUIDATION_HAIRCUT_TICKS + ledger.fees.taker_milli / SCALE)
            equity = ledger.equity_milli(seat.name, self.fair_value()) / SCALE - haircut
            out[seat.name] = Performance(
                pnl=equity * TICK_SIZE,
                max_drawdown=seat.max_drawdown,
                max_abs_position=seat.max_abs_position,
                final_position=account.position,
                volume=account.volume,
                maker_volume=account.maker_volume,
                markout_ticks=seat.markout_sum / seat.markout_lots if seat.markout_lots else 0.0,
                rejections=sum(seat.gate.rejections.values()),
                agent_errors=seat.errors,
                killed=seat.gate.killed,
            )
        return out

    def decision_latencies_ns(self, name: str) -> list[int]:
        return self._by_name[name].decision_ns
