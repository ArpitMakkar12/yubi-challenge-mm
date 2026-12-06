from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Regime:
    name: str
    volatility: float = 0.6
    drift: float = 0.0
    reversion: float = 0.0
    jump_probability: float = 0.0
    jump_size: float = 0.0
    crash_size: float = 0.0
    noise_intensity: float = 0.5
    snipers: int = 1
    sniper_edge: float = 2.0
    sniper_size: int = 8
    liquidity_presence: float = 1.0
    feed_corruption: float = 0.0


REGIMES: tuple[Regime, ...] = (
    Regime("calm", volatility=0.4),
    Regime("volatile", volatility=1.8, jump_probability=0.01, jump_size=8.0),
    Regime("trending", volatility=0.7, drift=0.25),
    Regime("mean_reverting", volatility=1.2, reversion=0.08),
    Regime("flash_crash", volatility=0.7, crash_size=150.0),
    Regime("toxic", volatility=1.0, jump_probability=0.04, jump_size=25.0, noise_intensity=0.1, snipers=3,
           sniper_edge=1.0, sniper_size=10),
    Regime("illiquid", volatility=0.9, noise_intensity=0.2, liquidity_presence=0.45),
    Regime("corrupt_feed", volatility=0.7, feed_corruption=0.08),
)


class FairValueProcess:
    def __init__(self, regime: Regime, rng: np.random.Generator, steps: int, start: float = 10_000.0) -> None:
        self.regime = regime
        self.start = start
        self.value = start
        shocks = rng.normal(0.0, regime.volatility, steps)
        jumps = rng.random(steps) < regime.jump_probability
        signs = np.where(rng.random(steps) < 0.5, -1.0, 1.0)
        self._direction = 1.0 if rng.random() < 0.5 else -1.0
        self._increments = shocks + jumps * signs * regime.jump_size
        self._crash_start = int(steps * 0.3 + rng.random() * steps * 0.3)
        self._crash_length = 15

    def step(self, tick: int) -> float:
        regime = self.regime
        move = float(self._increments[tick])
        move += self._direction * regime.drift
        move += regime.reversion * (self.start - self.value)
        offset = tick - self._crash_start
        if 0 <= offset < self._crash_length:
            move -= regime.crash_size / self._crash_length
        elif 4 * self._crash_length <= offset < 12 * self._crash_length:
            move += 0.5 * regime.crash_size / (8 * self._crash_length)
        self.value = max(100.0, self.value + move)
        return self.value
