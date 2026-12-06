# Yubi Challenge PS3: Adversarial Market-Making Agent

An offline, deterministic exchange simulator, an independent pre-trade risk gate, and an O(1) toxicity-adaptive market maker resilient to informed snipers, momentum sweeps, flash crashes, and corrupted feeds.

## Quick Start (One-Command Execution)

Using Docker (verified cold build, zero network required at runtime):

```bash
docker build -t yubi-mm . && docker run --rm --network none yubi-mm
```

Or via `make`:

```bash
make run
```

Runs all **65 automated tests** (unit, invariant, and adversarial) followed by the **320-session multi-regime benchmark** (~20 s locally in Docker, ~50 s on 2 vCPUs—well inside the 3-minute limit). Local `make run` requires `python3.11` with `venv` and installs pinned versions from `requirements.lock` once (override via `make run PYTHON=/path/to/python3.11`).

| Command | Purpose |
|---|---|
| `make docker` | Builds `yubi-mm` and executes tests + benchmark with `--network none` |
| `make run` | Runs `make test` followed by `make bench` in a local `.venv` |
| `make test` | Runs all 65 unit, invariant, and adversarial tests |
| `make bench` | Runs the 8-regime solo + shared-book arena benchmark and writes `results/benchmark.json` |
| `make ablation` | Ablates agent components on seeds 500–505 with paired 95% bootstrap CIs |
| `make tune` | Reproduces equal-budget (160 configs) parameter search on seeds 0–2 |

Without `make`: `python -m pytest -q && python -m src.runner` (the container entrypoint runs this exact command). Use `python -m src.runner --help` for seed, step, and worker flags.

## Repository Layout

| Path | Contents |
|---|---|
| `src/core/` | Frozen domain types, exact tick rounding, seeded RNG streams |
| `src/engine/` | Price-time FIFO order book, latency queue, integer ledger, exchange, 8 market regimes, simulator |
| `src/risk/` | Independent pre-trade risk gatekeeper and latching drawdown kill switch |
| `src/agents/` | `BaseAgent`, two baselines (`FixedSpread`, `InventorySkew`), `ToxicityAdaptiveMarketMaker`, opponents |
| `src/runner.py` | Multi-regime benchmark, ablation, tuning, and latency profiling CLI |
| `tests/` | 65 tests covering matching parity, 7 formal invariants, 12,000-tick fuzzing, and adversarial stress |

## Tick Flow

1. Latent fair value evolves according to the active regime.
2. Messages whose network latency has elapsed reach the matching engine.
3. Each participant, in seeded random order, receives a top-of-book snapshot (excluding its own resting liquidity) and its latest fills.
4. The agent returns `on_tick(snapshot, fills) -> QuoteDecision`.
5. `RiskGatekeeper` validates quotes against inventory limits, collars, and kill-switch state, emitting cancels/orders into the latency queue.
6. The evaluator marks positions, drawdowns, and post-fill markouts against fair value.

## Agent Contract

`QuoteDecision(bid, ask, take)` specifies target working quotes (`take=False` rests post-only; `take=True` submits IOC orders). Prices are in currency units (`tick_size = 0.01`). Because no tournament wire protocol was published in the challenge guidelines, the strategy is isolated behind `BaseAgent.on_tick` for clean live-arena adapter wrapping.

Market makers never observe latent fair value or future ticks. Anchor liquidity sees fair value two ticks late; informed snipers observe it immediately with noise.

## Interpreting Benchmarks

P&L figures are relative to this synthetic simulator and opponent field across identical exogenous fair-value paths. Compare strategies against each other on risk-adjusted return, drawdown, and markout rather than treating absolute figures as live-market returns. Full methodology, statistical CIs, ablations, and AI audit log are documented in `SUBMISSION.md`.