# Submission Header: Problem 3 – Adversarial Market-Making Agent
Candidate Name: Arpit Makkar
Institution & Roll Identifier: VIT-AP University | 23BCE7565
GitHub Repository Link: https://github.com/ArpitMakkar12/yubi-challenge-mm
Target Commit Hash: 97c1d832c521cb8fff9165f5393ac7078aa26a12

## 1. Problem Definition
Quote two-sided liquidity profitably while informed snipers, momentum sweepers, and flash crashes exploit stale quotes under latency, enforcing hard inventory bounds, exact accounting conservation, and corrupt-feed resilience.

## 2. Solution Approach with Use Case
1. Run `docker run --rm --network none yubi-mm` (or `make run`) for 65 tests and 320 solo/arena sessions.
2. Inspect terminal tables or `results/benchmark.json` (`make tune`, `make ablation` reproduce tuning/ablations).
3. Plug external agents via `BaseAgent.on_tick(snapshot, fills) -> QuoteDecision`.

Trade-off: deterministic $O(1)$ microstructure rules over RL—transparent, offline-reproducible, microsecond-fast, though non-adaptive to arbitrary unmodeled regimes.

## 3. User Interface Design
Headless CLI outputting aligned per-regime, overall, arena, bootstrap CI, and latency tables plus `results/benchmark.json`.

## 4. System Architecture & Technical Approach
**O(1) Signals:** EWMA volatility $\sigma$ and trend; bounded order-flow imbalance plus signed trade flow ($d_{\text{flow}} \in [-1,1]$); per-side adverse markout toxicity 3 ticks post-fill (`toxicity[BUY]`, `toxicity[SELL]`).

**Quoting Policy:** Fair value blends mid, microprice, damped trend, and sign-constrained flow shift ($+0.25\,d_{\text{flow}}$). Reservation price skews against inventory ($-0.106\,q\max(1,\sigma)$). Half-spread scales with $\sigma$ plus per-side toxicity/flow penalties ($0.15\times$ discount when reducing). Elevated toxicity throttles size via `size * room / (1 + 1.155 * regime_toxicity)`, cutting jump losses without starving normal fills. Extreme flow triggers a 3-tick per-side cooldown pulling only the exposed adding side; shocks pause adding quotes for 6 ticks.

**Engine:** FIFO book with per-price ordered maps ($O(1)$ cancel), best-price heaps, min-heap latency queue, and integer-cent ledger.

## 5. Invariants, Concurrency & Edge Conditions
- **Position Limit:** `RiskGatekeeper` enforces `position + open_buy_qty <= L` (mirror for sells) across resting, in-flight, and cancel-pending orders; fills only shift quantity between terms, preventing latency breaches.
- **Conservation & Integrity:** Cash/inventory sum to zero including fees; book never crosses; zero self-trades.
- **Sanitization:** Rejects non-numeric, non-finite, crossed, or off-collar quotes; 3-tick confirmation blocks 10× glitches without poisoning state.
- **Kill-Switch:** Latches on breach, allowing only reducing quotes (trigger, not hard loss cap across gaps).
- **Concurrency:** Single-threaded matching; parallel sessions via `ProcessPoolExecutor`.

65 tests cover a 20,000-op reference model, 12,000 fuzzed ticks with crashing/junk agents, two-sided toxicity non-cancellation, sign constraints, and identical exogenous fair-value paths.

## 6. Empirical Benchmarks & Performance Metrics
`python:3.11.18-slim-bookworm`, NumPy 2.4.6, 8 regimes × 1,000 ticks, limit 50, latency 1. Equal 160-config tuning on seeds 0–2 (7 constrained adaptive parameters).

|Strategy (Fresh Seeds 2000–2009)|Solo P&L|Solo DD|Kills|Toxic P&L/DD|Flash Crash|Arena P&L|
|---|---|---|---|---|---|---|
|Fixed spread|70.05|18.30|17|-24.09/53.19|-19.28|26.90|
|Inventory skew|43.28|6.51|0|-7.15/22.79|27.64|2.09|
|Toxicity adaptive|**90.43**|**6.74**|**0**|**-11.71/26.24**|**102.92**|**32.55**|

Paired 95% CIs (fresh, n=80): vs. fixed, P&L **+20.38 [8.52, 32.04]**, DD **-11.57 [-15.01, -8.37]**; vs. skew, P&L **+47.15 [39.18, 54.94]**, DD +0.22 [-0.96, 1.42]. Adaptive also wins the shared-book arena on seeds 1000–1009 (**31.91** vs 25.94/1.20) and 2000–2009 (**32.55** vs 26.90/2.09).

Ablation (seeds 500–505, `toxic+volatile`): removing flow+toxicity drops P&L **10.66 [3.62, 18.12]** and worsens DD **9.19 [4.02, 14.54]**; removing volatility widening drops P&L **43.23 [35.14, 51.19]**.

Latency: p50 **10.5 µs**, p99 **19.9 µs**, engine **5,506 ticks/s**; full Docker run ~20s, **0 invariant violations**.

## 7. Trade-Off Analysis & Scalability Limits
- Single quote level per side favors $O(1)$ book updates over multi-level laddering; no per-tick timeout in single-process runs.
- Size throttling trades volatile upside (81.70 vs fixed 105.47) for 5× lower drawdown (2.56 vs 13.45).
- At 10× scale, snapshots, exposure scans, and Python overhead dominate. Remediation: incremental per-owner exposure counters, cached top-of-book, Cython/Rust matching core, and process-isolated agents with deadlines.

## 8. AI Assistance Audit Log
Used Claude (`claude-sonnet-5-5`) for initial scaffolding/tests and Gemini for quantitative debugging. Flaws diagnosed and fixed:
1. **Sign Inversion:** 17 unconstrained parameters yielded `flow_shift = -1.236`, leaning *into* toxic sweeps (-42 P&L). Pruned to 7 parameters with `flow_shift >= 0` enforced in `AdaptiveConfig.__post_init__`.
2. **Two-Sided Toxicity Cancellation:** `max(0, toxicity[side] - toxicity[-side])` cancelled penalties during two-sided jumps. Replaced with direct per-side toxicity and regime-wide size throttling (proven via regression test and ablation).
3. **Type Coercion & Glitches:** `RiskGatekeeper` coerced string `"100"` via `float()`, and 10× glitches poisoned EWMA trends; fixed with strict numeric checks and 3-tick outlier confirmation.