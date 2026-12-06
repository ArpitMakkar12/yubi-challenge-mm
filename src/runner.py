from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import statistics
import sys
import time
from collections.abc import Callable, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from src.agents.adaptive import AdaptiveConfig, ToxicityAdaptiveMarketMaker
from src.agents.base import BaseAgent
from src.agents.baselines import FixedSpreadMarketMaker, InventorySkewMarketMaker
from src.engine.market import REGIMES, Regime
from src.engine.simulation import Participant, Simulation

STRATEGIES: dict[str, Callable[[], BaseAgent]] = {
    "fixed_spread": FixedSpreadMarketMaker,
    "inventory_skew": InventorySkewMarketMaker,
    "toxicity_adaptive": ToxicityAdaptiveMarketMaker,
}
CANDIDATE = "toxicity_adaptive"
ARENA = "arena"
SOLO = "solo"
NO_FLOW = {"flow_widening": 0.0, "flow_shift": 0.0, "pull_threshold": 2.0}
NO_TOXICITY = {"toxicity_coefficient": 0.0, "toxicity_size_throttle": 0.0}
ABLATIONS: dict[str, dict[str, float]] = {
    "full": {},
    "no_flow_imbalance": NO_FLOW,
    "no_markout_toxicity": NO_TOXICITY,
    "no_flow_no_toxicity": {**NO_FLOW, **NO_TOXICITY},
    "no_shock_withdraw": {"shock_minimum": 1e9},
    "no_trend": {"trend_coefficient": 0.0},
    "no_volatility_widening": {"volatility_coefficient": 0.0},
    "no_microprice": {"microprice_weight": 0.0},
}
ABLATION_SEEDS = range(500, 506)
STRESS_REGIMES = ("toxic", "volatile")
TUNING_SEEDS = range(0, 3)
SIZE_RANGE = (3, 10)
SKEW_RANGE = (0.04, 0.4)
SEARCH_SPACES: dict[str, dict[str, tuple[float, float]]] = {
    "fixed_spread": {"half_spread_ticks": (1.0, 10.0), "size": SIZE_RANGE},
    "inventory_skew": {"half_spread_ticks": (1.0, 10.0), "skew_ticks_per_lot": SKEW_RANGE, "size": SIZE_RANGE},
    "toxicity_adaptive": {
        "base_half_spread": (0.8, 2.6),
        "volatility_coefficient": (0.3, 2.0),
        "toxicity_coefficient": (0.1, 1.0),
        "toxicity_size_throttle": (0.5, 4.5),
        "inventory_skew": (0.10, 0.35),
        "flow_widening": (0.2, 4.0),
        "size": SIZE_RANGE,
    },
}


@dataclass(frozen=True)
class Job:
    mode: str
    regime: Regime
    seed: int
    steps: int
    strategies: tuple[str, ...]


def run_job(job: Job) -> list[dict]:
    contenders = [Participant(STRATEGIES[name]()) for name in job.strategies]
    simulation = Simulation(job.regime, job.seed, job.steps, contenders)
    results = simulation.run()
    conserved = simulation.exchange.ledger.is_conserved()
    rows = []
    for participant in contenders:
        name = participant.agent.name
        performance = results[name]
        rows.append(
            {
                "mode": job.mode,
                "regime": job.regime.name,
                "seed": job.seed,
                "strategy": name,
                "conserved": conserved,
                "within_limit": performance.max_abs_position <= participant.limits.max_position,
                **asdict(performance),
            }
        )
    return rows


def build_agent(strategy: str, params: dict) -> BaseAgent:
    if strategy == CANDIDATE:
        return ToxicityAdaptiveMarketMaker(config=AdaptiveConfig(**params))
    return STRATEGIES[strategy](**params)


def run_configured_session(task: tuple[str, str, dict, Regime, int, int]) -> dict:
    label, strategy, params, regime, seed, steps = task
    agent = build_agent(strategy, params)
    performance = Simulation(regime, seed, steps, [Participant(agent)]).run()[agent.name]
    return {"strategy": label, "regime": regime.name, "seed": seed, **asdict(performance)}


def run_ablation(steps: int, workers: int, out: Path) -> None:
    tasks = [(v, CANDIDATE, p, r, s, steps) for v, p in ABLATIONS.items() for r in REGIMES for s in ABLATION_SEEDS]
    with ProcessPoolExecutor(workers) as pool:
        rows = list(pool.map(run_configured_session, tasks, chunksize=4))
    scopes = {"all": rows, "toxic+volatile": [r for r in rows if r["regime"] in STRESS_REGIMES]}
    report = {}
    for scope, selected in scopes.items():
        groups = [(scope, v, summarise([r for r in selected if r["strategy"] == v])) for v in ABLATIONS]
        print_table(f"ABLATION {scope} (seeds {ABLATION_SEEDS.start}-{ABLATION_SEEDS.stop - 1})", groups)
        print(f"\nPAIRED full minus variant, {scope} (95% bootstrap CI)")
        for variant in list(ABLATIONS)[1:]:
            deltas = {m: paired_difference(selected, variant, m, candidate="full") for m in ("pnl", "max_drawdown")}
            report[f"{scope}/{variant}"] = deltas
            print(f"  {variant:<24}" + "".join(f"{m} {format_interval(d)}   " for m, d in deltas.items()))
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=1))


def objective(rows: Sequence[dict]) -> float:
    risk_adjusted = statistics.fmean(r["pnl"] - 2.0 * r["max_drawdown"] for r in rows)
    dispersion = statistics.fmean(
        statistics.stdev([r["pnl"] for r in rows if r["regime"] == regime.name]) for regime in REGIMES
    )
    return risk_adjusted - dispersion


def sample_parameters(rng: np.random.Generator, space: dict, parent: dict | None) -> dict:
    params = {}
    for key, (low, high) in space.items():
        if parent is None:
            value = rng.uniform(low, high)
        elif rng.random() < 0.5:
            value = parent[key]
        else:
            value = min(high, max(low, parent[key] + rng.normal(0.0, 0.12 * (high - low))))
        params[key] = int(round(value)) if isinstance(low, int) else round(float(value), 3)
    return params


def tune_strategy(strategy: str, pool: ProcessPoolExecutor, steps: int, rounds: Sequence[int]) -> tuple[float, dict, int]:
    rng = np.random.default_rng(1)
    space = SEARCH_SPACES[strategy]
    scored: list[tuple[float, int, dict]] = []
    for count in rounds:
        parents = [p for _, _, p in sorted(scored, key=lambda item: (-item[0], item[1]))[:4]]
        batch = [sample_parameters(rng, space, parents[i % 4] if parents else None) for i in range(count)]
        tasks = [(strategy, strategy, p, r, s, steps) for p in batch for r in REGIMES for s in TUNING_SEEDS]
        rows = list(pool.map(run_configured_session, tasks, chunksize=len(REGIMES)))
        width = len(REGIMES) * len(TUNING_SEEDS)
        for i, params in enumerate(batch):
            scored.append((objective(rows[i * width : (i + 1) * width]), len(scored), params))
    best = max(scored, key=lambda item: (item[0], -item[1]))
    return best[0], best[2], len(scored)


def run_tuning(steps: int, workers: int, out: Path) -> None:
    report = {}
    with ProcessPoolExecutor(workers) as pool:
        for strategy in STRATEGIES:
            score, params, evaluated = tune_strategy(strategy, pool, steps, (96, 32, 32))
            report[strategy] = {"score": score, "evaluated": evaluated, "params": params}
            print(f"{strategy}: score {score:.2f} after {evaluated} configurations\n  {params}", flush=True)
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(json.dumps(report, indent=1))


def build_jobs(seeds: Sequence[int], steps: int) -> list[Job]:
    jobs = [Job(SOLO, r, s, steps, (n,)) for r in REGIMES for s in seeds for n in STRATEGIES]
    jobs += [Job(ARENA, r, s, steps, tuple(STRATEGIES)) for r in REGIMES for s in seeds]
    return jobs


def summarise(rows: Sequence[dict]) -> dict:
    pnl = [r["pnl"] for r in rows]
    spread = statistics.stdev(pnl) if len(pnl) > 1 else 0.0
    drawdown = statistics.fmean(r["max_drawdown"] for r in rows)
    return {
        "sessions": len(rows),
        "pnl_mean": statistics.fmean(pnl),
        "pnl_std": spread,
        "pnl_worst": min(pnl),
        "mean_over_std": statistics.fmean(pnl) / spread if spread else 0.0,
        "drawdown_mean": drawdown,
        "drawdown_worst": max(r["max_drawdown"] for r in rows),
        "markout_ticks": statistics.fmean(r["markout_ticks"] for r in rows),
        "volume_mean": statistics.fmean(r["volume"] for r in rows),
        "max_abs_position": max(r["max_abs_position"] for r in rows),
        "kill_switches": sum(r["killed"] for r in rows),
        "agent_errors": sum(r["agent_errors"] for r in rows),
    }


def format_interval(d: dict) -> str:
    return f"{d['mean']:>8.2f} [{d['ci_low']:.2f}, {d['ci_high']:.2f}]"


def paired_difference(
    rows: Sequence[dict], baseline: str, metric: str, resamples: int = 5_000, candidate: str = CANDIDATE
) -> dict:
    table = {(r["regime"], r["seed"], r["strategy"]): r[metric] for r in rows}
    keys = sorted({(r["regime"], r["seed"]) for r in rows})
    deltas = np.array([table[(*k, candidate)] - table[(*k, baseline)] for k in keys])
    rng = np.random.default_rng(0)
    means = deltas[rng.integers(0, len(deltas), (resamples, len(deltas)))].mean(axis=1)
    low, high = np.percentile(means, (2.5, 97.5))
    return {"mean": float(deltas.mean()), "ci_low": float(low), "ci_high": float(high), "pairs": len(deltas)}


def latency_profile(steps: int, seed: int) -> dict:
    profile = {}
    regime = next(r for r in REGIMES if r.name == "volatile")
    for name, factory in STRATEGIES.items():
        agent = factory()
        simulation = Simulation(regime, seed, steps, [Participant(agent)], measure_latency=True)
        started = time.perf_counter()
        simulation.run()
        elapsed = time.perf_counter() - started
        samples = np.array(simulation.decision_latencies_ns(name)) / 1_000.0
        p50, p99 = np.percentile(samples, (50, 99))
        profile[name] = {
            "p50_us": float(p50),
            "p99_us": float(p99),
            "max_us": float(samples.max()),
            "engine_ticks_per_second": steps / elapsed,
        }
    return profile


def print_table(title: str, groups: Sequence[tuple[str, str, dict]]) -> None:
    print(f"\n{title}")
    header = f"{'group':<16}{'strategy':<24}{'pnl':>8}{'std':>8}{'worst':>8}{'dd':>7}{'dd_max':>8}"
    print(header + f"{'markout':>9}{'volume':>8}{'|pos|':>6}{'kills':>6}")
    for group, strategy, s in groups:
        print(
            f"{group:<16}{strategy:<24}{s['pnl_mean']:>8.2f}{s['pnl_std']:>8.2f}{s['pnl_worst']:>8.2f}"
            f"{s['drawdown_mean']:>7.2f}{s['drawdown_worst']:>8.2f}{s['markout_ticks']:>9.2f}"
            f"{s['volume_mean']:>8.0f}{s['max_abs_position']:>6}{s['kill_switches']:>6}"
        )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Multi-regime market-making benchmark")
    parser.add_argument("--seeds", type=int, default=10)
    parser.add_argument("--seed-base", type=int, default=1_000)
    parser.add_argument("--steps", type=int, default=1_000)
    parser.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    parser.add_argument("--out", type=Path, default=Path("results/benchmark.json"))
    parser.add_argument("--ablation", action="store_true")
    parser.add_argument("--tune", action="store_true")
    args = parser.parse_args(argv)
    if args.seeds < 1 or args.steps < 100 or args.workers < 1:
        parser.error("require --seeds >= 1, --steps >= 100, --workers >= 1")

    if args.tune:
        run_tuning(args.steps, args.workers, args.out.with_name("tuning.json"))
        return 0
    if args.ablation:
        run_ablation(args.steps, args.workers, args.out.with_name("ablation.json"))
        return 0

    started = time.perf_counter()
    seeds = range(args.seed_base, args.seed_base + args.seeds)
    jobs = build_jobs(seeds, args.steps)
    with ProcessPoolExecutor(args.workers) as pool:
        rows = [row for batch in pool.map(run_job, jobs, chunksize=4) for row in batch]

    solo = [r for r in rows if r["mode"] == SOLO]
    arena = [r for r in rows if r["mode"] == ARENA]

    def group(source: Sequence[dict], regime: str | None, strategy: str) -> dict:
        return summarise([r for r in source if r["strategy"] == strategy and regime in (None, r["regime"])])

    by_regime = [(g.name, n, group(solo, g.name, n)) for g in REGIMES for n in STRATEGIES]
    overall = [("solo", n, group(solo, None, n)) for n in STRATEGIES]
    head_to_head = [("arena", n, group(arena, None, n)) for n in STRATEGIES]
    comparisons = {
        baseline: {m: paired_difference(solo, baseline, m) for m in ("pnl", "max_drawdown", "markout_ticks")}
        for baseline in STRATEGIES
        if baseline != CANDIDATE
    }
    stress = {
        regime: {
            baseline: {
                m: paired_difference([r for r in solo if r["regime"] == regime], baseline, m)
                for m in ("pnl", "max_drawdown")
            }
            for baseline in comparisons
        }
        for regime in STRESS_REGIMES
    }
    digest = hashlib.sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest()
    violations = sum(not (r["conserved"] and r["within_limit"]) for r in rows)
    latency = latency_profile(max(args.steps, 2_000), args.seed_base)

    print_table("PER REGIME (each strategy alone against the opponent field)", by_regime)
    print_table("ALL REGIMES (solo)", overall)
    print_table("ARENA (all three market makers in one book)", head_to_head)
    print(f"\nPAIRED DIFFERENCE {CANDIDATE} minus baseline (95% bootstrap CI)")
    for baseline, metrics in comparisons.items():
        for metric, d in metrics.items():
            print(f"  vs {baseline:<16}{metric:<15}{d['mean']:>8.2f}  [{d['ci_low']:.2f}, {d['ci_high']:.2f}]  n={d['pairs']}")
    for regime, baselines in stress.items():
        print(f"\nPAIRED DIFFERENCE in {regime} regime")
        for baseline, metrics in baselines.items():
            for metric, d in metrics.items():
                print(f"  vs {baseline:<16}{metric:<15}{format_interval(d)}  n={d['pairs']}")
    print("\nDECISION LATENCY (wall clock, machine dependent)")
    for name, p in latency.items():
        print(
            f"  {name:<19}p50 {p['p50_us']:.1f}us  p99 {p['p99_us']:.1f}us  max {p['max_us']:.0f}us"
            f"  engine {p['engine_ticks_per_second']:.0f} ticks/s"
        )
    elapsed = time.perf_counter() - started
    print(f"\nseeds {seeds.start}-{seeds.stop - 1}  steps {args.steps}  sessions {len(jobs)}")
    print(f"invariant violations {violations}  result digest {digest[:16]}  elapsed {elapsed:.1f}s")

    report = {
        "environment": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "cpus": os.cpu_count(),
            "seeds": [seeds.start, seeds.stop - 1],
            "steps": args.steps,
        },
        "digest": digest,
        "invariant_violations": violations,
        "by_regime": [{"regime": g, "strategy": n, **s} for g, n, s in by_regime],
        "overall": {n: s for _, n, s in overall},
        "arena": {n: s for _, n, s in head_to_head},
        "paired": comparisons,
        "stress_paired": stress,
        "latency": latency,
        "sessions": rows,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=1))
    print(f"report written to {args.out}")
    return 1 if violations else 0


if __name__ == "__main__":
    sys.exit(main())
