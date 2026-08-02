"""
How many seeds does it take to know which method is better?

A reported benchmark number is a draw from a distribution, not a measurement.
Three things move it: which training seed you got, which items are in the
benchmark, and which completions you sampled. Only the last shrinks with avg@k.

This module simulates the whole reporting pipeline, so you can ask the question
that actually matters before you run anything: given this benchmark, this seed
variance, and a true difference of d, how often does the reported comparison
get the sign right?

Everything here is a simulation of a measurement process. No claim is made about
any specific published result.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Benchmark:
    """A benchmark as an instrument, not a dataset."""
    name: str
    n_items: int          # problems in the set
    k_samples: int        # completions per problem (avg@k); 1 for greedy
    concentration: float  # Beta concentration of per-item pass rates.
                          # low  -> bimodal, items are solved or not (AIME)
                          # high -> graded, partial credit spread (MMLU)


BENCHMARKS = [
    Benchmark("AIME 2024",        30,   32, 0.35),
    Benchmark("AIME 2025",        30,   32, 0.35),
    Benchmark("GPQA Diamond",     198,   1, 0.60),
    Benchmark("HumanEval",        164,   1, 0.50),
    Benchmark("MATH-500",         500,   1, 0.80),
    Benchmark("SWE-bench Verified", 500, 1, 0.40),
    Benchmark("GSM8K",           1319,   1, 1.20),
    Benchmark("MMLU",           14042,   1, 2.00),
]


def report(p_true: float, bm: Benchmark, sigma_seed: float,
           rng: np.random.Generator) -> float:
    """
    One number, the way one actually gets produced.

    1. training lands somewhere near the method's true quality
    2. the benchmark's items have their own difficulty spread
    3. k completions per item are sampled and scored
    """
    p_run = float(np.clip(rng.normal(p_true, sigma_seed), 1e-3, 1 - 1e-3))
    a = bm.concentration * p_run
    b = bm.concentration * (1.0 - p_run)
    q = rng.beta(a, b, bm.n_items)
    if bm.k_samples == 1:
        scored = rng.random(bm.n_items) < q
        return float(scored.mean())
    return float((rng.binomial(bm.k_samples, q) / bm.k_samples).mean())


def p_correct_sign(p_a: float, p_b: float, bm: Benchmark, sigma_seed: float,
                   n_seeds: int = 1, trials: int = 4000, seed: int = 0) -> float:
    """
    Probability the reported ordering matches the true ordering.

    0.5 is a coin flip. Note the floor: this cannot go below 0.5 for a real
    difference, so the interesting range is narrow and the honest reading is
    how far above chance you are.
    """
    rng = np.random.default_rng(seed)
    truth = p_a > p_b
    hits = 0
    for _ in range(trials):
        ra = np.mean([report(p_a, bm, sigma_seed, rng) for _ in range(n_seeds)])
        rb = np.mean([report(p_b, bm, sigma_seed, rng) for _ in range(n_seeds)])
        if ra == rb:
            hits += 0.5
        elif (ra > rb) == truth:
            hits += 1
    return hits / trials


def seeds_needed(p_a: float, p_b: float, bm: Benchmark, sigma_seed: float,
                 target: float = 0.95, cap: int = 64,
                 trials: int = 2500, seed: int = 0) -> int | None:
    """Smallest seed count reaching the target probability of a correct sign."""
    n = 1
    while n <= cap:
        if p_correct_sign(p_a, p_b, bm, sigma_seed, n, trials, seed) >= target:
            return n
        n = n * 2 if n < 8 else n + 8
    return None


def detectable_gap(bm: Benchmark, sigma_seed: float, base: float = 0.20,
                   n_seeds: int = 1, target: float = 0.95,
                   trials: int = 2000, seed: int = 0) -> float | None:
    """Smallest true difference resolvable at the target rate, in points."""
    for gap in np.arange(0.005, 0.301, 0.005):
        if p_correct_sign(base + gap, base, bm, sigma_seed,
                          n_seeds, trials, seed) >= target:
            return float(gap)
    return None


def _table() -> None:
    SIG = 0.015   # 1.5 points of training-seed spread, typical for RL post-training
    BASE, GAP = 0.20, 0.02

    print("Simulated measurement of a 2.0 point true difference at 20% accuracy")
    print(f"training seed spread: {SIG*100:.1f} points, 4000 trials each\n")
    print(f"{'benchmark':<22}{'items':>7}{'k':>5}{'1 seed':>10}{'3':>8}{'5':>8}{'10':>8}")
    print("-" * 68)
    for bm in BENCHMARKS:
        row = [p_correct_sign(BASE + GAP, BASE, bm, SIG, n, 4000, 7)
               for n in (1, 3, 5, 10)]
        print(f"{bm.name:<22}{bm.n_items:>7}{bm.k_samples:>5}"
              + "".join(f"{v:>8.1%}" for v in row))

    print("\n\nSeeds required for a 95% chance of the right ordering")
    print(f"{'benchmark':<22}{'2.0 pt gap':>14}{'5.0 pt gap':>14}")
    print("-" * 50)
    for bm in BENCHMARKS:
        a = seeds_needed(BASE + 0.02, BASE, bm, SIG, 0.95, 64, 2000, 3)
        b = seeds_needed(BASE + 0.05, BASE, bm, SIG, 0.95, 64, 2000, 3)
        f = lambda v: f"{v}" if v else "> 64"
        print(f"{bm.name:<22}{f(a):>14}{f(b):>14}")

    print("\n\nSmallest gap a single run can resolve at 95%")
    print(f"{'benchmark':<22}{'sigma=0.5pt':>13}{'1.5pt':>10}{'3.0pt':>10}")
    print("-" * 56)
    for bm in BENCHMARKS:
        vals = []
        for s in (0.005, 0.015, 0.030):
            g = detectable_gap(bm, s, BASE, 1, 0.95, 1500, 11)
            vals.append(f"{g*100:.1f} pt" if g else "> 30 pt")
        print(f"{bm.name:<22}" + "".join(f"{v:>13}" if i == 0 else f"{v:>10}"
                                         for i, v in enumerate(vals)))


if __name__ == "__main__":
    _table()
