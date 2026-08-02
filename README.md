# How many seeds does it take to know which method is better?

A benchmark number is a draw from a distribution, not a measurement. Three things
move it: which training seed you got, which items are in the set, and which
completions you sampled. Only the last one shrinks when you raise avg@k.

This simulates the whole reporting pipeline so you can ask the useful question
before running anything. Given this benchmark and this seed variance, how often
does a single-run comparison get the sign right?

## The result

A true difference of **2.0 points** at 20% accuracy, with 1.5 points of
training-seed spread. Probability the reported winner is the real winner:

| benchmark | items | k | 1 seed | 3 | 5 | 10 |
|---|---|---|---|---|---|---|
| AIME 2024 | 30 | 32 | **58.3%** | 64.7% | 69.4% | 74.7% |
| AIME 2025 | 30 | 32 | **58.3%** | 64.7% | 69.4% | 74.7% |
| GPQA Diamond | 198 | 1 | 65.5% | 77.1% | 84.2% | 92.0% |
| HumanEval | 164 | 1 | 65.8% | 75.7% | 82.5% | 89.4% |
| MATH-500 | 500 | 1 | 73.0% | 85.0% | 91.4% | 97.3% |
| SWE-bench Verified | 500 | 1 | 72.1% | 85.2% | 90.6% | 96.8% |
| GSM8K | 1319 | 1 | 77.2% | 90.1% | 95.2% | 99.4% |
| MMLU | 14042 | 1 | 81.4% | 94.7% | 97.6% | ~100% |

**AIME at one seed is 58%.** That is eight points above a coin flip. It is also
where a large share of reasoning results are currently reported, usually from a
single training run.

Note the floor. This quantity cannot drop below 50% for a real difference, so the
whole scale runs from 50 to 100 and 58% is much worse than it sounds.

## Seeds needed for 95% confidence in the ordering

| benchmark | 2.0 pt gap | 5.0 pt gap |
|---|---|---|
| AIME 2024 / 2025 | **> 64** | 16 |
| GPQA Diamond | 16 | 4 |
| HumanEval | 16 | 4 |
| MATH-500 | 8 | 2 |
| SWE-bench Verified | 8 | 2 |
| GSM8K | 8 | 1 |
| MMLU | 4 | 1 |

## Smallest gap a single run can resolve at 95%

Columns are training-seed standard deviation.

| benchmark | 0.5 pt | 1.5 pt | 3.0 pt |
|---|---|---|---|
| AIME 2024 | 16.5 pt | 17.0 pt | 18.0 pt |
| GPQA Diamond | 7.5 pt | 8.0 pt | 10.5 pt |
| HumanEval | 8.0 pt | 8.5 pt | 10.5 pt |
| MATH-500 | 5.0 pt | 6.0 pt | 8.5 pt |
| SWE-bench Verified | 4.5 pt | 5.5 pt | 8.5 pt |
| GSM8K | 3.0 pt | 4.5 pt | 7.5 pt |
| MMLU | 1.5 pt | 4.0 pt | 7.5 pt |

The interesting column is the first. On AIME, going from 3.0 points of seed
spread down to 0.5 barely helps: 18.0 to 16.5. **Thirty items is the binding
constraint, not the training noise.** Raising avg@k does not fix this either,
because k only shrinks the sampling term, and with n = 30 the item term dominates.

On MMLU the same reduction takes you from 7.5 to 1.5, because there the items
are plentiful and seed variance is what is left.

## Run it

```bash
pip install numpy
python mcbench.py
```

Roughly ten minutes for the full table on one core.

```python
from mcbench import Benchmark, p_correct_sign, seeds_needed

bm = Benchmark("my eval", n_items=200, k_samples=4, concentration=0.5)
p_correct_sign(0.42, 0.40, bm, sigma_seed=0.02)   # one run
seeds_needed(0.42, 0.40, bm, sigma_seed=0.02)     # for 95%
```

## Model

One reported number is generated as:

1. Training lands near the method's true quality: `p_run ~ N(p_true, σ_seed)`
2. Per-item difficulty is drawn `Beta(c·p_run, c·(1−p_run))`, where the
   concentration `c` sets how bimodal the benchmark is. Low `c` means items are
   solved or not, which matches competition maths. High `c` means graded partial
   credit.
3. Each item is scored with `k` sampled completions.

`σ_seed` is yours to supply. If a paper reports multi-seed results you can read
it off; otherwise 1 to 2 points is a common range for RL post-training and the
tables above show how much the answer moves across that range.

## Caveats

The concentration values are chosen to reflect each benchmark's character, not
fitted to released per-item data. Fitting them would sharpen the numbers and is
the obvious next step. The model treats the two methods as independent draws,
which is conservative when runs share a base model. `p_correct_sign` measures
ordering, not statistical significance, and the two come apart when the true gap
is near zero. Nothing here evaluates any published result; the inputs are chosen
to illustrate the instrument.

## Why this exists

A single-seed comparison on a 30-item benchmark is not evidence about which
method is better. It is a measurement with a resolution limit, and that limit is
computable in advance. Reporting a benchmark's resolution alongside the score
would cost nothing and would tell a reader when a two-point difference means
something.

## License

MIT.
