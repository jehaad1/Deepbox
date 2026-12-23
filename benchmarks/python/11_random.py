"""
Benchmark 11: Random Number Generation
NumPy
"""

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
from utils import run, create_suite, header, footer

suite = create_suite("random", "NumPy")
header("Benchmark 11: Random Number Generation", "NumPy")

# NumPy's current generator. RandomState is its slower legacy one.
rng = np.random.default_rng(42)

# ── rand ────────────────────────────────────────────────

run(suite, "rand", "1K", lambda: rng.random(1000))
run(suite, "rand", "10K", lambda: rng.random(10000))
run(suite, "rand", "100K", lambda: rng.random(100000))
run(suite, "rand", "1M", lambda: rng.random(1000000))

# ── randn ───────────────────────────────────────────────

run(suite, "randn", "1K", lambda: rng.standard_normal(1000))
run(suite, "randn", "10K", lambda: rng.standard_normal(10000))
run(suite, "randn", "100K", lambda: rng.standard_normal(100000))
run(suite, "randn", "1M", lambda: rng.standard_normal(1000000))

# ── randint ─────────────────────────────────────────────

run(suite, "randint", "1K", lambda: rng.integers(0, 100, 1000, dtype=np.int32))
run(suite, "randint", "10K", lambda: rng.integers(0, 100, 10000, dtype=np.int32))
run(suite, "randint", "100K", lambda: rng.integers(0, 100, 100000, dtype=np.int32))
run(suite, "randint", "1M", lambda: rng.integers(0, 100, 1000000, dtype=np.int32))

# ── uniform ─────────────────────────────────────────────

run(suite, "uniform", "1K", lambda: rng.uniform(0, 1, 1000))
run(suite, "uniform", "10K", lambda: rng.uniform(0, 1, 10000))
run(suite, "uniform", "100K", lambda: rng.uniform(0, 1, 100000))
run(suite, "uniform", "1M", lambda: rng.uniform(0, 1, 1000000))

# ── normal ──────────────────────────────────────────────

run(suite, "normal", "1K", lambda: rng.normal(0, 1, 1000))
run(suite, "normal", "10K", lambda: rng.normal(0, 1, 10000))
run(suite, "normal", "100K", lambda: rng.normal(0, 1, 100000))
run(suite, "normal", "1M", lambda: rng.normal(0, 1, 1000000))

# ── binomial ────────────────────────────────────────────

run(suite, "binomial", "1K", lambda: rng.binomial(10, 0.5, 1000))
run(suite, "binomial", "10K", lambda: rng.binomial(10, 0.5, 10000))
run(suite, "binomial", "100K", lambda: rng.binomial(10, 0.5, 100000))

# ── poisson ─────────────────────────────────────────────

run(suite, "poisson", "1K", lambda: rng.poisson(5, 1000))
run(suite, "poisson", "10K", lambda: rng.poisson(5, 10000))
run(suite, "poisson", "100K", lambda: rng.poisson(5, 100000))

# ── exponential ─────────────────────────────────────────

run(suite, "exponential", "1K", lambda: rng.exponential(1.0, 1000))
run(suite, "exponential", "10K", lambda: rng.exponential(1.0, 10000))
run(suite, "exponential", "100K", lambda: rng.exponential(1.0, 100000))

# ── gamma ───────────────────────────────────────────────

run(suite, "gamma", "1K", lambda: rng.gamma(2.0, 1.0, 1000))
run(suite, "gamma", "10K", lambda: rng.gamma(2.0, 1.0, 10000))
run(suite, "gamma", "100K", lambda: rng.gamma(2.0, 1.0, 100000))

# ── beta ────────────────────────────────────────────────

run(suite, "beta", "1K", lambda: rng.beta(2.0, 5.0, 1000))
run(suite, "beta", "10K", lambda: rng.beta(2.0, 5.0, 10000))
run(suite, "beta", "100K", lambda: rng.beta(2.0, 5.0, 100000))

# ── choice ──────────────────────────────────────────────

pool1k = np.arange(1000, dtype=np.float32)

run(suite, "choice (replace)", "100 from 1K", lambda: rng.choice(pool1k, 100, replace=True))
run(suite, "choice (replace)", "500 from 1K", lambda: rng.choice(pool1k, 500, replace=True))
run(suite, "choice (no replace)", "100 from 1K", lambda: rng.choice(pool1k, 100, replace=False))
run(suite, "choice (no replace)", "500 from 1K", lambda: rng.choice(pool1k, 500, replace=False))

# ── shuffle ─────────────────────────────────────────────

def do_shuffle(n):
    a = np.arange(n, dtype=np.float32)
    rng.shuffle(a)

run(suite, "shuffle", "1K", lambda: do_shuffle(1000))
run(suite, "shuffle", "10K", lambda: do_shuffle(10000))

# ── permutation ─────────────────────────────────────────

run(suite, "permutation", "1K", lambda: rng.permutation(1000))
run(suite, "permutation", "10K", lambda: rng.permutation(10000))
run(suite, "permutation", "100K", lambda: rng.permutation(100000))

# ── Advanced v1.0.0 Random Generation ──────────────────

pvals = np.array([0.1, 0.2, 0.3, 0.4])
alpha = np.array([1.0, 2.0, 3.0])
category_p = np.array([1, 2, 3, 4, 5]) / 15.0

run(suite, "Generator.randomArray", "100K", lambda: np.random.default_rng(42).random(100000))
run(suite, "Generator.normalArray", "100K", lambda: np.random.default_rng(42).normal(0, 1, 100000))
run(suite, "multinomial", "1K draws", lambda: rng.multinomial(10, pvals, 1000))
run(suite, "dirichlet", "1K draws", lambda: rng.dirichlet(alpha, 1000))
run(suite, "categorical", "10K draws", lambda: rng.choice(5, size=10000, replace=True, p=category_p))
run(suite, "lognormal", "100K", lambda: rng.lognormal(0, 1, 100000))
run(suite, "weibull", "100K", lambda: rng.weibull(1.5, 100000))
run(suite, "triangular", "100K", lambda: rng.triangular(0, 0.5, 1, 100000))
run(suite, "rayleigh", "100K", lambda: rng.rayleigh(1, 100000))

footer(suite, "numpy-random.json")
