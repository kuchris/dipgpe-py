"""Adaptive multilevel splitting (dipgpe.ams) against direct simulation of the same chain.

Overdamped double well U = (x^2 - 1)^2, Euler-Maruyama with dt = 2e-3 at eps = 0.08; A = {x <= -0.9},
B = {x >= 0.9}, start x0 = -0.5. The probability of reaching B before A (about 1e-3) from AMS
must agree with brute-force simulation of the same discrete chain, and with the continuous-time
committor to within the time-step bias.
"""

import math

import pytest
import torch

from dipgpe.ams import ams

pytestmark = pytest.mark.slow

EPS, DT, X0, XA, XB = 0.08, 2e-3, -0.5, -0.9, 0.9


def make_chain(seed):
    gen = torch.Generator().manual_seed(seed)

    def advance(x):
        drift = -4 * x * (x * x - 1)
        return x + drift * DT + math.sqrt(2 * EPS * DT) * torch.randn(x.shape, dtype=x.dtype, generator=gen)

    def classify(x):
        v = x[:, 0]
        return v.clone(), v <= XA, v >= XB

    return advance, classify


def direct(n, seed):
    advance, classify = make_chain(seed)
    x = torch.full((n, 1), X0, dtype=torch.float64)
    hits = 0
    while x.shape[0]:
        x = advance(x)
        _, a, b = classify(x)
        hits += int(b.sum())
        x = x[~(a | b)]
    return hits / n


def committor():
    U = lambda y: (y * y - 1) ** 2
    y = torch.linspace(XA, XB, 200001, dtype=torch.float64)
    w = torch.exp(U(y) / EPS)
    c = torch.cumsum(w, 0)
    return float(c[torch.searchsorted(y, torch.tensor(X0, dtype=torch.float64))] / c[-1])


def test_ams_matches_direct_simulation():
    p_direct = direct(400_000, seed=1)
    advance, classify = make_chain(2)
    out = ams(torch.full((16 * 200, 1), X0, dtype=torch.float64), 200, 20, advance, classify, 0.01,
              dt=DT, batch=4000, pool_capacity=200_000, seed=3)
    p = torch.tensor(out["p"])
    mean, err = float(p.mean()), float(p.std() / math.sqrt(len(p)))
    err_direct = math.sqrt(p_direct / 400_000)
    assert not any(out["extinct"])
    assert abs(mean - p_direct) < 4 * math.hypot(err, err_direct), (mean, err, p_direct, err_direct)
    assert abs(mean / committor() - 1) < 0.15, (mean, committor())
