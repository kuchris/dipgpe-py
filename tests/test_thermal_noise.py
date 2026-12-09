import math

import torch

from dipgpe.thermal_noise import KAPPA, R, BoseNoise, bose_weight, spectral_factor
from util import C128, DEVICE


def test_spectral_factor_fits_the_bose_weight():
    """|H(x)|^2 against w(x) = x / (e^x - 1): relative error below 1e-3 for |x| <= 3 (the fit gives
    4.8e-4) and absolute error below 1e-3 up to |x| = 1000 (4.2e-4); H(0) = 1; |H| even in x."""
    x = torch.linspace(0, 3, 30001, dtype=torch.float64)
    assert float((spectral_factor(x).abs() ** 2 / bose_weight(x) - 1).abs().max()) < 1e-3
    xb = torch.logspace(math.log10(3), 3, 20001, dtype=torch.float64)
    assert float((spectral_factor(xb).abs() ** 2 - bose_weight(xb)).abs().max()) < 1e-3
    assert abs(complex(spectral_factor(torch.tensor(0.0))) - 1) < 1e-12
    assert float((spectral_factor(-xb).abs() - spectral_factor(xb).abs()).abs().max()) < 1e-12


def _autocovariance(T, h, k, kappa=KAPPA, r=R):
    """<z_{n+k} z_n*> for z_n = h^{-1/2} int over step n of xi, with <xi(t + tau) xi*(t)> =
    T^2 sum_lm r_l r_m e^{-a_l |tau|} / (a_l + a_m), a = kappa T."""
    a = torch.tensor(kappa, dtype=torch.float64) * T
    rr = torch.tensor(r, dtype=torch.float64)
    c = T * T * rr * (rr[None, :] / (a[:, None] + a[None, :])).sum(1)          # weight of e^{-a_l |tau|}
    if k == 0:
        inner = 2 * (h / a + torch.expm1(-a * h) / a ** 2)
    else:
        inner = torch.exp(-a * (k - 1) * h) * torch.expm1(-a * h) ** 2 / a ** 2
    return float((c * inner).sum() / h)


def test_increments_have_the_exact_autocovariance():
    """20000 modes, 600 steps: the sample autocovariance of the increments matches the exact one of
    the continuous process integrated over steps (lags 0-30), from the first step on (stationary start)."""
    T, h, M, N = 2.0, 0.05, 20000, 600
    gen = torch.Generator(device=DEVICE).manual_seed(3)
    noise = BoseNoise((M,), T, h, device=DEVICE, dtype=C128, generator=gen, chunk=7000)
    z = torch.stack([noise.increment() for _ in range(N)])                   # (N, M)
    R0 = _autocovariance(T, h, 0)
    for k in (0, 1, 2, 3, 5, 10, 20, 30):
        emp = complex((z[k:] * z[: N - k].conj()).mean())
        assert abs(emp - _autocovariance(T, h, k)) < 4e-3 * R0, (k, emp, _autocovariance(T, h, k))
    first = float((z[0].abs() ** 2).mean())
    assert abs(first / R0 - 1) < 5 / math.sqrt(M), (first, R0)


def test_white_limit_gives_standard_normal_increments():
    """One fast process (H = kappa / (kappa - i x) ~ 1): the increments are complex standard normal
    up to 1 / (a h), and uncorrelated between steps."""
    T, h, M = 1.0, 0.01, 50000
    gen = torch.Generator(device=DEVICE).manual_seed(4)
    noise = BoseNoise((M,), T, h, device=DEVICE, dtype=C128, generator=gen, kappa=(1e5,), r=(1e5,))
    z0, z1 = noise.increment(), noise.increment()
    assert abs(float((z0.abs() ** 2).mean()) - 1) < 5 / math.sqrt(M)
    assert abs(float((z0.real ** 2).mean()) - 0.5) < 5 / math.sqrt(M)
    assert abs(complex((z1 * z0.conj()).mean())) < 5 / math.sqrt(M)
