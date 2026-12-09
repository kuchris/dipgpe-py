"""Coloured noise with the Bose spectrum for a thermal-only, Bose-calibrated SPGPE bath.

In the frame rotating at mu, simple-growth SPGPE noise with the power spectrum

    S(nu) = 2 gamma k_B T w(|nu| / k_B T),   w(x) = x / (e^x - 1),

gives every harmonic (Bogoliubov) mode its Bose occupation n_B(omega), in the linear,
weak-damping, secular limit: the quantum fluctuation-dissipation relation without the vacuum
half (docs/reports/C3a_v2_quantum_thermostat_design.md). This module generates the unit part:
for each of ``shape`` independent modes, a stationary complex Gaussian process xi(t) with the
power spectrum |H(nu / k_B T)|^2, where

    H(x) = sum_j r_j / (kappa_j - i x),   H(0) = 1,

is a fitted spectral factor of w (16 terms, tools/fit_bose_noise_filter.py). The fit has
|H|^2 / w - 1 below 4.8e-4 for |x| <= 3 and |H|^2 - w below 4.2e-4 beyond. The process is
xi = k_B T sum_j r_j X_j, the output of 16 Ornstein-Uhlenbeck fields

    dX_j = -kappa_j k_B T X_j dt + dW,

driven by one complex white noise per mode (<|dW|^2> = dt). :class:`BoseNoise` advances them
exactly over a step h, as a joint Gaussian of the new fields and the step integral, and returns
the increments z = h^{-1/2} int xi dt. These are complex standard normal in the white limit
(H = 1), as the classical bath's increments are.
"""

from __future__ import annotations

import math

import torch

KAPPA = (0.002, 0.003870484465391301, 0.007490324998417699, 0.01449559327355391, 0.028052484290960533,
         0.05428835233189814, 0.10506111217615066, 0.20331870129726218, 0.39347093744729367, 0.7614615754863511,
         1.473612599456155, 2.85179733709997, 5.518918645844856, 10.680444442250465, 20.669247148602658, 40.0)
R = (1.2632684481385226e-06, 5.316936447809187e-06, -3.072943915478892e-05, 0.0001804815600683798,
     -0.00041365915632727716, 0.0017241708814071514, -0.0019699933151857097, 0.01577236699103461,
     0.01180347324858677, 0.43059236774911414, 7.350208372753647, -24.997046892931056, 32.25891279334671,
     -23.702851263000426, 10.86844060046373, -2.2356176925807705)


def bose_weight(x):
    """w(x) = |x| / (e^|x| - 1) (1 at x = 0), elementwise on a float64 tensor."""
    x = torch.as_tensor(x, dtype=torch.float64).abs()
    return torch.where(x > 1e-12, x / torch.expm1(x.clamp(1e-12, 700.0)), torch.ones_like(x))


def spectral_factor(x, kappa=KAPPA, r=R):
    """H(x) = sum_j r_j / (kappa_j - i x) (complex128)."""
    x = torch.as_tensor(x, dtype=torch.float64)
    k = torch.tensor(kappa, dtype=torch.float64)
    c = torch.tensor(r, dtype=torch.complex128)
    return (c / (k - 1j * x[..., None])).sum(-1)


def _factor(C, rtol=0.0):
    """L with L L^T = C for a real symmetric positive semi-definite C: the eigenvectors scaled by
    sqrt(eigenvalue), keeping those above rtol times the largest (the rest is round-off)."""
    lam, V = torch.linalg.eigh(C)
    keep = lam > rtol * float(lam.max())
    return V[:, keep] * lam[keep].sqrt()


class BoseNoise:
    """Increments of the coloured noise for ``shape`` independent modes, each a step of length
    ``step`` (k_B T = ``temperature``, both in the model's units). The fields start in their
    stationary state, so the increments are stationary from the first one; ``generator`` (on
    ``device``) makes them reproducible.

    Over a step, the new fields and the step integral are drawn from their exact joint Gaussian.
    Its covariance has numerical rank ~5 out of K + 1 = 17 (the slow fields see nearly the same
    noise within a step), so the directions below 1e-13 of the largest eigenvalue are dropped. All
    coefficients are real, so the work is real arithmetic on interleaved (re, im) parts, in chunks
    of ``chunk`` modes."""

    def __init__(self, shape, temperature, step, *, device="cpu", dtype=torch.complex64, generator=None,
                 kappa=KAPPA, r=R, chunk=1 << 17):
        if temperature <= 0 or step <= 0:
            raise ValueError("BoseNoise needs a positive temperature and step")
        self.shape, self.step, self.dtype, self.device = tuple(shape), float(step), dtype, device
        self.generator, self.chunk = generator, int(chunk)
        self.size = math.prod(self.shape)
        rdt = torch.float64 if dtype == torch.complex128 else torch.float32
        T, h = float(temperature), self.step
        a = torch.tensor(kappa, dtype=torch.float64) * T
        rr = torch.tensor(r, dtype=torch.float64)
        K = len(a)
        e = -torch.expm1(-a * h) / a                          # int_0^h e^{-a u} du
        S = a[:, None] + a[None, :]
        Cxx = -torch.expm1(-S * h) / S                         # <eta_j eta_l*>
        Cxi = T * ((rr / a)[None, :] * (e[:, None] - Cxx)).sum(1)                     # <eta_j zeta*>
        g = h - e[:, None] - e[None, :] + Cxx                   # int (1 - e^{-a_l u})(1 - e^{-a_m u}) du
        Cii = T * T * ((rr / a)[:, None] * (rr / a)[None, :] * g).sum()               # <|zeta|^2>
        C = torch.empty((K + 1, K + 1), dtype=torch.float64)
        C[:K, :K], C[:K, K], C[K, :K], C[K, K] = Cxx, Cxi, Cxi, Cii
        L = _factor(C, rtol=1e-13)
        self.K, self.rank = K, L.shape[1]
        self.L = L.to(device, rdt)                              # (K + 1, rank): noise of (X, step integral)
        self.D = torch.exp(-a * h).to(device, rdt)[:, None]
        self.m = (T * rr * e).to(device, rdt)                   # step integral = m . X(t) + noise
        P = _factor(1.0 / S).to(device, rdt)                    # stationary <X_j X_l*> = 1 / (a_j + a_l)
        n0 = torch.randn((P.shape[1], self.size), dtype=dtype, device=device, generator=generator)
        self.X = P @ torch.view_as_real(n0).reshape(P.shape[1], -1)        # (K, 2 size): interleaved (re, im)

    def increment(self):
        """The next z, shape ``shape``: h^{-1/2} times the integral of xi over the next step."""
        out = torch.empty(2 * self.size, dtype=self.X.dtype, device=self.device)
        scale = 1.0 / math.sqrt(self.step)
        for s in range(0, self.size, self.chunk):
            stop = min(self.size, s + self.chunk)
            n = torch.randn((self.rank, stop - s), dtype=self.dtype, device=self.device, generator=self.generator)
            noise = self.L @ torch.view_as_real(n).reshape(self.rank, -1)          # (K + 1, 2 chunk)
            X = self.X[:, 2 * s:2 * stop]
            torch.add(self.m @ X, noise[self.K], out=out[2 * s:2 * stop]).mul_(scale)
            X.mul_(self.D).add_(noise[: self.K])
        return torch.view_as_complex(out.view(-1, 2)).reshape(self.shape)
