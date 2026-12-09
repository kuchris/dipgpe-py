"""Quasi2DDipolar: the in-plane kernel of a flattened dipolar gas (Linscott & Blakie,
arXiv:1409.1766, Eqs. (14)-(15)) against its definition, the 3D term and Bogoliubov theory."""

import math
import sys
from pathlib import Path

import pytest
import torch

import dipgpe
from dipgpe.bdg import bogoliubov
from util import C64, C128, DEVICE


@pytest.mark.slow
def test_kernel_is_the_z_average_of_the_3d_kernel():
    """Eq. (14): U_2D(k) = int dk_z / 2 pi  g_dd (3 k_z^2 / k^2 - 1) exp(-k_z^2 l_z^2 / 2), the
    Fourier transform of |chi|^2 being exp(-k_z^2 l_z^2 / 4); limits 2 and -1 times g_dd / (sqrt(2 pi) l_z)."""
    g_dd, l_z = 0.7, 1.3
    grid = dipgpe.Grid((8, 8), 10.0, dtype=C128, device=DEVICE)
    term = dipgpe.Quasi2DDipolar(grid, g_dd, l_z=l_z)
    kz = torch.linspace(-60.0, 60.0, 400_001, dtype=torch.float64)
    h = float(kz[1] - kz[0])
    for k in (0.1, 0.5, 1.0, 2.0, 5.0):        # the dip of width k at k_z = 0 needs k >> h; k = 0 is checked below
        integrand = g_dd * (3 * kz ** 2 / (k * k + kz ** 2) - 1) * torch.exp(-kz ** 2 * l_z ** 2 / 2)
        quad = float(integrand.sum()) * h / (2 * math.pi)
        closed = float(term._kernel([torch.tensor(k, dtype=torch.float64), torch.tensor(0.0, dtype=torch.float64)]))
        assert abs(closed - quad) < 1e-8, (k, closed, quad)
    unit = g_dd / (math.sqrt(2 * math.pi) * l_z)
    assert abs(float(term.kernel[0, 0]) - 2 * unit) < 1e-14
    far = float(term._kernel([torch.tensor(400.0, dtype=torch.float64), torch.tensor(0.0, dtype=torch.float64)]))
    assert abs(far / unit + 1) < 1e-4


def test_agrees_with_the_3d_term_on_a_slab():
    """A slab sqrt(n(x)) chi(z) with n = n0 (1 + 0.3 cos k x): the 3D dipolar potential
    (dipoles along z, periodic), averaged over |chi|^2, equals the quasi-2D potential
    (up to the k = 0 constant, which the periodic 3D kernel sets to zero)."""
    Lx, Lz, l_z, g_dd, n0 = 10.0, 40.0, 1.0, 0.9, 4.0          # periodic images along z: exp(-k Lz) = 1e-11
    g3 = dipgpe.Grid((32, 4, 160), (Lx, Lx, Lz), dtype=C128, device=DEVICE)
    g2 = dipgpe.Grid((32, 4), (Lx, Lx), dtype=C128, device=DEVICE)
    x, _, z = g3.x64
    k = 2 * math.pi / Lx
    n = n0 * (1 + 0.3 * torch.cos(k * x))
    chi2 = torch.exp(-z ** 2 / l_z ** 2) / (math.sqrt(math.pi) * l_z)
    phi3 = dipgpe.Dipolar(g3, g_dd, direction=(0, 0, 1), cutoff=None).potential((n * chi2).expand(g3.shape))
    phi_avg = (phi3 * chi2).sum(dim=-1) * g3.dx[2]
    n2 = (n0 * (1 + 0.3 * torch.cos(k * g2.x64[0]))).expand(g2.shape)
    phi2 = dipgpe.Quasi2DDipolar(g2, g_dd, l_z=l_z).potential(n2)
    diff = (phi_avg - phi_avg.mean()) - (phi2 - phi2.mean())
    assert float(diff.abs().max()) < 1e-8 * float(phi2.abs().max()), float(diff.abs().max())


@pytest.mark.slow
def test_bogoliubov_spectrum_of_the_flat_gas():
    """omega^2 = e_k (e_k + 2 n0 U_2D(k)) (Linscott & Blakie Eq. (18)) for their metastable
    case nu_s = -0.301, nu_d = 1.404 at n0 = 4 (l_z = hbar omega_z = 1), where "all the
    quasiparticles have real positive energies" (their Sec. II B)."""
    n0, nu_s, nu_d, L = 4.0, -0.301, 1.404, 20.0
    grid = dipgpe.Grid((64, 64), L, dtype=C128, device=DEVICE)
    g_s, g_d = nu_s / n0, nu_d / n0
    term = dipgpe.Quasi2DDipolar(grid, g_d)
    model = dipgpe.GPE(grid, dipgpe.Contact(g_s / math.sqrt(2 * math.pi)), term)
    psi = torch.full(grid.shape, math.sqrt(n0), dtype=C128, device=DEVICE)

    def omega(kx, ky):
        kk = math.hypot(kx, ky)
        U = g_s / math.sqrt(2 * math.pi) + float(term._kernel([torch.tensor(kk, dtype=torch.float64),
                                                                 torch.tensor(0.0, dtype=torch.float64)]))
        return math.sqrt(kk * kk / 2 * (kk * kk / 2 + 2 * n0 * U))

    q = 0.05
    w, _, _ = bogoliubov(model, psi, q=q, axis=0, n_modes=4, tol=1e-9)
    k1 = 2 * math.pi / L
    exact = sorted(omega(q + i * k1, j * k1) for i in range(-3, 4) for j in range(-3, 4))[:4]
    assert max(abs(a - b) / b for a, b in zip(w.tolist(), exact)) < 1e-6, (w.tolist(), exact)
    assert all(omega(kk, 0.0) > 0 for kk in torch.linspace(0.01, 10.0, 1000).tolist())


@pytest.mark.gpu
@pytest.mark.slow
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_linscott_blakie_initial_state_and_spike_detection():
    """benchmarks/quasi2d_spike_rates.py on their set 1: the condensate fraction is "about
    0.95 at T = 0.2 hbar omega_z/k_B to 0.88 at T = 0.45" (arXiv:1409.1766v1, Sec. III B 3),
    and at T = 0.45 spikes (max |Psi|^2 > 30) form within a few 1/omega_z (Fig. 6: ln t_s ~ 0.75)."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))
    import quasi2d_spike_rates as q
    nu_s, nu_d = q.SETS[1]
    grid, model, dd = q.build(nu_s, nu_d, 192, 80.0, C64)
    for T, expected in ((0.2, 0.95), (0.45, 0.88)):
        psi = q.thermal_bogoliubov(grid, nu_s, dd, T, math.sqrt(10), 32, seed=5)
        psi = dipgpe.SplitStep(model, 0.01, bath=dipgpe.Bath(0.1, T, 1.0, cutoff=5.0, seed=7)).evolve(psi, 300)
        fraction = float((psi.mean(dim=(-2, -1)).abs() ** 2 / (psi.abs() ** 2).mean(dim=(-2, -1))).mean())
        assert abs(fraction - expected) < 0.01, (T, fraction)
    t, t_onset = q.spike_times(nu_s, nu_d, 0.45, n=16, batch=16, seed=3, t_max=30, dt=0.01, gamma=0.1, N=192,
                               L=80.0, k_cut=math.sqrt(10), threshold=30.0, check=0.1, dtype=C64, also=(22.3,))
    assert bool(torch.isfinite(t).all()) and 1.0 < q.mean_time(t, 30) < 6.0
    assert bool((t_onset[:, 0] <= t).all())                       # 22.3 is crossed on the way to 30
