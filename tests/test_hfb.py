"""Physics gates for finite-temperature HFB-Popov and dipolar thermal fluctuations (dipgpe.hfb).

1. semiclassical_density: matches exact Bose polylogarithms in 1D, 2D and 3D (including the
   3D ideal-gas critical density zeta(3/2) (T / 2 pi)^(3/2)).
2. hfb_popov (ideal 1D harmonic trap, g = 0): reproduces the exact discrete Bose-Einstein
   condensate fraction and thermal density profile, and mu = omega / 2.
3. hfb_popov (uniform 1D interacting contact gas): reproduces the exact Griffin (1996) Popov
   chemical potential mu = g (n0 + 2 n_tilde), gapless Bogoliubov spectrum, and T = 0 quantum
   depletion.
4. hfb_popov (3D trapped dipolar + contact + LHY BEC): converges self-consistently, reduces to
   ground_state at T = 0, and exhibits the bimodal thermal halo pushed out by 2 g n0.
5. ThermalFluctuation (Sanchez-Baena et al., Nat. Commun. 2023): matches the exact high-T
   ideal-gas limit, Lee-Yang sqrt(n) cusp, low-T Landau 3D phonon free energy -pi^2 T^4/(90 c^3),
   exact functional derivatives for dipolar eps_dd > 1, real-time energy conservation in SplitStep,
   and exact Bogoliubov sound speed c^2 = n d(mu)/dn.
"""

import math

import pytest
import torch

import dipgpe
from dipgpe.hfb import ThermalFluctuation, hfb_popov, semiclassical_density
from dipgpe.noise import hermite_functions
from util import C128, DEVICE


def polylog(s, z, terms=400):
    m = torch.arange(1, terms + 1, dtype=torch.float64)
    return float(((z ** m) / (m ** s)).sum())


def test_semiclassical_density_matches_exact_bose_polylogarithms():
    T = 2.5
    # 3D critical density at Delta = 0, e_cut = 0: zeta(3/2) (T / 2 pi)^(3/2)
    zeta_3_2 = 2.6123753486854883
    n_c = float(semiclassical_density(3, torch.tensor([0.0]), 0.0, T, e_cut=0.0)[0])
    exact_nc = zeta_3_2 * (T / (2 * math.pi)) ** 1.5
    assert abs(n_c / exact_nc - 1) < 1e-8, (n_c, exact_nc)

    # 1D, 2D, 3D at finite Delta > 0, e_cut = 0: g_{d/2}(e^{-Delta/T}) / lambda_T^d
    delta = 0.7
    z = math.exp(-delta / T)
    for d in (1, 2, 3):
        val = float(semiclassical_density(d, torch.tensor([delta], dtype=torch.float64), 0.0, T, e_cut=0.0)[0])
        exact = polylog(0.5 * d, z) * (T / (2 * math.pi)) ** (0.5 * d)
        assert abs(val / exact - 1) < 1e-10, (d, val, exact)

    # Cutoff reduces density monotonically and vanishes for e_cut >> T
    n_lo = float(semiclassical_density(3, torch.tensor([0.0]), 0.0, T, e_cut=1.0)[0])
    n_hi = float(semiclassical_density(3, torch.tensor([0.0]), 0.0, T, e_cut=5.0)[0])
    assert 0.0 < n_hi < n_lo < n_c


def test_hfb_popov_ideal_1d_harmonic_trap():
    """g = 0 in a 1D harmonic trap (omega = 1): exact condensate fraction and thermal density."""
    grid = dipgpe.Grid(128, 20.0, dtype=C128, device=DEVICE)
    model = dipgpe.GPE(grid, dipgpe.Potential(dipgpe.harmonic(grid)))
    N, T = 200.0, 4.0
    psi0 = dipgpe.normalize(grid, dipgpe.gaussian(grid), N)
    psi, n_th, info = hfb_popov(model, psi0, T, n_modes=32, semiclassical_tail=False, tol=1e-8)
    assert info["converged"] and info["condensed"]
    assert abs(info["mu"] - 0.5) < 1e-7
    # Exact sum over n = 1..32 of 1 / (exp(n / T) - 1)
    ns = torch.arange(1, 33, dtype=torch.float64)
    occ_exact = 1.0 / torch.expm1(ns / T)
    N_th_exact = float(occ_exact.sum())
    assert abs(info["N_th"] - N_th_exact) < 1e-4 * N_th_exact, (info["N_th"], N_th_exact)
    assert abs(info["N0"] - (N - N_th_exact)) < 1e-4 * N
    # Exact spatial profile sum_{n=1}^{32} |phi_n(x)|^2 n_B(n)
    x = grid.x64[0].reshape(-1).cpu()
    phi = torch.stack(hermite_functions(x, 32, omega=1.0))[1:]
    n_exact = ((phi ** 2) * occ_exact[:, None]).sum(0)
    assert float((n_th.cpu() - n_exact).abs().max()) < 1e-4 * float(n_exact.max())

    # With semiclassical tail, n_modes = 14 gives the full sum (including n > 14) within ~1%
    _, _, info_tail = hfb_popov(model, psi0, T, n_modes=14, semiclassical_tail=True, tol=1e-7)
    N_th_full = float((1.0 / torch.expm1(torch.arange(1, 200, dtype=torch.float64) / T)).sum())
    assert abs(info_tail["N_th"] / N_th_full - 1) < 0.02, (info_tail["N_th"], N_th_full)


def test_hfb_popov_uniform_interacting_1d_contact_gas():
    """Uniform periodic 1D contact gas: exact Griffin (1996) Popov chemical potential
    mu = g (n0 + 2 n_tilde), gapless Bogoliubov dispersion, and T = 0 quantum depletion."""
    L, N_pts, g, N, T = 16.0, 64, 0.2, 160.0, 3.0
    grid = dipgpe.Grid(N_pts, L, dtype=C128, device=DEVICE)
    model = dipgpe.GPE(grid, dipgpe.Contact(g))
    psi0 = torch.full(grid.shape, math.sqrt(N / L), dtype=C128, device=DEVICE)
    n_modes = 20                                       # 10 degenerate +-k pairs
    psi, n_th, info = hfb_popov(model, psi0, T, n_modes=n_modes, semiclassical_tail=False, tol=1e-8)
    assert info["converged"] and info["condensed"]
    n0 = info["N0"] / L
    nt = info["N_th"] / L
    # Exact Popov chemical potential mu = g (n0 + 2 n_tilde)
    assert abs(info["mu"] - g * (n0 + 2 * nt)) < 1e-7, (info["mu"], g * (n0 + 2 * nt))
    # Exact modal thermal density from uniform Bogoliubov formula:
    # u_k^2 + v_k^2 = (e_k + g n0) / w_k, summed over m = +-1 .. +-10
    k1 = 2 * math.pi / L
    N_th_analytic = 0.0
    for m in range(1, n_modes // 2 + 1):
        ek = 0.5 * (m * k1) ** 2
        wk = math.sqrt(ek * (ek + 2 * g * n0))
        u2_plus_v2 = (ek + g * n0) / wk
        N_th_analytic += 2.0 * u2_plus_v2 / math.expm1(wk / T)
    assert abs(info["N_th"] / N_th_analytic - 1) < 1e-5, (info["N_th"], N_th_analytic)
    # Uniform spatial density
    assert float(n_th.std() / n_th.mean()) < 1e-7

    # T = 0 quantum depletion: sum_{k != 0} v_k^2
    _, _, info_q = hfb_popov(model, psi0, 0.0, n_modes=n_modes, semiclassical_tail=False,
                             quantum_depletion=True, tol=1e-8)
    n0_q = info_q["N0"] / L
    N_q_analytic = 0.0
    for m in range(1, n_modes // 2 + 1):
        ek = 0.5 * (m * k1) ** 2
        wk = math.sqrt(ek * (ek + 2 * g * n0_q))
        v2 = 0.5 * ((ek + g * n0_q) / wk - 1.0)
        N_q_analytic += 2.0 * v2
    assert abs(info_q["N_th"] / N_q_analytic - 1) < 1e-5, (info_q["N_th"], N_q_analytic)


@pytest.mark.slow
def test_hfb_popov_3d_trapped_dipolar_bec():
    """3D trapped dipolar + contact + LHY BEC at finite T: reduces to ground_state at T = 0,
    converges self-consistently at T > 0, and forms a bimodal thermal halo outside the core."""
    grid = dipgpe.Grid((24, 24, 24), 14.0, dtype=C128, device=DEVICE)
    a_s, a_dd = 0.06, 0.05
    model = dipgpe.GPE(grid, dipgpe.Potential(dipgpe.harmonic(grid)),
                       dipgpe.Contact(4 * math.pi * a_s),
                       dipgpe.Dipolar(grid, 4 * math.pi * a_dd, direction=(0, 0, 1), cutoff="sphere"),
                       dipgpe.LHY(dipgpe.lhy_coefficient(a_s, a_dd)))
    N = 100.0
    seed = dipgpe.normalize(grid, dipgpe.gaussian(grid), N)
    # LHY + quantum_depletion=True must be rejected (double-counting guard)
    with pytest.raises(ValueError, match="double-count"):
        hfb_popov(model, seed, 2.0, quantum_depletion=True)
    # T = 0 reproduces ground_state exactly
    psi_0, n_th_0, info_0 = hfb_popov(model, seed, 0.0)
    gs, gs_info = dipgpe.ground_state(model, seed)
    assert info_0["N_th"] == 0.0 and abs(info_0["mu"] - float(gs_info["mu"])) < 1e-9
    # Finite T = 2.0: bimodal density where <r^2>_thermal > <r^2>_condensate
    psi_T, n_th_T, info_T = hfb_popov(model, psi_0, 2.0, n_modes=10, semiclassical_tail=True, tol=1e-4)
    assert info_T["converged"] and info_T["condensed"]
    assert 0.05 < info_T["N_th"] / N < 0.8
    r2 = grid.r2().to(torch.float64)
    r2_cond = float(grid.integrate(r2 * dipgpe.density(psi_T).to(torch.float64)) / info_T["N0"])
    r2_th = float(grid.integrate(r2 * n_th_T) / info_T["N_th"])
    assert r2_th > r2_cond, (r2_th, r2_cond)


def test_thermal_fluctuation_exact_limits_and_dipolar_thermodynamics():
    """ThermalFluctuation (Sanchez-Baena et al. 2023): ideal-gas high-T limit, Lee-Yang sqrt(n)
    cusp, low-T Landau 3D phonon limit, dipolar derivatives, SplitStep conservation and BdG sound."""
    # 1. Contact-only (a_dd = 0): exact high-T ideal gas limit and low-T Landau phonon limit
    a_s, T = 0.05, 2.0
    g = 4 * math.pi * a_s
    term = ThermalFluctuation(a_s, 0.0, T)
    zeta_3_2 = 2.6123753486854883

    # n -> 0 limit: dmu_th(0) = g * zeta(3/2) * (T / 2 pi)^(3/2)
    dmu0 = float(term.local(torch.tensor([0.0], dtype=torch.float64))[0])
    exact_dmu0 = g * zeta_3_2 * (T / (2 * math.pi)) ** 1.5
    assert abs(dmu0 / exact_dmu0 - 1) < 1e-7, (dmu0, exact_dmu0)

    # Small-n Lee-Yang sqrt(n) cusp: dmu(n) - dmu(0) = -(T / pi) g^(3/2) sqrt(n) + O(n)
    n_small = 1e-6
    dmu_small = float(term.local(torch.tensor([n_small], dtype=torch.float64))[0])
    cusp = -(T / math.pi) * (g ** 1.5) * math.sqrt(n_small)
    assert abs((dmu_small - dmu0) / cusp - 1) < 1e-2, (dmu_small - dmu0, cusp)

    # Low-T / large-n Landau 3D phonon limit (g n / T = 1000 >> 1)
    n_hi = 1000.0 * T / g
    c_s = math.sqrt(g * n_hi)
    f_hi = float(term.free_energy_density(torch.tensor([n_hi], dtype=torch.float64))[0])
    f_phonon = -(math.pi ** 2) * (T ** 4) / (90.0 * c_s ** 3)
    assert abs(f_hi / f_phonon - 1) < 1e-3, (f_hi, f_phonon)
    dmu_hi = float(term.local(torch.tensor([n_hi], dtype=torch.float64))[0])
    dmu_phonon = (math.pi ** 2) * (T ** 4) / (60.0 * (g ** 1.5) * (n_hi ** 2.5))
    assert abs(dmu_hi / dmu_phonon - 1) < 2e-3, (dmu_hi, dmu_phonon)

    # Deep phonon asymptotic branch (g n / T = 2e5 > 300^2 = 9e4) and spline/asymptotic continuity
    n_asymp = 2e5 * T / g
    c_s_a = math.sqrt(g * n_asymp)
    f_a = float(term.free_energy_density(torch.tensor([n_asymp], dtype=torch.float64))[0])
    assert abs(f_a / (-(math.pi ** 2) * (T ** 4) / (90.0 * c_s_a ** 3)) - 1) < 1e-12
    n_seam = (300.0 ** 2) * T / g
    f_seam = term.free_energy_density(torch.tensor([n_seam * (1 - 1e-4), n_seam * (1 + 1e-4)], dtype=torch.float64))
    assert abs(float(f_seam[0] / f_seam[1]) - 1.0) < 5e-4, f_seam.tolist()

    # 2. Dipolar supersolid regime (eps_dd = 1.4 > 1): exact derivative consistency
    dip_th = ThermalFluctuation(0.05, 0.07, 1.5)
    assert float(dip_th.energy_density(torch.tensor([0.0], dtype=torch.float64))[0]) == 0.0
    for n_val in (0.1, 2.0, 25.0):
        eps = 1e-6 * n_val
        ns = torch.tensor([n_val - eps, n_val, n_val + eps], dtype=torch.float64)
        e_dens = dip_th.energy_density(ns)
        u_vals = dip_th.local(ns)
        df_dn = float((e_dens[2] - e_dens[0]) / (2 * eps))
        du_dn = float((u_vals[2] - u_vals[0]) / (2 * eps))
        resp = float(dip_th.response(ns[1:2], torch.ones(1, dtype=torch.float64))[0])
        assert abs(df_dn / float(u_vals[1]) - 1) < 1e-6, (n_val, df_dn, float(u_vals[1]))
        assert abs(du_dn / resp - 1) < 1e-4, (n_val, du_dn, resp)

    # 3. Integrates cleanly with GPE, SplitStep (energy conserved) and BdG (exact sound speed)
    grid = dipgpe.Grid(64, 20.0, dtype=C128, device=DEVICE)
    n0 = 4.0
    model = dipgpe.GPE(grid, dipgpe.Contact(g), dip_th)
    psi_u = torch.full(grid.shape, math.sqrt(n0), dtype=C128, device=DEVICE)
    # BdG sound speed at small q (not a reciprocal lattice vector) matches c^2 = n0 * (g + d(dmu_th)/dn)
    q = 0.15
    w, _, _ = dipgpe.bdg.bogoliubov(model, psi_u, q=q, n_modes=2, tol=1e-9)
    dmu_dn = g + float(dip_th.response(torch.tensor([n0], dtype=torch.float64), torch.ones(1, dtype=torch.float64))[0])
    w_exact = math.sqrt(0.5 * q * q * (0.5 * q * q + 2 * n0 * dmu_dn))
    assert abs(float(w[0]) / w_exact - 1) < 1e-6, (float(w[0]), w_exact)
    # Real-time evolution conserves total free energy E + F_th
    k1 = 2 * math.pi / 20.0
    psi_pert = dipgpe.normalize(grid, psi_u + 0.05 * torch.cos(k1 * grid.x64[0]).to(C128), n0 * 20.0)
    E0 = float(dipgpe.energy(model, psi_pert))
    psi_end = dipgpe.SplitStep(model, 0.005).evolve(psi_pert, 100)
    E1 = float(dipgpe.energy(model, psi_end))
    assert abs((E1 - E0) / E0) < 1e-6, (E0, E1)
