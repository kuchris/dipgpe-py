"""Physics gates for the full microscopic SPGPE (number damping gamma + energy damping /
scattering epsilon; Gardiner & Davis 2003, Rooney, Bradley & Blakie, PRA 86, 053634 (2012)).

1. Pure energy damping (gamma = 0, scattering > 0, T = 0): conserves norm N, matches the exact
   dissipation rate dE/dt = -int D (M * D) dV for both local and 3D Coulomb (1/|k|) kernels,
   converges at second order in dt, and relaxes a perturbed trapped state to its ground state.
2. Pure energy damping with thermal noise (gamma = 0, scattering > 0, T > 0): conserves N on
   every stochastic trajectory (with and without a cutoff) and obeys the exact nonlinear
   canonical sphere-equipartition identity on every projected mode (strict detailed balance).
3. Full SPGPE (gamma > 0, scattering > 0, T > 0) with interactions and a cutoff: obeys exact
   grand-canonical equipartition <a_k* dK/da_k*> = T on every projected mode (local and 1/|k|).
"""

import math

import pytest
import torch

import dipgpe
from dipgpe.bath import scattering_amplitude
from util import C64, C128, DEVICE


def modes(grid, psi):
    V = math.prod(grid.length)
    return grid.fft(psi) * (grid.dV / math.sqrt(V))


def _apply_H(model, psi):
    grid = model.grid
    return grid.ifft(0.5 * grid.k2 * grid.fft(psi)) + model.local_potential(dipgpe.density(psi)) * psi


@pytest.mark.parametrize("kernel", ["local", "coulomb"])
def test_pure_energy_damping_conserves_norm_and_dissipates_at_exact_rate(kernel):
    """gamma = 0, T = 0: norm is conserved to round-off, initial dE/dt equals -int D (M * D) dV,
    and a perturbed trapped interacting condensate relaxes toward its ground state."""
    grid = dipgpe.Grid(64, 16.0, dtype=C128, device=DEVICE)
    model = dipgpe.GPE(grid, dipgpe.Potential(dipgpe.harmonic(grid)), dipgpe.Contact(10.0))
    psi0 = dipgpe.normalize(grid, dipgpe.gaussian(grid, 0.5, 1.3, momentum=0.4), 5.0)
    bath = dipgpe.Bath(0.0, 0.0, 0.0, scattering=0.05, scattering_kernel=kernel)
    # Exact initial dissipation rate dE/dt = -int D (M * D) dV
    Lpsi = _apply_H(model, psi0)
    D = -2.0 * (psi0.real * Lpsi.imag - psi0.imag * Lpsi.real)
    MD = torch.fft.irfftn(torch.fft.rfftn(D, dim=grid.dims) * bath.scattering_k(grid),
                          s=grid.shape, dim=grid.dims)
    expected_rate = -float(grid.integrate(D * MD))
    assert expected_rate < -1e-2

    dt_small = 1e-4
    psi1 = dipgpe.SplitStep(model, dt_small, bath=bath).evolve(psi0, 2)
    measured_rate = (float(dipgpe.energy(model, psi1)) - float(dipgpe.energy(model, psi0))) / (2 * dt_small)
    assert abs(measured_rate / expected_rate - 1) < 2e-3, (measured_rate, expected_rate)
    assert abs(float(dipgpe.norm(grid, psi1)) - 5.0) < 1e-13

    # Second-order convergence in dt against a fine step
    T = 0.2
    ref = dipgpe.SplitStep(model, 5e-4, bath=bath).evolve(psi0, round(T / 5e-4))
    errs = []
    for dt in (0.01, 0.005):
        out = dipgpe.SplitStep(model, dt, bath=bath).evolve(psi0, round(T / dt))
        errs.append(float((out - ref).norm() / ref.norm()))
        assert abs(float(dipgpe.norm(grid, out)) - 5.0) < 1e-12
    assert errs[0] < 1e-3 and 3.5 < errs[0] / errs[1] < 4.5, errs

    # Monotonic relaxation toward the ground state at fixed N
    gs, info = dipgpe.ground_state(model, psi0)
    E_gs = float(info["energy"])
    E0 = float(dipgpe.energy(model, psi0))
    relaxed = dipgpe.SplitStep(model, 0.01, bath=dipgpe.Bath(0.0, 0.0, 0.0, scattering=0.2, scattering_kernel=kernel)).evolve(psi0, 400)
    E_rel = float(dipgpe.energy(model, relaxed))
    assert E_gs <= E_rel < E0 - 0.2 * (E0 - E_gs), (E_gs, E_rel, E0)
    assert abs(float(dipgpe.norm(grid, relaxed)) - 5.0) < 1e-12


def test_3d_coulomb_scattering_dissipates_dipolar_cloud_at_exact_rate():
    """3D microscopic Rooney-Bradley-Blakie 1/|k| kernel on a dipolar + LHY cloud."""
    grid = dipgpe.Grid((16, 16, 16), 12.0, dtype=C128, device=DEVICE)
    model = dipgpe.GPE(grid, dipgpe.Potential(dipgpe.harmonic(grid)), dipgpe.Contact(15.0),
                       dipgpe.Dipolar(grid, 10.0, cutoff="sphere"), dipgpe.LHY(0.5))
    psi0 = dipgpe.normalize(grid, dipgpe.gaussian(grid, (0.3, -0.2, 0.1), 1.4, momentum=(0.3, 0.0, -0.2)), 4.0)
    M0 = scattering_amplitude(0.1, 2.0, 3.0, 6.0)
    assert abs(M0 - 16 * math.pi * 0.01 * 2.0 / math.expm1(1.5)) < 1e-14
    bath = dipgpe.Bath(0.0, 0.0, 0.0, scattering=M0, scattering_kernel="coulomb")
    Lpsi = _apply_H(model, psi0)
    D = -2.0 * (psi0.real * Lpsi.imag - psi0.imag * Lpsi.real)
    MD = torch.fft.irfftn(torch.fft.rfftn(D, dim=grid.dims) * bath.scattering_k(grid),
                          s=grid.shape, dim=grid.dims)
    expected = -float(grid.integrate(D * MD))
    dt = 2e-4
    psi1 = dipgpe.SplitStep(model, dt, bath=bath).evolve(psi0, 2)
    measured = (float(dipgpe.energy(model, psi1)) - float(dipgpe.energy(model, psi0))) / (2 * dt)
    assert abs(measured / expected - 1) < 3e-3, (measured, expected)
    assert abs(float(dipgpe.norm(grid, psi1)) - 4.0) < 1e-12


@pytest.mark.parametrize("cutoff", [None, 8.0])
def test_stochastic_scattering_conserves_norm_per_trajectory(cutoff):
    """With gamma = 0 and thermal scattering noise T > 0, the unitary Stratonovich step
    conserves norm N on every trajectory (exact without cutoff, O(dt^2) with cutoff)."""
    grid = dipgpe.Grid(32, 10.0, dtype=C128, device=DEVICE)
    model = dipgpe.GPE(grid, dipgpe.Contact(0.5))
    bath = dipgpe.Bath(0.0, 1.5, 0.0, cutoff=cutoff, seed=7, scattering=0.05, scattering_kernel="local")
    mask = bath.mask(grid)
    psi0 = torch.full((8, 32), 2.0, dtype=C128, device=DEVICE)
    if cutoff is not None:
        psi0 = grid.ifft(grid.fft(psi0) * mask)
    N0 = dipgpe.norm(grid, psi0)
    out = dipgpe.SplitStep(model, 0.005, bath=bath).evolve(psi0, 40)
    rel_drift = float(((dipgpe.norm(grid, out) - N0).abs() / N0).max())
    assert rel_drift < (1e-12 if cutoff is None else 1e-5), rel_drift
    if cutoff is not None:
        outside = out - grid.ifft(grid.fft(out) * mask)
        assert float(outside.norm() / out.norm()) < 1e-13


@pytest.mark.slow
@pytest.mark.parametrize("kernel", ["local", "coulomb"])
def test_nonlinear_canonical_equipartition_with_pure_energy_damping(kernel):
    """Strict nonlinear detailed balance at fixed N (gamma = 0, scattering > 0, T > 0) for an
    interacting 1D condensate with a cutoff: every projected mode satisfies the exact canonical
    sphere-equipartition identity <Re(a_k* dH/da_k*) - mu_inst |a_k|^2> = T (1 - M <|a_k|^2> / N)."""
    L, N_pts = 16.0, 64
    grid = dipgpe.Grid(N_pts, L, dtype=C64, device=DEVICE)
    g, T, dt, B = 0.2, 2.0, 0.004, 1024
    model = dipgpe.GPE(grid, dipgpe.Contact(g))
    cutoff = 8.0
    assert math.sqrt(2 * cutoff) < 0.5 * math.pi / grid.dx[0]          # dealiasing for cubic contact
    scat = 0.15 if kernel == "local" else 0.3
    bath = dipgpe.Bath(0.0, T, 0.0, cutoff=cutoff, seed=13, scattering=scat, scattering_kernel=kernel)
    step = dipgpe.SplitStep(model, dt, bath=bath)
    inside = bath.mask(grid).bool()
    M = int(inside.sum())
    psi = torch.full((B, N_pts), math.sqrt(10.0), dtype=C64, device=DEVICE)
    N0 = dipgpe.norm(grid, psi)
    psi = step.evolve(psi, round(15.0 / dt))
    # Verify norm stayed conserved across the whole thermalization
    assert float(((dipgpe.norm(grid, psi) - N0).abs() / N0).max()) < 2e-3

    acc_lhs = 0.0
    acc_rhs = 0.0
    samples = 60
    for _ in range(samples):
        psi = step.evolve(psi, round(0.2 / dt))
        ak = modes(grid, psi).to(C128)[:, inside]
        hk = modes(grid, _apply_H(model, psi)).to(C128)[:, inside]
        n_k = ak.abs() ** 2
        N_tot = n_k.sum(1, keepdim=True)
        ah = (ak.conj() * hk).real
        mu_inst = ah.sum(1, keepdim=True) / N_tot
        acc_lhs = acc_lhs + (ah - mu_inst * n_k)
        acc_rhs = acc_rhs + T * (1.0 - M * n_k / N_tot)
    lhs = (acc_lhs / samples)
    rhs = (acc_rhs / samples)
    # Check non-zero modes (where rhs > 0) and k = 0 mode (where rhs < 0)
    diff = (lhs - rhs) / T
    mean, se = diff.mean(0), diff.std(0) / math.sqrt(B)
    assert float((mean / se).abs().max()) < 5.0, (mean.tolist(), se.tolist())
    rest = diff[:, 1:].mean(1)
    rest_mean, rest_se = float(rest.mean()), float(rest.std() / math.sqrt(B))
    assert rest_se < 3e-3 and abs(rest_mean) < 5 * rest_se, (rest_mean, rest_se)
    # k = 0 condensate mode satisfies the negative canonical sum rule -(M - 1) T
    assert abs(float(lhs[:, 0].mean() / rhs[:, 0].mean()) - 1.0) < 0.02


@pytest.mark.slow
def test_full_spgpe_grand_canonical_equipartition_with_interactions():
    """Full SPGPE (both gamma > 0 and scattering > 0) on an interacting 1D gas with a cutoff:
    every projected mode obeys exact grand-canonical equipartition <a_k* dK/da_k*> = T."""
    L, N_pts = 16.0, 64
    grid = dipgpe.Grid(N_pts, L, dtype=C64, device=DEVICE)
    g, mu, T, gamma, dt, B = 0.1, 4.0, 2.0, 0.1, 0.004, 1024
    model = dipgpe.GPE(grid, dipgpe.Contact(g))
    cutoff = 8.0
    bath = dipgpe.Bath(gamma, T, mu, cutoff=cutoff, seed=19, scattering=0.1, scattering_kernel="coulomb")
    step = dipgpe.SplitStep(model, dt, bath=bath)
    inside = bath.mask(grid).bool()
    psi = step.evolve(torch.full((B, N_pts), math.sqrt(mu / g), dtype=C64, device=DEVICE), round(12.0 / dt))
    acc = 0.0
    samples = 60
    for _ in range(samples):
        psi = step.evolve(psi, round(0.2 / dt))
        ak = modes(grid, psi).to(C128)[:, inside]
        hk = modes(grid, _apply_H(model, psi) - mu * psi).to(C128)[:, inside]
        acc = acc + (ak.conj() * hk).real / T
    per = acc / samples
    mean, se = per.mean(0), per.std(0) / math.sqrt(B)
    assert float(((mean - 1.0) / se).abs().max()) < 5.0, mean.tolist()
    rest = per[:, 1:].mean(1)
    rest_mean, rest_se = float(rest.mean()), float(rest.std() / math.sqrt(B))
    assert rest_se < 3e-3 and abs(rest_mean - 1.0) < 5 * rest_se, (rest_mean, rest_se)


def test_scattering_validation_errors():
    grid = dipgpe.Grid(16, 8.0, device=DEVICE)
    with pytest.raises(ValueError):
        dipgpe.Bath(0.1, 1.0, 0.0, scattering=-0.1)
    with pytest.raises(ValueError):
        dipgpe.Bath(0.1, 1.0, 0.0, scattering=0.1, scattering_kernel="unknown")
    with pytest.raises(NotImplementedError):
        dipgpe.SplitStep(dipgpe.GPE(grid), 0.01, bath=dipgpe.Bath(0.1, 1.0, 0.0, spectrum="bose", scattering=0.1))
