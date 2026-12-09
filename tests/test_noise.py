"""Truncated-Wigner noise: mode occupations, transverse modes, added atoms."""

import math

import torch

import dipgpe
from dipgpe.noise import (axial_modes, bogoliubov_amplitudes, bogoliubov_noise, bose_temperature, hermite_functions,
                          wigner_noise)
from util import C128, DEVICE


def test_plane_wave_occupations_match_bose_einstein_plus_half():
    grid = dipgpe.Grid(256, 40.0, dtype=C128, device=DEVICE)
    kT, B = 3.0, 4000
    noise, info = wigner_noise(grid, kT, samples=B, seed=1)
    x = grid.x64[0]
    for l in (1, 3, -5, 12):
        k = 2 * math.pi * l / 40.0
        u = torch.exp(1j * k * x) / math.sqrt(40.0)
        a = grid.integrate(u.conj().to(C128) * noise)                  # (B,)
        occ = 1 / math.expm1(0.5 * k * k / kT) + 0.5
        mean = float((a.abs() ** 2).mean())
        assert abs(mean / occ - 1) < 4 / math.sqrt(B), (l, mean, occ)
    added = float(grid.integrate(noise.abs() ** 2).mean())
    assert abs(added / info["mean_added_atoms"] - 1) < 0.02
    # cutoff 2 kT: |k| < 2 sqrt(kT)
    assert info["modes"] == 2 * math.floor(2 * math.sqrt(kT) / (2 * math.pi / 40.0))


def test_quantum_noise_and_transverse_modes():
    grid = dipgpe.Grid((32, 32, 48), (10.0, 10.0, 30.0), dtype=C128, device=DEVICE)
    h = hermite_functions(grid.x64[0].reshape(-1), 4)
    dx = grid.dx[0]
    G = torch.stack(h) @ torch.stack(h).T * dx
    assert float((G.cpu() - torch.eye(5, dtype=torch.float64)).abs().max()) < 1e-6     # box L = 10 cuts the tails
    # Non-unit oscillator frequencies must also be orthonormal (integral |phi_n|^2 = 1)
    x_wide = torch.linspace(-15.0, 15.0, 3001, dtype=torch.float64)
    dx_w = float(x_wide[1] - x_wide[0])
    for omega in (0.25, 2.0, 4.0):
        hw = torch.stack(hermite_functions(x_wide, 3, omega=omega))
        assert float((hw @ hw.T * dx_w - torch.eye(4, dtype=torch.float64)).abs().max()) < 1e-6, omega
    noise, info = wigner_noise(grid, 0.0, k_max=2.0, samples=500, seed=2)
    # temperature 0: transverse ground mode only (no energy cutoff), plane waves |k| < k_max, occupation 1/2
    l_max = math.floor(2.0 / (2 * math.pi / 30.0) - 1e-12)
    assert info["modes"] == 2 * l_max and abs(info["mean_added_atoms"] - l_max) < 1e-12
    added = float(grid.integrate(noise.abs() ** 2).mean())
    assert abs(added / info["mean_added_atoms"] - 1) < 0.05
    noise_t, info_t = wigner_noise(grid, 3.0, samples=2, seed=3)
    assert info_t["modes"] > info["modes"] and noise_t.shape == (2,) + grid.shape


def _line_structure_factor(grid, noise, psi0, N):
    """S(k_m) = <|dN_k|^2> / N of the line density along the last axis, for the linear
    density change 2 psi0 Re(delta psi) (Bogoliubov order)."""
    dn = 2 * psi0 * noise.real
    line = dn.sum(dim=tuple(range(1, grid.ndim))) * math.prod(grid.dx[:-1])
    dNk = torch.fft.fft(line, dim=-1) * grid.dx[-1]
    return ((dNk.abs() ** 2).mean(0) / N).cpu()


def test_bogoliubov_noise_gives_the_uniform_gas_structure_factor():
    """Uniform 2D contact gas, periodic in x and z, modes along z (one-point cell): the
    frequencies are eps = sqrt(E (E + 2 g n)), E = (k_x^2 + k_z^2) / 2, and the sampled
    line density along z has S(k) = (E / eps) coth(eps / 2 kT) (Bogoliubov theory; E / eps
    at T = 0), or (E / eps) 2 kT / eps with classical occupations (Gibbs state of the
    classical field). With 4000 samples the statistical error of S is 1.6%."""
    g, n, Lx, Lz, Nx, Nz, cutoff = 1.0, 4.0, 3.0, 24.0, 32, 64, 6.0
    grid = dipgpe.Grid((Nx, Nz), (Lx, Lz), dtype=C128, device=DEVICE)
    cell = dipgpe.Grid((Nx, 1), (Lx, Lz / Nz), dtype=C128, device=DEVICE)
    psi = torch.full(cell.shape, math.sqrt(n), dtype=C128, device=DEVICE)
    modes = axial_modes(dipgpe.GPE(cell, dipgpe.Contact(g)), psi, Lz, cutoff, n_start=4)
    kx = cell.k64[0].reshape(-1).cpu()
    for m, w in zip(modes["m"], modes["omega"]):
        E = 0.5 * (kx ** 2 + (2 * math.pi * m / Lz) ** 2)
        eps = torch.sqrt(E * (E + 2 * g * n))
        exact = torch.sort(eps[(eps > 1e-9) & (eps < cutoff)]).values
        assert len(w) == len(exact) and (len(w) == 0 or float((w - exact).abs().max()) < 1e-6), (m, w, exact)
    k_last = 2 * math.pi * max(modes["m"]) / Lz
    assert 0.5 * k_last ** 2 > cutoff                     # the scan went past the last mode
    B = 4000
    for kT, classical in ((0.0, False), (1.5, False), (1.5, True)):
        noise, info = bogoliubov_noise(grid, modes, kT, samples=B, seed=4, occupation="classical" if classical else "wigner")
        S = _line_structure_factor(grid, noise, math.sqrt(n), n * Lx * Lz)
        checked = 0
        for m in range(1, Nz // 2):
            E = 0.5 * (2 * math.pi * m / Lz) ** 2
            eps = math.sqrt(E * (E + 2 * g * n))
            if classical:
                expect = E / eps * 2 * kT / eps
            else:
                expect = E / eps * (1 / math.tanh(eps / (2 * kT)) if kT > 0 else 1.0)
            if eps < cutoff:
                assert abs(float(S[m]) / expect - 1) < 4 / math.sqrt(B), (kT, m, float(S[m]), expect)
                checked += 1
            else:
                assert float(S[m]) < 1e-20, (kT, m, float(S[m]))   # no mode above the cutoff
        assert checked >= 8
        added = float(grid.integrate(noise.abs() ** 2).mean())
        assert abs(added / info["mean_added_atoms"] - 1) < 0.02


def test_bogoliubov_noise_dipolar_gas_with_dipoles_across_the_axis():
    """Uniform 3D dipolar gas, dipoles along y, modes along z: the one-point-cell frequencies
    are sqrt(E (E + 2 n (g + g_dd (3 k_y^2 / k^2 - 1)))) for every (k_x, k_y, k_m), which
    checks the Bloch-shifted dipolar response the tube modes rely on, and along z
    S(k) = (E / eps) coth(eps / 2 kT) with g - g_dd."""
    g, gdd, n, L, Lz, cutoff, kT = 1.0, 0.6, 3.0, 3.0, 24.0, 4.0, 1.0
    grid = dipgpe.Grid((8, 8, 64), (L, L, Lz), dtype=C128, device=DEVICE)
    cell = dipgpe.Grid((8, 8, 1), (L, L, Lz / 64), dtype=C128, device=DEVICE)
    model = dipgpe.GPE(cell, dipgpe.Contact(g), dipgpe.Dipolar(cell, gdd, direction=(0, 1, 0), cutoff=None))
    psi = torch.full(cell.shape, math.sqrt(n), dtype=C128, device=DEVICE)
    modes = axial_modes(model, psi, Lz, cutoff, n_start=4)
    kx, ky = cell.k64[0].cpu(), cell.k64[1].cpu()
    for m, w in zip(modes["m"], modes["omega"]):
        kz = 2 * math.pi * m / Lz
        k2 = (kx ** 2 + ky ** 2 + kz ** 2).reshape(-1)
        cos2 = (ky ** 2 + 0 * kx).reshape(-1) / torch.where(k2 > 0, k2, 1.0)
        E = 0.5 * k2
        eps = torch.sqrt(E * (E + 2 * n * (g + gdd * (3 * cos2 - 1))))
        exact = torch.sort(eps[(k2 > 0) & (eps < cutoff)]).values
        assert len(w) == len(exact) and (len(w) == 0 or float((w - exact).abs().max()) < 1e-6), (m, w, exact)
    B = 3000
    noise, _ = bogoliubov_noise(grid, modes, kT, samples=B, seed=5)
    S = _line_structure_factor(grid, noise, math.sqrt(n), n * L * L * Lz)
    for m in range(1, 9):
        E = 0.5 * (2 * math.pi * m / Lz) ** 2
        eps = math.sqrt(E * (E + 2 * n * (g - gdd)))
        expect = E / eps / math.tanh(eps / (2 * kT))
        assert abs(float(S[m]) / expect - 1) < 4 / math.sqrt(B), (m, float(S[m]), expect)


def _uniform_gas_modes(cutoff=6.0):
    """The uniform 2D contact gas of the structure-factor test (g = 1, n = 4, 3 x 24, modes along z)."""
    grid = dipgpe.Grid((32, 64), (3.0, 24.0), dtype=C128, device=DEVICE)
    cell = dipgpe.Grid((32, 1), (3.0, 24.0 / 64), dtype=C128, device=DEVICE)
    psi = torch.full(cell.shape, 2.0, dtype=C128, device=DEVICE)
    return grid, axial_modes(dipgpe.GPE(cell, dipgpe.Contact(1.0)), psi, 24.0, cutoff, n_start=4)


def test_bogoliubov_amplitudes_invert_single_modes():
    """A field of one mode, built as bogoliubov_noise does (amplitude b at +k_m:
    sqrt(cell_length / L) (b u e^{ikz} - b* v* e^{-ikz}); at -k_m the signs of k exchanged),
    projects back to b on that mode and to 0 on every other (symplectic orthogonality)."""
    grid, modes = _uniform_gas_modes()
    L, z = grid.length[-1], grid.x64[-1]
    c = math.sqrt(modes["cell_length"] / L)
    _, omega, labels = bogoliubov_amplitudes(grid, modes, torch.zeros(grid.shape, dtype=C128, device=DEVICE))
    assert len(omega) == sum(len(w) for w in modes["omega"])
    amp, checked = 0.6 - 0.8j, 0
    for m, u, v in zip(modes["m"], modes["u"], modes["v"]):
        if m not in (0, 3, 7) or len(u) == 0:
            continue
        k = 2 * math.pi * m / L
        index = torch.nonzero(labels == m).reshape(-1)
        for j in (0, len(u) - 1):
            for side in ((0, 1) if m else (0,)):
                s = 1 if side == 0 else -1
                field = c * (amp * u[j] * torch.exp(1j * s * k * z) - amp.conjugate() * v[j].conj() * torch.exp(-1j * s * k * z))
                b, _, _ = bogoliubov_amplitudes(grid, modes, field)
                expect = torch.zeros_like(b)
                expect[index[j], side] = amp
                if m == 0:
                    expect[index[j], 1] = amp                     # one mode, reported on both sides
                assert float((b - expect).abs().max()) < 1e-10, (m, j, side, float((b - expect).abs().max()))
                checked += 1
    assert checked >= 8


def test_bogoliubov_amplitudes_recover_sampled_occupations():
    """bogoliubov_noise samples projected back: <|b|^2> = n_B + 1/2 (or T / omega) for every mode
    and side within the sampling error 1 / sqrt(B), with no correlation between different modes
    at the same m (<b_i b_j*>) or between +k_m and -k_m (<b_i(+) b_j(-)>)."""
    grid, modes = _uniform_gas_modes()
    B, kT = 2000, 1.5
    for classical in (False, True):
        noise, _ = bogoliubov_noise(grid, modes, kT, samples=B, seed=8, occupation="classical" if classical else "wigner")
        b, omega, labels = bogoliubov_amplitudes(grid, modes, noise)
        occ = (b.abs() ** 2).mean(0).cpu()
        expect = kT / omega if classical else 1 / torch.expm1(omega / kT) + 0.5
        assert float((occ / expect[:, None] - 1).abs().max()) < 5 / math.sqrt(B), classical
        for m in (0, 4):
            index = torch.nonzero(labels == m).reshape(-1)
            bm = b[:, index.to(b.device)]
            norm = torch.sqrt(occ[index][:, None, 0] * occ[index][None, :, 0]).to(b.device)
            corr = (bm[..., 0].T @ bm[..., 0].conj() / B) / norm
            off = corr - torch.diag(torch.diagonal(corr))
            assert float(off.abs().max()) < 5 / math.sqrt(B), (classical, m)
            if m:
                pair = (bm[..., 0].T @ bm[..., 1] / B) / norm
                assert float(pair.abs().max()) < 5 / math.sqrt(B), (classical, m)
        T = bose_temperature(1 / torch.expm1(omega / kT), omega)
        assert float((T / kT - 1).abs().max()) < 1e-12
