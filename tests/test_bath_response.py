import math

import torch

import dipgpe
from dipgpe.bath_response import _bose_kernel, free_mode_occupation, stationary_occupations
from dipgpe.noise import axial_modes
from util import C128, DEVICE


def _gas_2d():
    cell = dipgpe.Grid((32, 1), (3.0, 24.0 / 64), dtype=C128, device=DEVICE)
    psi = torch.full(cell.shape, 2.0, dtype=C128, device=DEVICE)
    return cell, axial_modes(dipgpe.GPE(cell, dipgpe.Contact(1.0)), psi, 24.0, 6.0, n_start=4)


def _gas_3d_dipolar():
    cell = dipgpe.Grid((8, 8, 1), (3.0, 3.0, 24.0 / 64), dtype=C128, device=DEVICE)
    model = dipgpe.GPE(cell, dipgpe.Contact(1.0), dipgpe.Dipolar(cell, 0.6, direction=(0, 1, 0), cutoff=None))
    psi = torch.full(cell.shape, math.sqrt(3.0), dtype=C128, device=DEVICE)
    return cell, axial_modes(model, psi, 24.0, 4.0, n_start=4)


def test_white_noise_gives_the_gibbs_occupations():
    """With white noise the linearized SPGPE is in the Gibbs state, k_B T / omega for every mode,
    whatever the damping matrix (branches at the same m, b-b* coupling): checks B and the noise
    covariance (2D contact gas with overdamped phonons, 3D dipolar gas, two gammas)."""
    for cell, modes in (_gas_2d(), _gas_3d_dipolar()):
        for gamma in (0.05, 0.5):
            occ, w, _ = stationary_occupations(cell, modes, gamma, 1.5, spectrum="classical")
            assert float((occ * w[:, None] / 1.5 - 1).abs().max()) < 1e-10, gamma


def _check_bose(occ, omega, T):
    """occ against n_B(omega) to the accuracy of the fitted spectrum: relative 1e-3 for omega / T <= 3,
    and for omega / T > 3 an absolute 1e-3 on |H|^2 = (omega / T) occ (dipgpe.thermal_noise)."""
    x = omega / T
    nb = 1 / torch.expm1(x)
    occ = occ if occ.dim() == 1 else occ.T
    assert float((occ / nb - 1)[..., x <= 3].abs().max()) < 1e-3
    if bool((x > 3).any()):
        assert float(((occ - nb) * x)[..., x > 3].abs().max()) < 1e-3


def test_bose_spectrum_reaches_bose_einstein_at_weak_damping():
    """Bose spectrum, gamma -> 0: every mode reaches n_B(omega) up to the fit error of |H|^2 and
    O(gamma); a free mode likewise (closed form)."""
    cell, modes = _gas_2d()
    T = 1.5
    occ, w, _ = stationary_occupations(cell, modes, 1e-4, T, spectrum="bose")
    _check_bose(occ, w, T)
    om = torch.linspace(0.05, 8.0, 50, dtype=torch.float64)
    _check_bose(free_mode_occupation(om, 1e-5, T), om, T)


def test_bose_kernel_is_finite_at_an_overdamped_pole():
    """The residue kernel equals the two-term form at generic poles and stays finite where that form
    is 0/0 (lambda_b* = -kappa_j, an overdamped pole); there it gives the limit of the two-term
    form (review 2026-10-25: 1/2 for la = lb = -1, k = 1). The two-term form is checked 1e-4 from the
    pole: closer in, its two terms of size 1/eps cancel and it loses digits."""
    def two_term(la, lb, khat, c, T):
        return sum(cj * T * (-1 / ((k - la) * (k + lb)) - 2 * k / ((k * k - lb * lb) * (la + lb)))
                   for k, cj in zip(khat, c))

    la, lb, khat, c = complex(-0.03, -0.4), complex(-0.05, 0.37), [0.3, 1.7], [0.6, -0.2]
    assert abs(_bose_kernel(la, lb, khat, c, 2.0) / two_term(la, lb, khat, c, 2.0) - 1) < 1e-12
    assert abs(_bose_kernel(-1.0, -1.0, [1.0], [1.0], 1.0) - 0.5) < 1e-15
    assert abs(two_term(-1.0, -1.0 + 1e-4, [1.0], [1.0], 1.0) - 0.5) < 1e-4
