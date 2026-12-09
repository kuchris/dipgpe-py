"""Gate: rotational response of a trapped dipolar superfluid and supersolid.

Parameters of Gallemí et al. (arXiv:2005.05718, verbatim): 164Dy, add = 131 aB,
N = 40000, ω = 2π × (60, 60, 120) Hz; εdd = 1.347 (superfluid) and 1.404
(supersolid). benchmarks/supersolid_rotation.py gives, at 128³ (L = 24 l):
f_NCRI = 1.0000 and 0.9122, κ = 1.000 and 0.766, Ω_c = 0.190 and 0.155 ω_x, the
supersolid vortex sitting at the centroid of three droplets (column density
< 0.05% of the peak). The paper: κ = 1 in the superfluid, f_NCRI > κ in the
supersolid. This test checks the linear-response parts (about a minute).
"""

import sys
from pathlib import Path

import pytest
import torch

import dipgpe
from util import DEVICE

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))
from supersolid_rotation import droplets, column, make_grid, make_model, seed_state  # noqa: E402

N_ATOMS = 40000


def ncri(eps, grid):
    psi0, _ = dipgpe.ground_state(make_model(grid, eps), seed_state(grid, N_ATOMS), tol=1e-8)
    r2 = (grid.x64[0] ** 2 + grid.x64[1] ** 2).expand(grid.shape)
    theta_rig = float(((psi0.abs() ** 2) * r2).sum() * grid.dV)
    psi, _ = dipgpe.ground_state(make_model(grid, eps, 0.01), psi0, tol=1e-8)
    return psi0, 1 - float(dipgpe.angular_momentum(grid, psi)) / 0.01 / theta_rig


@pytest.mark.gpu
@pytest.mark.slow
@pytest.mark.skipif(DEVICE != "cuda", reason="3D dipolar states need the GPU for reasonable runtime")
def test_superfluid_and_supersolid_rotational_inertia():
    grid = make_grid(128, 24.0)
    psi_sf, f_sf = ncri(1.347, grid)
    assert abs(f_sf - 1) < 1e-3 and len(droplets(grid, column(grid, psi_sf))[0]) == 0
    x, y, _ = grid.x64
    vort, _ = dipgpe.ground_state(make_model(grid, 1.347, 0.2), psi_sf * torch.exp(1j * torch.atan2(y, x)).to(grid.dtype),
                              tol=1e-8)
    assert abs(float(dipgpe.angular_momentum(grid, vort)) / N_ATOMS - 1) < 1e-3     # kappa = 1
    psi_ss, f_ss = ncri(1.404, grid)
    assert len(droplets(grid, column(grid, psi_ss))[0]) == 3
    assert 0.88 < f_ss < 0.94                                                   # 0.912 (Richardson in Omega)
