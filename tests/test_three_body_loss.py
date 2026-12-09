"""Three-body loss (dipgpe.ThreeBodyLoss) in the split step.

1. Uniform state, loss only: rho(t) = rho0 / sqrt(1 + 2 L3 rho0^2 t), exact in the split step.
2. Uniform state with contact g: phase g (sqrt(1 + 2 L3 rho0^2 t) - 1) / (L3 rho0), second order in dt.
3. Trapped 3D state with contact: dN/dt = -L3 int rho^3, and N(t) converges at second order in dt.
4. The loss is not part of the Hamiltonian: energies, ground states and BdG ignore it; imaginary
   time and keep_norm refuse it.
5. Uniform state with a noiseless bath: d rho/dt = -2 gamma (g rho - mu) rho - L3 rho^3, second order.
"""

import math

import pytest
import torch

import dipgpe
from util import C64, C128, DEVICE


def uniform(grid, rho0):
    return torch.full(grid.shape, math.sqrt(rho0), dtype=grid.dtype, device=grid.device)


# complex128 shows the step is exact. In complex64 every step multiplies psi by a factor near 1
# that is rounded to single precision; over 500 steps this adds up to 1.2e-5 on CUDA (4e-7 on
# CPU), measured when the test was written. A relative error of 1e-4 in N moves the spinodal
# of the 10^4/um tube by ~1e-3 a0.
@pytest.mark.parametrize("dtype,tol", [(C64, 1e-4), (C128, 1e-13)])
def test_uniform_decay_is_exact(dtype, tol):
    grid = dipgpe.Grid(16, 8.0, dtype=dtype, device=DEVICE)
    L3, rho0, dt, steps = 0.01, 2.0, 0.01, 500
    step = dipgpe.SplitStep(dipgpe.GPE(grid, dipgpe.ThreeBodyLoss(L3)), dt)
    rho = float(dipgpe.density(step.evolve(uniform(grid, rho0), steps)).mean())
    exact = rho0 / math.sqrt(1 + 2 * L3 * rho0 ** 2 * dt * steps)
    assert abs(rho / exact - 1) < tol


def test_uniform_phase_with_contact_is_second_order():
    grid = dipgpe.Grid(16, 8.0, dtype=C128, device=DEVICE)
    g, L3, rho0, T = 1.0, 0.05, 1.0, 2.0
    exact = g * (math.sqrt(1 + 2 * L3 * rho0 ** 2 * T) - 1) / (L3 * rho0)
    errors = []
    for dt in (0.02, 0.01):
        model = dipgpe.GPE(grid, dipgpe.Contact(g), dipgpe.ThreeBodyLoss(L3))
        psi = dipgpe.SplitStep(model, dt).evolve(uniform(grid, rho0), round(T / dt))
        errors.append(abs(-float(torch.angle(psi[0])) - exact))
    assert errors[0] < 1e-5
    assert 3.6 < errors[0] / errors[1] < 4.4


@pytest.fixture(scope="module")
def trapped_state_3d():
    grid = dipgpe.Grid((16, 16, 16), (10.0, 10.0, 10.0), dtype=C128, device=DEVICE)
    trap = dipgpe.Potential(dipgpe.harmonic(grid))
    model = dipgpe.GPE(grid, trap, dipgpe.Contact(20.0))
    psi, _ = dipgpe.ground_state(model, dipgpe.normalize(grid, dipgpe.gaussian(grid), 50.0), tol=1e-9)
    return grid, trap, psi


def test_trapped_loss_rate_and_second_order(trapped_state_3d):
    grid, trap, psi0 = trapped_state_3d
    L3 = 1e-3
    rate = L3 * float((dipgpe.density(psi0) ** 3).sum() * grid.dV)
    N0 = float(dipgpe.norm(grid, psi0))

    def evolve(dt, T):
        model = dipgpe.GPE(grid, trap, dipgpe.Contact(20.0), dipgpe.ThreeBodyLoss(L3))
        return float(dipgpe.norm(grid, dipgpe.SplitStep(model, dt).evolve(psi0, round(T / dt))))

    # initial rate: the ground state is stationary, so N changes only through the loss
    assert abs((N0 - evolve(1e-3, 0.01)) / 0.01 / rate - 1) < 2e-3
    # N(T) converges at second order in dt while the loss makes the cloud breathe
    N = [evolve(dt, 1.0) for dt in (0.02, 0.01, 0.005)]
    assert 3.5 < (N[0] - N[1]) / (N[1] - N[2]) < 4.5
    assert N[2] < N0


def test_loss_is_not_part_of_the_hamiltonian():
    grid = dipgpe.Grid(32, 10.0, dtype=C128, device=DEVICE)
    trap = dipgpe.Potential(dipgpe.harmonic(grid))
    plain = dipgpe.GPE(grid, trap, dipgpe.Contact(20.0))
    lossy = dipgpe.GPE(grid, trap, dipgpe.Contact(20.0), dipgpe.ThreeBodyLoss(1e-3))
    seed = dipgpe.normalize(grid, dipgpe.gaussian(grid), 50.0)
    psi, _ = dipgpe.ground_state(plain, seed, tol=1e-9)
    assert len(lossy.terms) == 2 and len(lossy.loss_terms) == 1 and not plain.loss_terms
    assert float(dipgpe.energy(lossy, psi)) == float(dipgpe.energy(plain, psi))
    a, _ = dipgpe.ground_state(plain, seed, tol=1e-8)
    b, _ = dipgpe.ground_state(lossy, seed, tol=1e-8)
    assert torch.equal(a, b)
    wa = dipgpe.bdg.bogoliubov(plain, psi, n_modes=3, seed=1)[0]
    wb = dipgpe.bdg.bogoliubov(lossy, psi, n_modes=3, seed=1)[0]
    assert torch.equal(wa, wb)
    with pytest.raises(ValueError, match="real time"):
        dipgpe.SplitStep(lossy, 0.01, imaginary=True)
    with pytest.raises(ValueError, match="keep_norm"):
        dipgpe.SplitStep(lossy, 0.01, keep_norm=True)


def rk4_density(rho0, T, g, mu, gamma, L3, n=20000):
    f = lambda r: -2 * gamma * (g * r - mu) * r - L3 * r ** 3          # noqa: E731
    r, h = rho0, T / n
    for _ in range(n):
        k1 = f(r)
        k2 = f(r + 0.5 * h * k1)
        k3 = f(r + 0.5 * h * k2)
        k4 = f(r + h * k3)
        r += h * (k1 + 2 * k2 + 2 * k3 + k4) / 6
    return r


def test_uniform_state_with_a_noiseless_bath_is_second_order():
    grid = dipgpe.Grid(16, 8.0, dtype=C128, device=DEVICE)
    g, mu, gamma, L3, rho0, T = 1.0, 0.5, 0.1, 0.05, 1.0, 5.0
    exact = rk4_density(rho0, T, g, mu, gamma, L3)
    errors = []
    for dt in (0.02, 0.01):
        model = dipgpe.GPE(grid, dipgpe.Contact(g), dipgpe.ThreeBodyLoss(L3))
        step = dipgpe.SplitStep(model, dt, bath=dipgpe.Bath(gamma, 0.0, mu))
        rho = float(dipgpe.density(step.evolve(uniform(grid, rho0), round(T / dt))).mean())
        errors.append(abs(rho - exact))
    assert errors[0] < 1e-4 * exact
    assert 3.6 < errors[0] / errors[1] < 4.4


def test_switched_off_loss_leaves_the_step_unchanged(trapped_state_3d):
    grid, trap, psi = trapped_state_3d
    plain = dipgpe.GPE(grid, trap, dipgpe.Contact(20.0))
    later = dipgpe.GPE(grid, trap, dipgpe.Contact(20.0), dipgpe.ThreeBodyLoss(lambda t: 1e-3 if t > 1.0 else 0.0))
    a = dipgpe.SplitStep(plain, 0.01).evolve(psi, 50)
    b = dipgpe.SplitStep(later, 0.01).evolve(psi, 50)
    assert torch.equal(a, b)
