"""Scale-dependent SPGPE damping (Bath.profile): mobility gamma p(k^2/2) per plane wave.

1. A free plane wave decays at its own rate gamma p(eps) (eps - mu), exactly as the discrete step
   predicts and to first order in dt as the continuum does.
2. A constant profile is the uniform bath (bitwise for p = 1).
3. The stationary state does not depend on the profile: Rayleigh-Jeans occupations with white
   noise, and the Bose-spectrum linear response of each mode at its own damping.
"""

import cmath
import math

import pytest
import torch

import dipgpe
from dipgpe.bath_response import free_mode_occupation
from dipgpe.thermal_noise import bose_weight
from util import C64, C128, DEVICE


def modes(grid, psi):
    V = math.prod(grid.length)
    return grid.fft(psi) * (grid.dV / math.sqrt(V))


def test_each_plane_wave_decays_at_its_own_rate():
    grid = dipgpe.Grid(32, 10.0, dtype=C128, device=DEVICE)
    gamma, mu, dt, n = 0.05, -0.3, 0.02, 200
    profile = lambda e: 0.2 + e / 4.0                                    # noqa: E731
    bath = dipgpe.Bath(gamma, 0.0, mu, profile=profile)
    step = dipgpe.SplitStep(dipgpe.GPE(grid), dt, bath=bath)
    ks = [m * 2 * math.pi / 10.0 for m in (1, 3, 6)]
    x = grid.x64[0]
    psi = sum(torch.exp(1j * k * x) for k in ks).to(C128)
    out = modes(grid, step.evolve(psi, n))
    a0 = modes(grid, psi)
    for k in ks:
        idx = round(k * 10.0 / (2 * math.pi))
        e = 0.5 * k * k
        cont = complex(a0[idx]) * cmath.exp(-(1j + gamma * profile(e)) * (e - mu) * dt * n)
        assert abs(complex(out[idx]) - cont) < 1e-12


def test_constant_profile_is_the_uniform_bath():
    grid = dipgpe.Grid(32, 10.0, dtype=C128, device=DEVICE)
    model = dipgpe.GPE(grid, dipgpe.Contact(0.1))
    psi0 = torch.ones((2, 32), dtype=C128, device=DEVICE)
    for spectrum in ("classical", "bose"):
        def run(gamma, profile):
            bath = dipgpe.Bath(gamma, 1.0, 0.1, cutoff=10.0, seed=3, spectrum=spectrum, profile=profile)
            return dipgpe.SplitStep(model, 0.01, bath=bath).evolve(psi0, 50)
        plain = run(0.1, None)
        assert torch.equal(plain, run(0.1, lambda e: torch.ones_like(e)))
        assert float((plain - run(0.05, lambda e: 2.0 + 0 * e)).abs().max()) < 1e-9


def discrete_occupation(omega, gamma, p, T, dt, spectrum):
    """Stationary <|a|^2> of a free mode under the step with a profile: per step
    a -> F a + K(1/2) xi, F = exp(-(i + gamma p) omega dt), <|xi|^2> = 2 gamma p T dt.
    White noise: |K(1/2)|^2 <|xi|^2> / (1 - |F|^2). Bose spectrum: the same with the noise
    sequence's power w(|nu|/T) sinc^2(nu dt/2) weighted by the step's response."""
    th = omega * dt
    gp = gamma * p
    F = torch.exp(-(1j + gp) * th)
    noise = 2 * gp * T * dt * torch.exp(-gp * th)
    if spectrum == "classical":
        return noise / (1 - F.abs() ** 2)
    nu = torch.linspace(-math.pi / dt, math.pi / dt, 400001, dtype=torch.float64)
    weight = bose_weight(nu / T) * torch.sinc(nu * dt / (2 * math.pi)) ** 2
    phase = torch.exp(1j * nu * dt)
    out = []
    for f in F.reshape(-1).cpu():
        out.append(float(torch.trapezoid(weight / (phase - f).abs() ** 2, nu)) * dt / (2 * math.pi))
    return noise * torch.tensor(out, dtype=torch.float64, device=F.device).reshape(F.shape)


@pytest.mark.slow
@pytest.mark.parametrize("spectrum", ["classical", "bose"])
def test_stationary_occupations_do_not_depend_on_the_profile(spectrum):
    """g = 0, mobility gamma (0.5 + eps/8), 0.5-1.5 times gamma across the projected modes. In the
    continuum the stationary state does not depend on the profile: white noise gives
    N_k = T / (eps - mu), the Bose spectrum the linear response of each mode at its own damping
    gamma p (eps - mu)."""
    grid = dipgpe.Grid(64, 20.0, dtype=C64, device=DEVICE)
    T, mu, gamma, dt, B = 1.0, -0.5, 0.2, 0.025, 4096
    profile = lambda e: 0.5 + e / 8.0                                    # noqa: E731
    bath = dipgpe.Bath(gamma, T, mu, cutoff=8.0, seed=9, spectrum=spectrum, profile=profile)
    step = dipgpe.SplitStep(dipgpe.GPE(grid), dt, bath=bath)
    slowest = gamma * 0.5 * abs(mu)
    psi = step.evolve(grid.zeros(B), round(5 / slowest / dt))
    acc = 0.0
    for _ in range(40):
        psi = step.evolve(psi, round(1 / slowest / dt / 4))
        acc = acc + modes(grid, psi).abs().double() ** 2
    occ = acc / 40
    inside = bath.mask(grid).bool()
    eps = 0.5 * grid.k2.double()[inside]
    p = profile(eps)
    expect = discrete_occupation(eps - mu, gamma, p, T, dt, spectrum)
    per = occ[:, inside] / expect
    m, se = per.mean(0), per.std(0) / math.sqrt(B)
    assert float(se.max()) < 0.02
    assert float(((m - 1) / se).abs().max()) < 5
    continuum = T / (eps - mu) if spectrum == "classical" else free_mode_occupation(eps - mu, gamma * p, T)
    assert float((expect / continuum - 1).abs().max()) < 0.01       # second-order discrete bias


def test_discrete_response_integral_reduces_to_the_closed_form():
    """The frequency integral of discrete_occupation with a flat spectrum is 1 / (1 - |F|^2)."""
    F = torch.tensor([0.9 * cmath.exp(-0.3j), 0.99 * cmath.exp(0.1j)], dtype=torch.complex128)
    dt = 0.025
    nu = torch.linspace(-math.pi / dt, math.pi / dt, 400001, dtype=torch.float64)
    for f in F:
        val = float(torch.trapezoid(1 / (torch.exp(1j * nu * dt) - f).abs() ** 2, nu)) * dt / (2 * math.pi)
        assert abs(val * (1 - abs(complex(f)) ** 2) - 1) < 1e-6


def test_profile_must_be_non_negative():
    grid = dipgpe.Grid(16, 8.0, device=DEVICE)
    with pytest.raises(ValueError):
        dipgpe.SplitStep(dipgpe.GPE(grid), 0.01, bath=dipgpe.Bath(0.1, 1.0, 0.0, profile=lambda e: e - 1.0))


def test_profile_with_trap_and_interactions_is_second_order_and_chunk_consistent():
    """With U != 0 (trap + contact) and a non-uniform profile, the ETD2 local step is second
    order in dt, chunk-consistent across evolve(psi, 1), and set_bath_mu updates the kinetic factor."""
    grid = dipgpe.Grid(32, 10.0, dtype=C128, device=DEVICE)
    model = dipgpe.GPE(grid, dipgpe.Potential(dipgpe.harmonic(grid)), dipgpe.Contact(5.0))
    psi0 = dipgpe.normalize(grid, dipgpe.gaussian(grid), 10.0)
    profile = lambda e: 0.5 + 0.2 * e                                    # noqa: E731
    bath = dipgpe.Bath(0.1, 0.0, 2.0, profile=profile)
    # Second-order convergence in dt against an RK4 reference of i dpsi/dt = (1 - i gamma_hat)(L - mu) psi
    gamma_k = (0.1 * bath.mobility(grid)).to(C128)
    def rhs(psi):
        Lpsi = grid.ifft((0.5 * grid.k2 - 2.0) * grid.fft(psi)) + model.local_potential(dipgpe.density(psi)) * psi
        return -1j * Lpsi - grid.ifft(gamma_k * grid.fft(Lpsi))
    ref = psi0.clone()
    h = 2e-4
    for _ in range(round(0.2 / h)):
        k1 = rhs(ref)
        k2 = rhs(ref + 0.5 * h * k1)
        k3 = rhs(ref + 0.5 * h * k2)
        k4 = rhs(ref + h * k3)
        ref = ref + (h / 6) * (k1 + 2 * k2 + 2 * k3 + k4)
    errs = []
    for dt in (0.01, 0.005):
        out = dipgpe.SplitStep(model, dt, bath=bath).evolve(psi0, round(0.2 / dt))
        errs.append(float((out - ref).norm() / ref.norm()))
    assert errs[0] < 5e-4 and 3.5 < errs[0] / errs[1] < 4.5, errs
    # Chunk consistency: 20 x evolve(1) matches 1 x evolve(20) to O(dt^2)
    s_one = dipgpe.SplitStep(model, 0.01, bath=bath)
    s_all = dipgpe.SplitStep(model, 0.01, bath=bath)
    a = psi0.clone()
    for _ in range(20):
        a = s_one.evolve(a, 1)
    b = s_all.evolve(psi0, 20)
    assert float((a - b).norm() / b.norm()) < 2e-4
    # set_bath_mu rebuilds the profile kinetic factor
    moved = dipgpe.SplitStep(model, 0.01, bath=dipgpe.Bath(0.1, 0.0, 0.5, profile=profile))
    moved.set_bath_mu(2.0)
    assert torch.equal(moved.evolve(psi0, 10), dipgpe.SplitStep(model, 0.01, bath=bath).evolve(psi0, 10))
