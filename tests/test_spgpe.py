"""Phase 6 gates for the simple-growth SPGPE (dipgpe.Bath in SplitStep).

1. Noise statistics match the correlator 2 gamma T delta_C dt.
2. Equilibrium reproduces the classical grand-canonical ensemble at two
   temperatures: Rayleigh-Jeans occupations for g = 0 (independent of gamma),
   equipartition <a_k* dK/da_k*> = T per mode with interactions.
3. Results are reproducible from the seed.
Before C3b: a Bogoliubov mode relaxes at the simple-growth rate; equipartition in a
small 3D 164Dy tube with the C3 terms (trap, contact, tube dipolar, LHY).
"""

import cmath
import math

import pytest
import torch

import dipgpe
from dipgpe.bath_response import free_mode_occupation, stationary_occupations
from dipgpe.noise import axial_modes, bogoliubov_amplitudes, bogoliubov_noise
from dipgpe.units import OscillatorUnits
from util import C64, C128, DEVICE


def modes(grid, psi):
    """Plane-wave amplitudes a_k with psi = sum_k a_k exp(i k x) / sqrt(V)."""
    V = math.prod(grid.length)
    return grid.fft(psi) * (grid.dV / math.sqrt(V))


def free_stepper(grid, dt, bath):
    return dipgpe.SplitStep(dipgpe.GPE(grid), dt, bath=bath)


@pytest.mark.parametrize("dtype", [C64, C128])
def test_gate1_noise_correlator(dtype):
    """One step from psi = 0 in a 2D box: a_k = exp(-(i + gamma)(eps - mu) dt / 2) xi_k with
    <|xi_k|^2> = 2 gamma T dt inside the projector, 0 outside; xi complex Gaussian,
    no anomalous or cross-mode correlation, white in time."""
    grid = dipgpe.Grid((16, 16), (8.0, 8.0), dtype=dtype, device=DEVICE)
    gamma, T, mu, dt, B = 0.3, 2.0, -0.4, 0.05, 20000
    bath = dipgpe.Bath(gamma, T, mu, cutoff=6.0, seed=11)
    step = free_stepper(grid, dt, bath)
    a1 = modes(grid, step.evolve(grid.zeros(B), 1)).to(C128)
    eps = 0.5 * grid.k2.double()
    inside = bath.mask(grid).bool()
    M = int(inside.sum())
    assert M == bath.modes(grid) and 0 < M < grid.size
    expected = 2 * gamma * T * dt * torch.exp(-gamma * (eps - mu) * dt)
    var = (a1.abs() ** 2).mean(0)
    ratio = var[inside] / expected[inside]
    assert float((ratio - 1).abs().max()) < 5 / math.sqrt(B)
    assert abs(float(ratio.mean()) - 1) < 4 / math.sqrt(B * M)
    assert float(var[~inside].max()) < 1e-10 * float(expected.max())
    # complex Gaussian: <|a|^4> = 2 <|a|^2>^2, <a^2> = 0
    kurt = (a1.abs() ** 4).mean(0)[inside] / var[inside] ** 2
    assert abs(float(kurt.mean()) - 2) < 0.05
    anomalous = (a1 * a1).mean(0)[inside].abs() / var[inside]
    assert float(anomalous.max()) < 5 / math.sqrt(B)
    # no correlation between two different modes
    flat = a1[:, inside]
    cross = (flat[:, :1].conj() * flat[:, 1:]).mean(0).abs() / torch.sqrt(var[inside][0] * var[inside][1:])
    assert float(cross.max()) < 5 / math.sqrt(B)
    # white in time: the second step's increment is uncorrelated with the first
    step2 = free_stepper(grid, dt, dipgpe.Bath(gamma, T, mu, cutoff=6.0, seed=12))
    psi1 = step2.evolve(grid.zeros(B), 1)
    first = modes(grid, psi1).to(C128)
    second = modes(grid, step2.evolve(psi1, 1)).to(C128)
    xi2 = second - torch.exp(-(1j + gamma) * (eps - mu) * dt) * first
    corr = (first.conj() * xi2).mean(0)[inside].abs() / var[inside]
    assert float(corr.max()) < 5 / math.sqrt(B)


def test_gate2_damping_rate_of_a_single_mode():
    """T = 0: a plane wave decays exactly as exp(-(i + gamma)(eps - mu) t)."""
    grid = dipgpe.Grid(32, 10.0, dtype=C128, device=DEVICE)
    gamma, mu, t = 0.05, -0.3, 4.0
    k = 3 * 2 * math.pi / 10.0
    psi = torch.exp(1j * k * grid.x64[0]).to(C128)
    step = free_stepper(grid, 0.1, dipgpe.Bath(gamma, 0.0, mu))
    out = step.evolve(psi, 40)
    exact = psi * cmath.exp(-(1j + gamma) * (0.5 * k * k - mu) * t)
    assert float((out - exact).abs().max()) < 1e-12


def trajectory_means(step, psi, samples, every, measure):
    """Time average of measure(psi) along each trajectory (batch entries stay separate)."""
    acc = 0.0
    for _ in range(samples):
        psi = step.evolve(psi, every)
        acc = acc + measure(psi)
    return acc / samples


def mean_and_error(per):
    """Mean over independent trajectories (axis 0) and its standard error."""
    return per.mean(0), per.std(0) / math.sqrt(per.shape[0])


@pytest.mark.parametrize("T,mu,gamma", [(1.0, -0.5, 0.2), (3.0, -2.0, 0.2), (1.0, -0.5, 0.05)])
def test_gate2_rayleigh_jeans_without_interactions(T, mu, gamma):
    """g = 0: every projected mode reaches N_k = T / (eps_k - mu), for any gamma
    (split-step bias (gamma (eps - mu) dt)^2 / 6 < 0.2% here). For g = 0 a change of T
    alone only rescales the field, so the second case also changes mu."""
    grid = dipgpe.Grid(64, 20.0, dtype=C64, device=DEVICE)
    dt, B = 0.05, 4096
    bath = dipgpe.Bath(gamma, T, mu, cutoff=8.0, seed=5)
    step = free_stepper(grid, dt, bath)
    slowest = gamma * abs(mu)                  # relaxation rate of the k = 0 amplitude
    psi = step.evolve(grid.zeros(B), round(5 / slowest / dt))
    occ = trajectory_means(step, psi, 40, round(1 / slowest / dt / 4), lambda p: modes(grid, p).abs().double() ** 2)
    inside = bath.mask(grid).bool()
    eps = 0.5 * grid.k2.double()
    m, se = mean_and_error(occ[:, inside] * (eps[inside] - mu) / T)
    assert float(se.max()) < 0.01
    assert float(((m - 1) / se).abs().max()) < 5



@pytest.mark.parametrize("T,mu,gamma", [(1.0, -0.5, 0.2), (3.0, -2.0, 0.2)])
def test_bose_spectrum_free_modes_reach_the_linear_response(T, mu, gamma):
    """g = 0, spectrum="bose" (noise coloured in time): every projected mode reaches the exact
    linear response for its damping gamma (eps - mu), dipgpe.bath_response.free_mode_occupation.
    That tends to 1 / (exp((eps - mu) / T) - 1) for small gamma; at gamma = 0.2 the Lorentzian
    width of the high modes lifts them above it, still well below Rayleigh-Jeans at the cutoff
    (6x at T = 3, 34x at T = 1). The split step biases the top modes by ~0.6% at dt = 0.05
    (Omega dt = 0.46), within the errors; at dt = 0.025 it is gone."""
    grid = dipgpe.Grid(64, 20.0, dtype=C64, device=DEVICE)
    dt, B = 0.05, 4096
    bath = dipgpe.Bath(gamma, T, mu, cutoff=8.0, seed=5, spectrum="bose")
    step = free_stepper(grid, dt, bath)
    slowest = gamma * abs(mu)
    psi = step.evolve(grid.zeros(B), round(5 / slowest / dt))
    occ = trajectory_means(step, psi, 40, round(1 / slowest / dt / 4), lambda p: modes(grid, p).abs().double() ** 2)
    inside = bath.mask(grid).bool()
    eps = 0.5 * grid.k2.double()
    expect = free_mode_occupation(eps[inside] - mu, gamma, T)
    m, se = mean_and_error(occ[:, inside] / expect)
    assert float(se.max()) < 0.02
    assert float(((m - 1) / se).abs().max()) < 5
    assert float((T / (eps[inside] - mu) / expect).max()) > 3       # well below Rayleigh-Jeans at the top


@pytest.mark.slow
def test_bose_spectrum_bogoliubov_modes_reach_the_linear_response():
    """Uniform 2D contact gas (g n = 4, k_B T = 1.5, gamma = 0.1), Bose-spectrum bath, Bose start.
    The Bogoliubov occupations, projected with dipgpe.noise.bogoliubov_amplitudes, reach the exact
    linear response of dipgpe.bath_response (damping matrix with the b-b* coupling of the
    overdamped phonons): near n_B(omega), far below the classical T / omega for omega of a few T.

    g = 0.005 and n = 800 keep the thermal fraction at ~0.35%. The measured occupations then sit
    0.5% above linear response (1% for m = 1-3). At g = 0.02, n = 200 (fraction ~1.4%) they sit
    2% (3%) above it, for the classical bath too: a nonlinear correction proportional to the
    thermal fraction, not a property of the coloured noise."""
    g, n, T, gamma, cutoff = 0.005, 800.0, 1.5, 0.1, 10.0
    grid = dipgpe.Grid((8, 64), (3.0, 24.0), dtype=C128, device=DEVICE)
    cell = dipgpe.Grid((8, 1), (3.0, 24.0 / 64), dtype=C128, device=DEVICE)
    modes_c = axial_modes(dipgpe.GPE(cell, dipgpe.Contact(g)), torch.full(cell.shape, math.sqrt(n), dtype=C128,
                                                                           device=DEVICE), 24.0, 6.0, n_start=4)
    psi0 = torch.full(grid.shape, math.sqrt(n), dtype=C128, device=DEVICE)
    B, snaps = 256, 40
    noise, _ = bogoliubov_noise(grid, modes_c, T, samples=B, seed=21, occupation="bose")
    step = dipgpe.SplitStep(dipgpe.GPE(grid, dipgpe.Contact(g)), 0.02,
                            bath=dipgpe.Bath(gamma, T, g * n, cutoff=cutoff, seed=22, spectrum="bose"))
    psi = step.evolve(psi0 + noise, 1000)
    acc = 0
    for _ in range(snaps):
        psi = step.evolve(psi, 50)
        ov = (psi0.conj() * psi).sum((1, 2))
        b, w, _ = bogoliubov_amplitudes(grid, modes_c, psi * (ov.conj() / ov.abs()).reshape(-1, 1, 1) - psi0)
        acc = acc + b.abs() ** 2
    per = (acc / snaps).cpu()                                           # (B, modes, 2)
    pred, _, _ = stationary_occupations(cell, modes_c, gamma, T, spectrum="bose", cutoff=cutoff)
    m, se = mean_and_error(per / pred[None])
    assert float(se.max()) < 0.05
    assert float(((m - 1) / se).abs().max()) < 5
    assert abs(float(m.mean()) - 1) < 0.01
    assert float((per.mean(0) * w[:, None] / T).min()) < 0.2           # Bose suppression is visible

def equipartition(model, mu, psi):
    """Re a_k* dK/da_k* per trajectory and mode, K = H - mu N."""
    grid = model.grid
    h = grid.ifft((0.5 * grid.k2 - mu) * grid.fft(psi)) + model.local_potential(dipgpe.density(psi)) * psi
    return (modes(grid, psi).conj() * modes(grid, h)).real.double()


@pytest.mark.gpu
@pytest.mark.slow
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("dtype", [C64, C128])
@pytest.mark.parametrize("T", [2.0, 5.0])
def test_gate2_equipartition_with_interactions(dtype, T):
    """1D quasi-condensate (g n = mu = 5, 41 modes): <a_k* dK/da_k*> = T for every projected
    mode. k_c < k_max / 2, so the cubic term does not alias into the projector. The k = 0
    mode is the most sensitive: a local step that freezes the density gave -4.8 T at this dt."""
    L, N = 20.0, 128
    grid = dipgpe.Grid(N, L, dtype=dtype, device="cuda")
    g, mu, gamma, dt, B = 0.05, 5.0, 0.1, 0.005, 8192
    model = dipgpe.GPE(grid, dipgpe.Contact(g))
    bath = dipgpe.Bath(gamma, T, mu, cutoff=20.0, seed=7)
    assert math.sqrt(2 * bath.cutoff) < 0.5 * math.pi / grid.dx[0]
    step = dipgpe.SplitStep(model, dt, bath=bath)
    psi = step.evolve(torch.full((B, N), math.sqrt(mu / g), dtype=dtype, device="cuda"), round(20 / dt))
    inside = bath.mask(grid).bool()
    per = trajectory_means(step, psi, 120, round(0.25 / dt), lambda p: equipartition(model, mu, p))[:, inside] / T
    m, se = mean_and_error(per)
    assert float(((m - 1) / se).abs().max()) < 5                  # every mode, k = 0 included
    rest, rest_se = mean_and_error(per[:, 1:].mean(1))            # all k != 0 modes together
    assert float(rest_se) < 1e-3 and abs(float(rest) - 1) < 5 * float(rest_se)


def damped_bogoliubov(k, gamma):
    """Linear modes of the simple-growth GPE about a uniform condensate (g n = mu = 1, so
    lengths in xi = 1 / sqrt(g n), times in 1 / (g n)). With u = dpsi_k, v = conj(dpsi_-k):
        i d/dt (u, v) = [[(1 - i gamma) A, (1 - i gamma)], [-(1 + i gamma), -(1 + i gamma) A]] (u, v),
    A = 1 + k^2/2, whose eigenvalues are exactly (derived here)
        w = +-sqrt(E^2 - gamma^2) - i gamma (1 + k^2/2),   E^2 = (k^2/2)(k^2/2 + 2).
    Returns (w, u, v) of the mode with Re w > 0."""
    A = 1 + 0.5 * k * k
    M = torch.tensor([[(1 - 1j * gamma) * A, 1 - 1j * gamma],
                      [-(1 + 1j * gamma), -(1 + 1j * gamma) * A]], dtype=C128)
    w, V = torch.linalg.eig(M)
    j = int(torch.argmax(w.real))
    return complex(w[j]), complex(V[0, j]), complex(V[1, j])


@pytest.mark.slow
@pytest.mark.parametrize("dtype,gamma,amp,tol", [(C128, 0.01, 1e-3, 1e-4), (C128, 0.1, 1e-3, 1e-4),
                                                 (C64, 0.1, 2e-2, 2e-3)])
def test_bogoliubov_mode_relaxes_at_simple_growth_rate(dtype, gamma, amp, tol):
    """One damped Bogoliubov mode per batch entry (k = 0.25, 1, 2, 3, T = 0): N_k = |psi_k|^2
    decays as exp(-2 Gamma_k t) with Gamma_k = gamma (1 + k^2/2), Krause & Bradley,
    arXiv:2505.03216v2, Eqs. (43) and (47) with gamma_eps = 0 (no energy damping), and the
    mode oscillates at sqrt(E^2 - gamma^2). The old frozen-density local step fails it
    (rate off by 1.3e-4 at gamma = 0.01, 4e-4 to 1.3e-3 at gamma = 0.1). complex64 needs a
    larger seed and fewer steps (ISSUES P6-2): with amplitude 1e-2 the k = 0.25 mode ends the
    fit at 5e-4 of the background and its rate is set by how exp rounds (ISSUES P7-6)."""
    L, N, dt = 8 * math.pi, 64, 0.01
    grid = dipgpe.Grid(N, L, dtype=dtype, device=DEVICE)
    model = dipgpe.GPE(grid, dipgpe.Contact(1.0))
    ls = [1, 4, 8, 12]
    x = grid.x64[0]
    psi = torch.ones((len(ls), N), dtype=C128, device=DEVICE)
    modes_w = []
    for row, l in enumerate(ls):
        k = 2 * math.pi * l / L
        w, u, v = damped_bogoliubov(k, gamma)
        E2 = 0.25 * k * k * (k * k + 4)
        assert abs(w - (math.sqrt(E2 - gamma ** 2) - 1j * gamma * (1 + k * k / 2))) < 1e-12
        psi[row] = psi[row] + amp * (u * torch.exp(1j * k * x) + v.conjugate() * torch.exp(-1j * k * x))
        modes_w.append(w)
    psi = psi.to(dtype)
    step = dipgpe.SplitStep(model, dt, bath=dipgpe.Bath(gamma, 0.0, 1.0))
    c0 = grid.fft(psi).to(C128)
    rows = torch.arange(len(ls))
    cols = torch.tensor(ls)
    every, samples = 10, round(3 / (-modes_w[0].imag) / (10 * dt))
    ts, cs = [], []
    for i in range(samples):
        psi = step.evolve(psi, every)
        ts.append((i + 1) * every * dt)
        cs.append((grid.fft(psi).to(C128)[rows, cols] / c0[rows, cols]).cpu())
    t, r = torch.tensor(ts, dtype=torch.float64), torch.stack(cs)          # r: (samples, modes)
    for row, w in enumerate(modes_w):
        keep = t * -w.imag < 3                                                 # down to N_k / N_k(0) = e^-6
        tk, rk = t[keep], r[keep, row]
        rate = -float((torch.log(rk.abs() ** 2) * tk).sum() / (tk * tk).sum()) / 2     # N_k ~ exp(-2 Gamma t)
        step_phase = torch.remainder(torch.diff(torch.angle(rk), prepend=torch.zeros(1)) + math.pi, 2 * math.pi) - math.pi
        omega = -float((torch.cumsum(step_phase, 0) * tk).sum() / (tk * tk).sum())
        k = 2 * math.pi * ls[row] / L
        assert abs(rate / (gamma * (1 + k * k / 2)) - 1) < tol, (k, rate)
        assert abs(omega / w.real - 1) < tol, (k, omega, w.real)


@pytest.mark.gpu
@pytest.mark.slow
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("dtype,T,B,samples", [(C64, 1.0, 128, 120), (C64, 2.0, 128, 120), (C128, 1.0, 64, 60)])
def test_equipartition_in_a_3d_dipolar_tube(dtype, T, B, samples):
    """164Dy tube (omega_perp = 2 pi x 150 Hz, units hbar omega_perp and l_perp), 700 atoms/um,
    a_s = 95 a0 (superfluid), dipoles along y with the tube cutoff, LHY; 28 x 28 x 24 points on
    10 x 10 x 8 l_perp, bath gamma = 0.05, kinetic cutoff 8 (867 modes), k_BT = 1 and 2
    (7.2 and 14.4 nK). Every plane wave of the projector carries <a_k* dK/da_k*> = T; the
    738 modes with k_z != 0 (no condensate) give the sharpest average. Without the
    projection-loss term in the local step that average is 0.990 (ISSUES P6-3)."""
    units = OscillatorUnits(164, 2 * math.pi * 150)
    a_s, a_dd = units.bohr(95.0), units.bohr(130.8)
    grid = dipgpe.Grid((28, 28, 24), (10.0, 10.0, 8.0), dtype=dtype, device="cuda")
    x, y, z = grid.x64
    model = dipgpe.GPE(grid, dipgpe.Potential((0.5 * (x * x + y * y)).expand(grid.shape).to(grid.real_dtype)),
                       dipgpe.Contact(4 * math.pi * a_s),
                       dipgpe.Dipolar(grid, 4 * math.pi * a_dd, direction=(0, 1, 0), cutoff="tube"),
                       dipgpe.LHY(dipgpe.lhy_coefficient(a_s, a_dd)))
    psi0 = dipgpe.normalize(grid, torch.exp(-(x * x + y * y) / 2 + 0 * z).to(dtype), units.per_micron(700) * 8.0)
    psi0 = dipgpe.SplitStep(model, 0.005, imaginary=True).evolve(psi0, 1000)    # near the ground state
    mu = float(dipgpe.chemical_potential(model, psi0))                           # 4.51
    bath = dipgpe.Bath(0.05, T, mu, cutoff=8.0, seed=9)
    dt = 0.005
    step = dipgpe.SplitStep(model, dt, bath=bath)
    psi = step.evolve(psi0.expand(B, *grid.shape).clone(), round(20 / dt))      # N_k relaxes at >= 2 gamma mu
    inside = bath.mask(grid).bool()
    assert int(inside.sum()) == 867
    per = trajectory_means(step, psi, samples, round(0.5 / dt), lambda p: equipartition(model, mu, p))[:, inside] / T
    m, se = mean_and_error(per)
    assert float(((m - 1) / se).abs().max()) < 5
    thermal = (grid.k64[2] != 0).expand(grid.shape)[inside]
    avg, avg_se = mean_and_error(per[:, thermal].mean(1))
    assert float(avg_se) < 2e-3 and abs(float(avg) - 1) < 5 * float(avg_se)


def test_gate3_reproducible_from_seed():
    grid = dipgpe.Grid(32, 10.0, dtype=C64, device=DEVICE)
    model = dipgpe.GPE(grid, dipgpe.Contact(0.1))
    psi0 = torch.ones((4, 32), dtype=C64, device=DEVICE)

    def run(seed):
        step = dipgpe.SplitStep(model, 0.01, bath=dipgpe.Bath(0.1, 1.0, 0.1, cutoff=10.0, seed=seed))
        return step.evolve(psi0, 50)

    a, b, c = run(1), run(1), run(2)
    assert torch.equal(a, b)
    assert float((a - c).abs().max()) > 0.1
    assert float((a[0] - a[1]).abs().max()) > 0.1           # batch entries get independent noise
    # the noise stream continues across evolve calls
    free = dipgpe.GPE(grid)
    one = dipgpe.SplitStep(free, 0.01, bath=dipgpe.Bath(0.1, 1.0, -0.1, seed=4))
    two = dipgpe.SplitStep(free, 0.01, bath=dipgpe.Bath(0.1, 1.0, -0.1, seed=4))
    assert torch.equal(one.evolve(psi0, 20), two.evolve(two.evolve(psi0, 10), 10))


def test_set_bath_mu_matches_a_stepper_built_with_that_mu():
    """A bath whose mu is moved after construction (ramps in benchmarks/tube_ramp.py) evolves
    exactly like one built with that mu, and moving it keeps the noise stream (white and
    coloured noise). The second check compares chunked runs: with interactions, two evolve
    calls differ from one call by rounding at the chunk boundary (~1e-9 after 20 steps)."""
    grid = dipgpe.Grid(32, 10.0, dtype=C128, device=DEVICE)
    model = dipgpe.GPE(grid, dipgpe.Contact(0.1))
    psi0 = torch.ones((2, 32), dtype=C128, device=DEVICE)
    for spectrum in ("classical", "bose"):
        def make(mu):
            return dipgpe.SplitStep(model, 0.01, bath=dipgpe.Bath(0.1, 1.0, mu, cutoff=10.0, seed=3, spectrum=spectrum))
        moved, built = make(0.3), make(0.1)
        moved.set_bath_mu(0.1)
        assert torch.equal(moved.evolve(psi0, 20), built.evolve(psi0, 20))
        one, two = make(0.1), make(0.1)
        plain = one.evolve(one.evolve(psi0, 10), 10)
        half = two.evolve(psi0, 10)
        two.set_bath_mu(0.1)
        assert torch.equal(plain, two.evolve(half, 10))


def test_bath_rejects_unsupported_settings():
    grid = dipgpe.Grid((16, 16), 8.0, device=DEVICE)
    bath = dipgpe.Bath(0.1, 1.0, 0.0)
    model = dipgpe.GPE(grid)
    with pytest.raises(ValueError):
        dipgpe.SplitStep(model, 0.01, imaginary=True, bath=bath)
    with pytest.raises(ValueError):
        dipgpe.SplitStep(model, 0.01, keep_norm=True, bath=bath)
    with pytest.raises(ValueError):
        dipgpe.SplitStep(model, 0.01, dipgpe.YOSHIDA4, bath=bath)
    with pytest.raises(NotImplementedError):
        dipgpe.SplitStep(dipgpe.GPE(grid, dipgpe.Rotation(0.5)), 0.01, bath=bath)
    with pytest.raises(ValueError):
        dipgpe.Bath(-0.1, 1.0, 0.0)
    with pytest.raises(ValueError):
        dipgpe.Bath(0.1, 1.0, 0.0, spectrum="planck")


def test_cutoff_bath_projects_output_and_chunks_consistently():
    """evolve() with a cutoff returns a field strictly inside the projected subspace, so
    chunked calls keep the second-order projection-loss correction intact."""
    grid = dipgpe.Grid(32, 10.0, dtype=C128, device=DEVICE)
    model = dipgpe.GPE(grid, dipgpe.Potential(dipgpe.harmonic(grid)))
    bath = dipgpe.Bath(0.05, 0.0, 2.0, cutoff=6.0)
    mask = bath.mask(grid)
    psi0 = grid.ifft(grid.fft(dipgpe.normalize(grid, dipgpe.gaussian(grid), 10.0)) * mask)
    s_one = dipgpe.SplitStep(model, 0.01, bath=bath)
    s_all = dipgpe.SplitStep(model, 0.01, bath=bath)
    a = psi0.clone()
    for _ in range(50):
        a = s_one.evolve(a, 1)
    b = s_all.evolve(psi0, 50)
    outside_b = b - grid.ifft(grid.fft(b) * mask)
    assert float(outside_b.norm() / b.norm()) < 1e-14
    assert float((a - b).norm() / b.norm()) < 1e-5
