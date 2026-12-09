"""Gate: the current SplitStep reproduces the frozen pre-fused stepper (tests/reference_stepper.py)
to round-off on models covering every local term, rotation, the bath (SPGPE and PGPE), both
schemes, time-dependent terms, keep_norm, imaginary time and batches. The bath noise comes from
the same seeded generator in both, so the comparison is pointwise."""

import pytest
import torch

import dipgpe
from reference_stepper import SplitStep as ReferenceSplitStep
from util import C64, C128, DEVICE, rel_l2

pytestmark = pytest.mark.slow

TOL = {C64: 3e-5, C128: 1e-12}


def _batch(grid, n=3):
    """Different clouds with norms 1..n, so each entry needs its own renormalization."""
    return torch.stack([dipgpe.normalize(grid, dipgpe.gaussian(grid, 0.3 * i, 1.5 + 0.3 * i, momentum=0.2 * i), i + 1.0)
                        for i in range(n)])


def _case(name, dtype):
    g3 = dipgpe.Grid((32,) * 3, 20.0, dtype=dtype, device=DEVICE)
    g2 = dipgpe.Grid((64,) * 2, 20.0, dtype=dtype, device=DEVICE)
    trap2, trap3 = dipgpe.Potential(dipgpe.harmonic(g2)), dipgpe.Potential(dipgpe.harmonic(g3))
    psi3 = dipgpe.normalize(g3, dipgpe.gaussian(g3, 0.0, 2.0))
    psi2 = dipgpe.normalize(g2, dipgpe.gaussian(g2, 0.0, 2.0, momentum=0.5))
    dt2, dt3 = dipgpe.max_stable_dt(g2, safety=0.5), dipgpe.max_stable_dt(g3, safety=0.5)
    dt2y = dipgpe.max_stable_dt(g2, dipgpe.YOSHIDA4, safety=0.5)
    dt3y = dipgpe.max_stable_dt(g3, dipgpe.YOSHIDA4, safety=0.5)
    dip = lambda: dipgpe.GPE(g3, trap3, dipgpe.Contact(100.0), dipgpe.Dipolar(g3, 60.0), dipgpe.LHY(5.0))
    stir2 = dipgpe.gaussian_obstacle(g2, 5.0, 1.0, lambda t: (2.0 * t - 1.0, 0.3))
    stir3 = dipgpe.gaussian_obstacle(g3, 5.0, 1.0, lambda t: (2.0 * t - 1.0, 0.3, 0.0))
    ramp = lambda: dipgpe.GPE(g2, trap2, dipgpe.Potential(stir2), dipgpe.Contact(lambda t: 100.0 + 50.0 * t),
                              dipgpe.LHY(lambda t: 1.0 + t))
    q2d = lambda: dipgpe.GPE(g2, trap2, dipgpe.Contact(50.0), dipgpe.Quasi2DDipolar(g2, 40.0, l_z=0.5))
    rot2 = lambda: dipgpe.GPE(g2, trap2, dipgpe.Contact(100.0), dipgpe.Rotation(0.7))
    rot3 = lambda: dipgpe.GPE(g3, trap3, dipgpe.Contact(100.0), dipgpe.Dipolar(g3, 60.0), dipgpe.LHY(5.0),
                              dipgpe.Rotation(0.5))
    rot3t = lambda: dipgpe.GPE(g3, trap3, dipgpe.Potential(stir3), dipgpe.Contact(lambda t: 100.0 + 50.0 * t),
                               dipgpe.Rotation(0.5))
    sp2 = lambda: dipgpe.GPE(g2, trap2, dipgpe.Contact(100.0))
    free = lambda: dipgpe.GPE(g2)
    spgpe = lambda seed: dipgpe.Bath(0.05, 10.0, 20.0, cutoff=8.0, seed=seed)
    cases = {
        # name: (model factory, psi, SplitStep keywords, steps)
        "free": (free, psi2, dict(dt=dt2), 50),
        "3d_dipolar_lhy": (dip, psi3, dict(dt=dt3), 50),
        "3d_dipolar_lhy_keep_norm": (dip, psi3, dict(dt=dt3, keep_norm=True), 50),
        "3d_dipolar_lhy_imaginary": (dip, psi3, dict(dt=0.005, imaginary=True), 60),
        "2d_stirrer_ramps_yoshida4": (ramp, psi2, dict(dt=dt2y, scheme=dipgpe.YOSHIDA4, t0=0.2), 50),
        "2d_quasi2d_dipolar": (q2d, psi2, dict(dt=dt2), 50),
        "2d_rotation": (rot2, psi2, dict(dt=dt2), 50),
        "2d_rotation_imaginary": (rot2, psi2, dict(dt=0.005, imaginary=True), 60),
        "3d_rotation_dipolar_yoshida4": (rot3, psi3, dict(dt=dt3y, scheme=dipgpe.YOSHIDA4), 40),
        "3d_rotation_stirrer_ramp": (rot3t, psi3, dict(dt=dt3, t0=0.1), 40),
        "2d_spgpe_cutoff": (sp2, psi2, dict(dt=dt2, bath=spgpe(5)), 50),
        "2d_pgpe_cutoff": (sp2, psi2, dict(dt=dt2, bath=dipgpe.Bath(0.0, 0.0, 0.0, cutoff=8.0)), 50),
        "2d_spgpe_no_cutoff": (sp2, psi2, dict(dt=dt2, bath=dipgpe.Bath(0.1, 1.0, 2.0, seed=2)), 50),
        "2d_spgpe_stirrer_ramps": (ramp, psi2, dict(dt=dt2, t0=0.2, bath=spgpe(4)), 50),
        "3d_spgpe_dipolar_lhy": (dip, psi3, dict(dt=dt3, bath=dipgpe.Bath(0.05, 2.0, 10.0, cutoff=8.0, seed=3)), 40),
        "batch_3d_dipolar_imaginary": (dip, _batch(g3), dict(dt=0.005, imaginary=True), 60),
        "batch_2d_rotation_imaginary": (rot2, _batch(g2), dict(dt=0.005, imaginary=True), 60),
        "batch_3d_dipolar_keep_norm": (dip, _batch(g3), dict(dt=dt3, keep_norm=True), 40),
        "batch_2d_spgpe": (sp2, _batch(g2), dict(dt=dt2, bath=spgpe(5)), 50),
    }
    return cases[name]


NAMES = ["free", "3d_dipolar_lhy", "3d_dipolar_lhy_keep_norm", "3d_dipolar_lhy_imaginary",
         "2d_stirrer_ramps_yoshida4", "2d_quasi2d_dipolar", "2d_rotation", "2d_rotation_imaginary",
         "3d_rotation_dipolar_yoshida4", "3d_rotation_stirrer_ramp", "2d_spgpe_cutoff", "2d_pgpe_cutoff",
         "2d_spgpe_no_cutoff", "2d_spgpe_stirrer_ramps", "3d_spgpe_dipolar_lhy", "batch_3d_dipolar_imaginary",
         "batch_2d_rotation_imaginary", "batch_3d_dipolar_keep_norm", "batch_2d_spgpe"]


def compare(name, dtype):
    """(worst relative difference over batch entries, smallest change from the start)."""
    make, psi, kw, steps = _case(name, dtype)
    model_old, model_new = make(), make()
    old, new = ReferenceSplitStep(model_old, **kw), dipgpe.SplitStep(model_new, **kw)
    half = steps // 2                           # two evolve calls: t and the RNG carry over
    # SplitStep projects onto the cutoff subspace at the end of evolve(); apply the same
    # projection to the frozen pre-fused reference so the comparison isolates the kernels.
    proj = (lambda f: model_old.grid.ifft(model_old.grid.fft(f) * new._mask)) if new._outside is not None else (lambda f: f)
    a = proj(old.evolve(proj(old.evolve(psi, half)), steps - half))
    b = new.evolve(new.evolve(psi, half), steps - half)
    assert abs(old.t - new.t) < 1e-12
    if psi.dim() == model_old.grid.ndim:
        a, b, psi = a[None], b[None], psi[None]
    diff = max(rel_l2(b[i], a[i]) for i in range(a.shape[0]))
    change = min(rel_l2(a[i], psi[i]) for i in range(a.shape[0]))
    return diff, change


@pytest.mark.filterwarnings("ignore::RuntimeWarning")
@pytest.mark.parametrize("dtype", [C64, C128])
@pytest.mark.parametrize("name", NAMES)
def test_matches_reference(name, dtype):
    diff, change = compare(name, dtype)
    assert diff < TOL[dtype]
    if name != "free":
        assert change > 1e-2          # the run did something the comparison can see
