"""Fused CUDA kernels (dipgpe.kernels) against their torch implementation on the CPU."""

import pytest
import torch

from dipgpe import kernels
from util import C64, C128, rel_l2

pytestmark = pytest.mark.gpu
if not torch.cuda.is_available():
    pytest.skip("CUDA not available", allow_module_level=True)

TOL = {C64: 2e-6, C128: 1e-13}
REAL = {C64: torch.float32, C128: torch.float64}
SHAPE = (3, 16, 12, 10)      # batch of 3 on a 16 x 12 x 10 grid


def _pair(fn, *args, **kw):
    """fn on CUDA tensors (fused kernel) and on CPU copies (torch operations)."""
    def move(a, device):
        if isinstance(a, (list, tuple)):
            return type(a)(move(x, device) for x in a)
        return a.to(device) if torch.is_tensor(a) else a
    cuda = fn(*move(args, "cuda"), **kw)
    cpu = fn(*move(args, "cpu"), **kw)
    return cuda.cpu(), cpu


def _field(dtype, shape=SHAPE, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(shape, dtype=dtype, generator=g)


def _real(dtype, shape, seed=1):
    g = torch.Generator().manual_seed(seed)
    return torch.rand(shape, dtype=REAL[dtype], generator=g)


def test_fused_path_active():
    """On CUDA the stepper must use the jiterator kernels, not a silent fallback."""
    assert kernels.fused_available()


@pytest.mark.slow
@pytest.mark.parametrize("dtype", [C64, C128])
@pytest.mark.parametrize("powers", [(), ((1.0, 2.5),), ((1.0, 2.5), (1.5, 0.7)), ((2.0, 0.3), (1.3, -0.4))])
@pytest.mark.parametrize("with_u, with_c", [(True, False), (False, False), (True, True)])
@pytest.mark.parametrize("s", [0.01, -0.02j, 0.01 - 0.0005j])
def test_local_phase(dtype, powers, with_u, with_c, s):
    psi = _field(dtype)
    U = _real(dtype, SHAPE[1:]) if with_u else None                 # broadcast over the batch
    c = _real(dtype, (3, 1, 1, 1)) + 0.5 if with_c else None        # one factor per batch entry
    a, b = _pair(kernels.local_phase, psi, U, powers, s, c)
    assert rel_l2(a, b) < TOL[dtype]


@pytest.mark.slow
@pytest.mark.parametrize("dtype", [C64, C128])
@pytest.mark.parametrize("m", [None, -0.003])
@pytest.mark.parametrize("powers", [((1.0, 2.5),), ((1.0, 2.5), (1.5, 0.7))])
def test_bath_potential(dtype, m, powers):
    rho = _real(dtype, SHAPE, seed=2)
    U = _real(dtype, SHAPE[1:])
    a, b = _pair(kernels.bath_potential, rho, U, powers, m)
    assert rel_l2(a, b) < TOL[dtype]


@pytest.mark.slow
@pytest.mark.parametrize("dtype", [C64, C128])
@pytest.mark.parametrize("correct", [False, True])
def test_apply_potential(dtype, correct):
    psi, w = _field(dtype), _field(dtype, seed=3)
    U = _real(dtype, SHAPE)
    s = 0.01 - 0.0005j
    a, b = _pair(kernels.apply_potential, psi, U, s, w if correct else None, 0.5 * s * s)
    assert rel_l2(a, b) < TOL[dtype]


def _axis_factors(dtype, b=0.7):
    shape = SHAPE[1:]
    out = []
    for axis, n in enumerate(shape):
        view = [1] * len(shape)
        view[axis] = n
        k = torch.linspace(-3.0, 3.0, n, dtype=torch.float64).reshape(view)
        out.append(torch.exp(-0.5j * b * k * k).to(dtype))
    return out


@pytest.mark.slow
@pytest.mark.parametrize("dtype", [C64, C128])
@pytest.mark.parametrize("n", [1, 2, 3])
def test_multiply(dtype, n):
    a, b = _pair(kernels.multiply, _field(dtype), *_axis_factors(dtype)[:n])
    assert rel_l2(a, b) < TOL[dtype]


@pytest.mark.slow
@pytest.mark.parametrize("dtype", [C64, C128])
@pytest.mark.parametrize("masked, noisy", [(False, False), (True, False), (False, True), (True, True)])
def test_bath_kinetic(dtype, masked, noisy):
    psi = _field(dtype)
    mask = (_real(dtype, SHAPE[1:]) > 0.3).to(REAL[dtype]) if masked else None
    G = 0.37 * _field(dtype, SHAPE[1:], seed=5) if noisy else None
    z = _field(dtype, seed=4) if noisy else None
    a, b = _pair(kernels.bath_kinetic, psi, _axis_factors(dtype), 0.9 + 0.1j, mask, G, z)
    assert rel_l2(a, b) < TOL[dtype]


@pytest.mark.parametrize("dtype", [C64, C128])
def test_density_matches_diagnostics_bitwise(dtype):
    from dipgpe.diagnostics import density
    psi = _field(dtype).cuda()
    assert torch.equal(kernels.density(psi), density(psi))


@pytest.mark.parametrize("dtype", [C64, C128])
def test_products_round_like_torch(dtype):
    """The fused kernels form complex products as torch does (bitwise), so rounding
    patterns of the replaced torch operations are kept (docs/ISSUES.md P7-4)."""
    psi = _field(dtype).cuda()
    f = [x.cuda() for x in _axis_factors(dtype)]
    assert torch.equal(kernels.multiply(psi, *f), psi * (f[0] * f[1] * f[2]))
    U = _real(dtype, SHAPE).cuda()
    s = 0.01 - 0.001j
    assert torch.equal(kernels.apply_potential(psi, U, s), psi * torch.exp((-1j * s) * U))
    q = 0.99 + 0.01j                            # tensor times Python scalar: torch puts the scalar first
    assert torch.equal(kernels.bath_kinetic(psi, f, q), psi * (f[0] * f[1] * f[2] * q))
