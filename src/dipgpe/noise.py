"""Truncated-Wigner initial noise, in two bases.

:func:`wigner_noise`: free-particle modes (Kirkby et al., PRR 7 (2025), App. A,
Eqs. (A1)-(A2); paper C1). Each mode u_m (orthonormal) receives a complex Gaussian
amplitude a_m with <|a_m|^2> = 1 / (exp(eps_m / kT) - 1) + 1/2 (thermal plus half a
quantum), or 1/2 only (``temperature=0``); modes are kept below a cutoff energy
(default 2 kT). The noise field is sum_m a_m u_m, to be added to the condensate (or
ground state). Modes: plane waves exp(i k x) / sqrt(L) along one periodic ``axis``,
k != 0, eps = k^2 / 2 (free particle), times, on 2D/3D grids, products of harmonic-
oscillator eigenfunctions (frequencies ``omegas``) on the other axes with energies
omega (n + 1/2) measured from the transverse ground state.

:func:`bogoliubov_noise`: the Bogoliubov modes (u_j, v_j, omega_j) of a stationary
state that is uniform along one axis (a tube), delta psi = sum_j (b_j u_j - b_j* v_j*)
with <|b_j|^2> = 1 / (exp(omega_j / kT) - 1) + 1/2: the Wigner distribution of the
thermal state of the Bogoliubov Hamiltonian. In a dense condensate the free-particle
occupations 1 / (exp(k^2 / 2kT) - 1) overfill the long axial wavelengths, whose
energies are phonon energies, so :func:`wigner_noise` does not give a thermal state
there (ISSUES C3a2-3); this basis does. The modes come from :func:`axial_modes`,
which is the expensive step (save and reuse them).

:func:`bogoliubov_amplitudes` is the inverse: the amplitudes b_j of a fluctuation field in
the same modes, a mode-resolved thermometer (:func:`bose_temperature`).
"""

from __future__ import annotations

import cmath
import math
import warnings

import torch

from .bdg import bogoliubov


def hermite_functions(x, n_max, omega=1.0):
    """phi_0 .. phi_n_max of the 1D oscillator of frequency omega at x (float64 rows)."""
    s = math.sqrt(omega)
    xi = x * s
    out = [torch.exp(-xi * xi / 2) * (omega / math.pi) ** 0.25]
    if n_max >= 1:
        out.append(math.sqrt(2.0) * xi * out[0])
    for n in range(2, n_max + 1):
        out.append(math.sqrt(2.0 / n) * xi * out[n - 1] - math.sqrt((n - 1) / n) * out[n - 2])
    return out


def wigner_noise(grid, temperature, *, axis=-1, omegas=None, cutoff=None, k_max=None, samples=None,
                 seed=0, return_modes=False):
    """Noise field(s) sum_m a_m u_m (see the module docstring), shape grid.shape
    or (samples, *grid.shape). ``temperature`` is k_B T in the model's energy unit;
    0 gives quantum noise only, with modes |k| < k_max (required then).
    ``cutoff`` (energy) defaults to 2 kT. ``omegas`` are the transverse
    oscillator frequencies for the axes other than ``axis`` (default 1).
    Returns (noise, info) with info = {"modes", "mean_added_atoms"} (the
    expected number of atoms the noise adds, <sum |a_m|^2>)."""
    axis = axis % grid.ndim
    if temperature <= 0 and k_max is None:
        raise ValueError("quantum noise needs k_max")
    if cutoff is None:
        cutoff = 2.0 * temperature if temperature > 0 else math.inf
    L = grid.length[axis]
    k1 = 2 * math.pi / L
    others = [d for d in range(grid.ndim) if d != axis]
    omegas = [1.0] * len(others) if omegas is None else list(omegas)
    # transverse quantum numbers with energy below the cutoff
    n_max = [int(cutoff / w) if math.isfinite(cutoff) else 0 for w in omegas]
    trans = [()]
    for nm in n_max:
        trans = [t + (n,) for t in trans for n in range(nm + 1)]
    trans = [t for t in trans if sum(n * w for n, w in zip(t, omegas)) < cutoff]
    l_max = math.floor(math.sqrt(2 * cutoff) / k1) if math.isfinite(cutoff) else math.floor(k_max / k1)
    if k_max is not None:
        l_max = min(l_max, math.floor(k_max / k1 - 1e-12))
    gen = torch.Generator(device="cpu").manual_seed(seed)
    B = 1 if samples is None else int(samples)
    device = grid.device
    x_axis = grid.x64[axis].reshape(-1)
    herm = [hermite_functions(grid.x64[d].reshape(-1), nm, w) for d, nm, w in zip(others, n_max, omegas)]
    noise = torch.zeros((B,) + grid.shape, dtype=torch.complex128, device=device)
    added = 0.0
    count = 0
    for t in trans:
        e_t = sum(n * w for n, w in zip(t, omegas))
        ls = [l for l in range(-l_max, l_max + 1) if l != 0 and e_t + 0.5 * (k1 * l) ** 2 < cutoff]
        if not ls:
            continue
        eps = torch.tensor([e_t + 0.5 * (k1 * l) ** 2 for l in ls], dtype=torch.float64)
        occ = (1 / torch.expm1(eps / temperature) if temperature > 0 else torch.zeros_like(eps)) + 0.5
        a = torch.complex(torch.randn((B, len(ls)), generator=gen, dtype=torch.float64),
                          torch.randn((B, len(ls)), generator=gen, dtype=torch.float64)) * torch.sqrt(occ / 2)
        a = a.to(device)
        k = torch.tensor([k1 * l for l in ls], dtype=torch.float64, device=device)
        waves = torch.exp(1j * k[:, None] * x_axis[None, :]) / math.sqrt(L)       # (modes, N_axis)
        line = a @ waves.to(torch.complex128)                                      # (B, N_axis)
        prof = None                                                                # transverse product
        for d, n, h in zip(others, t, herm):
            shape = [1] * grid.ndim
            shape[d] = -1
            f = h[n].reshape(shape)
            prof = f if prof is None else prof * f
        shape = [B] + [1] * grid.ndim
        shape[1 + axis] = -1
        term = line.reshape(shape)
        noise = noise + (term * prof if prof is not None else term)
        added += float(occ.sum())
        count += len(ls)
    noise = noise.to(grid.dtype)
    if samples is None:
        noise = noise[0]
    return noise, {"modes": count, "mean_added_atoms": added}


def _uv(omega, f_minus, g):
    """u, v with int (|u|^2 - |v|^2) dV = 1 from :func:`dipgpe.bdg.bogoliubov`'s f_- = u - v
    and g = M f_- = omega f_+ (both normalized there to f_-^H M f_- = 1, i.e. BdG norm 1 / omega)."""
    s = torch.sqrt(omega).to(f_minus.device).reshape((-1,) + (1,) * (f_minus.ndim - 1))
    f_plus, f_minus = g / s, f_minus * s
    return 0.5 * (f_plus + f_minus), 0.5 * (f_plus - f_minus)


def axial_modes(cell_model, cell_psi, length, cutoff, *, axis=-1, n_start=8, n_max=256, tol=1e-6,
                max_iter=1000, patience=3, verbose=False):
    """Bogoliubov modes with 0 < omega < ``cutoff`` of a stationary state that is uniform
    along ``axis``, for the axial momenta k_m = 2 pi m / ``length``, m >= 0.

    ``cell_model`` lives on a grid with one point along ``axis`` and the transverse grid
    of the tube; ``cell_psi`` is the state there (complex128 for an accurate operator).
    Each m is one :func:`dipgpe.bdg.bogoliubov` solve at Bloch momentum q = k_m,
    warm-started from the previous m; the number of modes doubles until one lies above
    the cutoff. At m = 0 the gauge mode (omega = 0) is dropped. The scan stops after
    ``patience`` momenta in a row without a mode below the cutoff, once k_m^2 / 2 >
    cutoff. The modes at -k_m are the same transverse functions: on a one-point cell
    the operator depends on q only through q^2 and the interaction at k = q, which is
    even in q for the local terms and for dipoles parallel or perpendicular to the axis.

    Returns a dict with "m", "omega" (float64 tensors), "u", "v" ((n, *cell shape)
    complex128 tensors on the cell's device, int (|u|^2 - |v|^2) dV = 1 over the cell),
    "cutoff", "axis", "length", "cell_length", "cell_dV", "iterations", "residual"."""
    grid = cell_model.grid
    axis = axis % grid.ndim
    if grid.shape[axis] != 1:
        raise ValueError("axial_modes needs a cell with one point along the axis")
    k1 = 2 * math.pi / length
    out = {"m": [], "omega": [], "u": [], "v": [], "cutoff": float(cutoff), "axis": axis, "length": float(length),
           "cell_length": float(grid.length[axis]), "cell_dV": float(grid.dV), "iterations": [], "residual": []}
    n, x0, empty, m = n_start, None, 0, 0
    while True:
        q = k1 * m
        while True:
            extra = 1 if m == 0 else 0                          # room for the gauge mode
            w, f, info = bogoliubov(cell_model, cell_psi, q=q, n_modes=n + extra, axis=axis, tol=tol,
                                    max_iter=max_iter, x0=x0)
            g = info["g"]
            x0 = g
            if m == 0:
                if float(w[0]) > 1e-3:
                    raise RuntimeError(f"axial_modes: no gauge mode at q = 0 (lowest omega {float(w[0]):.3g})")
                w, f, g = w[1:], f[1:], g[1:]
            if bool((w < cutoff).all()) and n < n_max:
                n = min(2 * n, n_max)
                continue
            break
        keep = w < cutoff
        if bool(keep.all()):
            warnings.warn(f"axial_modes: all {n} modes at m = {m} lie below the cutoff (raise n_max)", RuntimeWarning)
        u, v = _uv(w[keep], f[keep], g[keep])
        out["m"].append(m)
        out["omega"].append(w[keep].cpu())
        out["u"].append(u)
        out["v"].append(v)
        out["iterations"].append(info["iterations"])
        out["residual"].append(max(info["residual"]))
        if verbose:
            print(f"  m = {m}: {int(keep.sum())} modes below {cutoff:g} (lowest {float(w[0]):.4f}), "
                  f"{info['iterations']} iterations", flush=True)
        empty = 0 if bool(keep.any()) else empty + 1
        if empty >= patience and 0.5 * q * q > cutoff:
            return out
        n = max(n_start, int(keep.sum()) + 2)
        m += 1


def _checked_cutoff(grid, modes, cutoff):
    """Check that the modes of :func:`axial_modes` fit ``grid``; return the cutoff to use."""
    axis = modes["axis"]
    cell_shape = list(grid.shape)
    cell_shape[axis] = 1
    if list(modes["u"][0].shape[1:]) != cell_shape:
        raise ValueError(f"modes are on a cell of shape {list(modes['u'][0].shape[1:])}, the grid needs {cell_shape}")
    L, N = grid.length[axis], grid.shape[axis]
    if abs(L - modes["length"]) > 1e-9 * L:
        raise ValueError(f"modes were computed for length {modes['length']}, the grid has {L}")
    if cutoff is None:
        cutoff = modes["cutoff"]
    elif cutoff > modes["cutoff"] * (1 + 1e-12):
        raise ValueError(f"cutoff {cutoff} exceeds the modes' cutoff {modes['cutoff']}")
    if 2 * max(modes["m"]) >= N:
        raise ValueError("the grid does not resolve the highest axial momentum of the modes")
    return cutoff


def bogoliubov_noise(grid, modes, temperature, *, cutoff=None, samples=None, seed=0, occupation="wigner"):
    """Noise field(s) sum_j (b_j u_j - b_j* v_j*) on ``grid`` (shape grid.shape or
    (samples, *grid.shape)) for the modes of :func:`axial_modes`, computed on the
    transverse grid of ``grid`` for its length along the axis, with complex Gaussian b_j.
    ``occupation`` sets <|b_j|^2>:
    - "wigner": 1 / (exp(omega_j / kT) - 1) + 1/2 (1/2 at ``temperature`` 0), the truncated-Wigner
      thermal state;
    - "bose": 1 / (exp(omega_j / kT) - 1), the target of the Bose-spectrum SPGPE (dipgpe.bath);
    - "classical": T / omega_j, the harmonic Gibbs state of the classical field, the stationary
      state of the classical SPGPE to quadratic order.
    Every m > 0 gives the modes at +k_m and -k_m, with independent amplitudes.
    ``cutoff`` (default: the modes' own) keeps omega_j below it, e.g. to reuse a mode
    set computed for a higher temperature. Returns (noise, info) with info =
    {"modes", "mean_added_atoms"} (<int |delta psi|^2>) as :func:`wigner_noise`."""
    axis = modes["axis"]
    cutoff = _checked_cutoff(grid, modes, cutoff)
    L, N = grid.length[axis], grid.shape[axis]
    k1 = 2 * math.pi / L
    z0 = float(grid.x64[axis].reshape(-1)[0])
    if occupation not in ("wigner", "bose", "classical"):
        raise ValueError(f"occupation must be 'wigner', 'bose' or 'classical', not {occupation!r}")
    B = 1 if samples is None else int(samples)
    gen = torch.Generator(device="cpu").manual_seed(seed)
    spec = torch.zeros((B,) + tuple(grid.shape), dtype=torch.complex128, device=grid.device)
    dims = tuple(range(1, grid.ndim + 1))
    added, count = 0.0, 0
    for m, w, u, v in zip(modes["m"], modes["omega"], modes["u"], modes["v"]):
        keep = w < cutoff
        if not bool(keep.any()):
            continue
        w = w[keep]
        u, v = u[keep.to(u.device)].to(grid.device), v[keep.to(v.device)].to(grid.device)
        if occupation == "classical":
            if temperature <= 0:
                raise ValueError("classical occupations need a temperature")
            occ = temperature / w
        else:
            occ = (1 / torch.expm1(w / temperature) if temperature > 0 else torch.zeros_like(w))
            occ = occ + (0.5 if occupation == "wigner" else 0.0)
        sides = 2 if m > 0 else 1
        b = [(torch.complex(torch.randn((B, len(w)), generator=gen, dtype=torch.float64),
                            torch.randn((B, len(w)), generator=gen, dtype=torch.float64))
              * torch.sqrt(occ / 2)).to(grid.device) for _ in range(sides)]
        bp, bm = b[0], b[-1]                                   # amplitudes of the modes at +k_m and -k_m
        # momentum +k_m: b+ u - conj(b-) conj(v); momentum -k_m: b- u - conj(b+) conj(v)
        plus = torch.einsum("bj,j...->b...", bp, u) - torch.einsum("bj,j...->b...", bm.conj(), v.conj())
        spec.narrow(axis + 1, m % N, 1).add_(plus * cmath.exp(1j * k1 * m * z0))
        if m > 0:
            minus = torch.einsum("bj,j...->b...", bm, u) - torch.einsum("bj,j...->b...", bp.conj(), v.conj())
            spec.narrow(axis + 1, (-m) % N, 1).add_(minus * cmath.exp(-1j * k1 * m * z0))
        norms = ((u.abs() ** 2 + v.abs() ** 2).sum(dim=dims) * modes["cell_dV"]).cpu()
        added += sides * float((occ * norms).sum())
        count += sides * len(w)
    noise = torch.fft.ifft(spec, dim=axis + 1) * (N * math.sqrt(modes["cell_length"] / L))
    noise = noise.to(grid.dtype)
    if samples is None:
        noise = noise[0]
    return noise, {"modes": count, "mean_added_atoms": added}


def bogoliubov_amplitudes(grid, modes, dpsi, *, cutoff=None):
    """Amplitudes of the modes of :func:`axial_modes` in a fluctuation field: the inverse of
    :func:`bogoliubov_noise`. ``dpsi`` (shape grid.shape or (samples, *grid.shape)) is the
    field minus the stationary state, after removing any drift of the global phase. With
    P_{+-m} the axial Fourier components of dpsi (dpsi = sqrt(cell_length / L) sum_m P_m
    e^{i k_m z}), on the cell,

        b_j(+k_m) = int [u_j* P_{+m} + v_j* conj(P_{-m})] dV,   b_j(-k_m): +m and -m exchanged,

    exact for any dpsi in the span of the modes and blind to the modes above them and to the
    gauge and number directions (symplectic orthogonality). Returns (b, omega, m): b of
    shape (samples, n, 2) ((n, 2) for a single field), [..., 0] the modes at +k_m and
    [..., 1] at -k_m (the same at m = 0); omega (float64) and m (int64) of shape (n,), in
    the order of the modes. ``cutoff`` (default: the modes' own) keeps omega_j below it."""
    axis = modes["axis"]
    cutoff = _checked_cutoff(grid, modes, cutoff)
    L, N = grid.length[axis], grid.shape[axis]
    k1 = 2 * math.pi / L
    z0 = float(grid.x64[axis].reshape(-1)[0])
    single = dpsi.dim() == grid.ndim
    if single:
        dpsi = dpsi.unsqueeze(0)
    B = dpsi.shape[0]
    P = torch.fft.fft(dpsi, dim=axis + 1) * (math.sqrt(L / modes["cell_length"]) / N)
    bs, ws, ms = [], [], []
    for m, w, u, v in zip(modes["m"], modes["omega"], modes["u"], modes["v"]):
        keep = w < cutoff
        if not bool(keep.any()):
            continue
        w = w[keep]
        n = len(w)
        U = u[keep.to(u.device)].to(P.device, P.dtype).reshape(n, -1).conj()
        V = v[keep.to(v.device)].to(P.device, P.dtype).reshape(n, -1).conj()
        phase = cmath.exp(-1j * k1 * m * z0)
        Pp = P.narrow(axis + 1, m % N, 1).reshape(B, -1) * phase
        Pm = P.narrow(axis + 1, (-m) % N, 1).reshape(B, -1) * phase.conjugate()
        bp = (U @ Pp.T + V @ Pm.conj().T).T * modes["cell_dV"]
        bm = (U @ Pm.T + V @ Pp.conj().T).T * modes["cell_dV"]
        bs.append(torch.stack([bp, bm], dim=-1))
        ws.append(w)
        ms.append(torch.full((n,), m, dtype=torch.int64))
    b = torch.cat(bs, dim=1)
    return (b[0] if single else b), torch.cat(ws), torch.cat(ms)


def bose_temperature(occupation, omega):
    """k_B T at which a mode of frequency omega has the Bose occupation 1 / (exp(omega / k_B T) - 1)
    equal to ``occupation`` (-> omega * occupation, the classical temperature, for large occupations)."""
    return omega / torch.log1p(1 / occupation)
