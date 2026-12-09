"""Stationary Bogoliubov occupations of the linearized simple-growth SPGPE (exact linear response).

For the modes of :func:`dipgpe.noise.axial_modes` at axial momentum k_m, with the conventions of
:func:`dipgpe.noise.bogoliubov_noise` (the +k_m component of delta psi is sum_j (b_j(+) u_j -
b_j(-)* v_j*)), the amplitudes Y = (b(+), b(-)*) obey, to linear order,

    dY/dt = B Y + eta,   B = [[-i W - gamma M W, -gamma K W], [-gamma K* W, i W - gamma M* W]],

W = diag(omega), M_ij = int (u_i* u_j + v_i* v_j), K_ij = int (u_i* v_j* + v_i* u_j*): the damping
gamma (L - mu) is a matrix in the mode basis, coupling branches at the same m (M) and b to b*
(K), which matters for overdamped phonons. The noise, white in space within the projector with
plane-wave weights w_q, has the covariance s(nu) [[M_w, K_w], [K_w^H, M_w*]] with

    M_w = sum_q w_q (u_i(q)* u_j(q) + v_i(q)* v_j(q)),
    K_w = sum_q w_q (u_i(q)* v_j(-q)* + v_i(-q)* u_j(q)*)

(unitary Fourier coefficients on the cell's transverse grid; w_q = 1 gives M, K). With white noise
s = 2 gamma k_B T the stationary covariance is exactly the Gibbs one, <b_i b_j*> = (k_B T /
omega_i) delta_ij, whatever M and K. With the Bose spectrum of :mod:`dipgpe.thermal_noise`,
s(nu) = 2 gamma k_B T |H(nu / k_B T)|^2, a sum of Lorentzians, and the covariance follows in closed
form from the eigen-decomposition of B (residues). The truncation to the stored modes neglects their
coupling to the modes above them. The drift is not projected: the projector enters through the noise
weights only, while M, K and omega are those of the stored modes. That is exact when the modes have
no weight above the cutoff; for the C3a v2 tube modes below 2 k_B T (86.3 a0, cutoff 40) the
largest such weight is 1.4e-4.
"""

from __future__ import annotations

import math

import torch

from .thermal_noise import KAPPA, R


def _lorentzian_weights(kappa, r):
    """c_j with |H(x)|^2 = sum_j c_j 2 kappa_j / (kappa_j^2 + x^2) for H = sum_j r_j / (kappa_j - i x)."""
    k = torch.tensor(kappa, dtype=torch.float64)
    rr = torch.tensor(r, dtype=torch.float64)
    return k, rr * (rr[None, :] / (k[:, None] + k[None, :])).sum(1)


def _bose_kernel(la, lb, khat, c, T):
    """Stationary-covariance kernel of the Bose spectrum for the poles la (mode a) and lb (the
    conjugate pole of mode b): sum_j c_j T (la + lb - 2 k_j) / ((k_j - la)(k_j - lb)(la + lb)), with
    k_j = kappa_j k_B T. It equals -1/((k - la)(k + lb)) - 2k/((k^2 - lb^2)(la + lb)) wherever that
    form is defined, and stays finite where that form is 0/0 (an overdamped pole at lb = -k_j)."""
    J = 0
    for kh, cj in zip(khat, c):
        J = J + cj * T * (la + lb - 2 * kh) / ((kh - la) * (kh - lb) * (la + lb))
    return J


def stationary_occupations(cell, modes, gamma, temperature, *, spectrum="bose", cutoff=None,
                           plane_wave_weight=None, mode_cutoff=None):
    """Stationary <|b_j|^2> of every mode (both signs of k_m) under the linearized SPGPE.

    ``cell``: the one-point cell grid of :func:`dipgpe.noise.axial_modes` (its transverse
    wavevectors define the plane waves); ``cutoff``: the bath projector (kinetic energy k^2/2
    below it); ``spectrum``: "classical" (white) or "bose" (dipgpe.thermal_noise);
    ``plane_wave_weight``: optional callable of the kinetic energy that multiplies the white
    noise of each plane wave (for the k-space weight of earlier runs); ``mode_cutoff`` keeps
    omega below it. Returns (occupation of shape (n, 2), omega, m) in the order of
    :func:`dipgpe.noise.bogoliubov_amplitudes`."""
    if spectrum not in ("classical", "bose"):
        raise ValueError(f"spectrum must be 'classical' or 'bose', not {spectrum!r}")
    axis = modes["axis"]
    T, dV = float(temperature), modes["cell_dV"]
    trans = [d for d in range(cell.ndim) if d != axis]
    shape_t = [cell.shape[d] for d in trans]
    k2 = torch.zeros(shape_t, dtype=torch.float64)
    for i, d in enumerate(trans):
        kd = cell.k64[d].reshape(-1).cpu()
        view = [1] * len(trans)
        view[i] = -1
        k2 = k2 + kd.reshape(view) ** 2
    npts = math.prod(shape_t)
    norm = math.sqrt(dV / npts)
    kap, c = _lorentzian_weights(KAPPA, R)
    khat = kap * T
    k1 = 2 * math.pi / modes["length"]
    occ_all, w_all, m_all = [], [], []
    for m, w, u, v in zip(modes["m"], modes["omega"], modes["u"], modes["v"]):
        keep = w < mode_cutoff if mode_cutoff is not None else torch.ones(len(w), dtype=torch.bool)
        if not bool(keep.any()):
            continue
        w = w[keep].to(torch.float64)
        n = len(w)
        U = u[keep.to(u.device)].cpu().to(torch.complex128).reshape([n] + shape_t)
        V = v[keep.to(v.device)].cpu().to(torch.complex128).reshape([n] + shape_t)
        dims = tuple(range(1, U.ndim))
        Uf, Vf = U.reshape(n, -1), V.reshape(n, -1)
        M = (Uf.conj() @ Uf.T + Vf.conj() @ Vf.T) * dV
        K = (Uf.conj() @ Vf.conj().T + Vf.conj() @ Uf.conj().T) * dV
        eps = 0.5 * (k2 + (k1 * m) ** 2)
        wq = (eps < cutoff).to(torch.float64) if cutoff is not None else torch.ones_like(eps)
        if plane_wave_weight is not None:
            wq = wq * plane_wave_weight(eps)
        Ut = torch.fft.fftn(U, dim=dims) * norm                    # u(q)
        Vt = torch.fft.fftn(V, dim=dims) * norm                    # v(q)
        Vm = torch.roll(torch.flip(Vt, dims), [1] * len(dims), dims)   # v(-q)
        wf = wq.reshape(-1)
        Ut, Vt, Vm = Ut.reshape(n, -1), Vt.reshape(n, -1), Vm.reshape(n, -1)
        Mw = (Ut.conj() * wf) @ Ut.T + (Vt.conj() * wf) @ Vt.T
        Kw = (Ut.conj() * wf) @ Vm.conj().T + (Vm.conj() * wf) @ Ut.conj().T
        Wd = torch.diag(w).to(torch.complex128)
        B = torch.cat([torch.cat([-1j * Wd - gamma * M @ Wd, -gamma * K @ Wd], 1),
                       torch.cat([-gamma * K.conj() @ Wd, 1j * Wd - gamma * M.conj() @ Wd], 1)], 0)
        Q = torch.cat([torch.cat([Mw, Kw], 1), torch.cat([Kw.conj().T, Mw.conj()], 1)], 0)
        lam, P = torch.linalg.eig(B)
        Pi = torch.linalg.inv(P)
        Qp = Pi @ Q @ Pi.conj().T
        la, lb = lam[:, None], lam.conj()[None, :]
        if spectrum == "classical":
            J = -1.0 / (la + lb)
        else:
            J = _bose_kernel(la, lb, khat.tolist(), c.tolist(), T)
        C = P @ (Qp * J * (2 * gamma * T)) @ P.conj().T
        d = torch.diagonal(C).real
        occ_all.append(torch.stack([d[:n], d[n:]], dim=-1))
        w_all.append(w)
        m_all.append(torch.full((n,), m, dtype=torch.int64))
    return torch.cat(occ_all), torch.cat(w_all), torch.cat(m_all)


def free_mode_occupation(omega, gamma, temperature):
    """Stationary <|a|^2> of a free mode (frequency omega > 0 in the frame rotating at mu, damping
    gamma omega) under the Bose-spectrum noise: int dnu/2pi s(nu) / ((nu - omega)^2 + (gamma omega)^2),
    in closed form for the Lorentzian sum of |H|^2; it tends to n_B(omega) for gamma -> 0."""
    om = torch.as_tensor(omega, dtype=torch.float64)
    T = float(temperature)
    kap, c = _lorentzian_weights(KAPPA, R)
    G = gamma * om
    out = torch.zeros_like(om)
    for kj, cj in zip(kap.tolist(), c.tolist()):
        kh = kj * T
        out = out + cj * T * (kh + G) / (G * ((kh + G) ** 2 + om ** 2))
    return 2 * gamma * T * out
