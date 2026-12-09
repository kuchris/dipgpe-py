"""Finite-temperature Hartree-Fock-Bogoliubov-Popov (HFB-Popov) and dipolar thermal
fluctuations (Route D: exact quantum Bose-Einstein statistics without classical UV divergence).

Two complementary tools, both using DipGPE's dimensionless units (hbar = m = 1, k_B T -> T):

1. :func:`hfb_popov`: self-consistent modal HFB-Popov solver in 1D, 2D or 3D (Griffin,
   PRB 53, 9341 (1996); Hutchinson, Zaremba & Griffin, PRL 78, 1842 (1997)). Solves the
   condensate GPE with thermal mean-field potential V_th = 2 g n_tilde + Phi_dd[n_tilde],
   diagonalizes the gapless Popov Bogoliubov modes (dipgpe.bdg), populates them with the
   exact Bose-Einstein distribution n_B(omega) = 1 / (exp(omega / T) - 1), and optionally
   closes the UV tail above the highest explicit mode with the exact local semiclassical
   Hartree-Fock integral (:func:`semiclassical_density`).

2. :class:`ThermalFluctuation`: local-density 3D dipolar Bogoliubov thermal free-energy
   term f_th(n, T) and chemical-potential shift d f_th / dn (Sanchez-Baena et al.,
   Nat. Commun. 14, 1868 (2023), Eqs. (2)-(5)), the finite-T counterpart of LHY. Plugs
   directly into :class:`dipgpe.GPE` and works with ``ground_state``, ``SplitStep``,
   ``bogoliubov`` and ``mep``.
"""

from __future__ import annotations

import functools
import math

import torch

from .bdg import bogoliubov, constrained_hessian
from .diagnostics import density, norm
from .fields import normalize
from .minimize import ground_state
from .model import GPE
from .noise import _uv
from .terms import Contact, Dipolar, LHY, Potential, Quasi2DDipolar, _gauss_legendre


# --- Semiclassical Hartree-Fock thermal density -------------------------------------

@functools.lru_cache(maxsize=None)
def _semi_quad(n=48):
    """Composite Gauss-Legendre nodes/weights on [0, 10] in u = sqrt(x - x0) (float64)."""
    u0, w0 = _gauss_legendre(n)
    panels = ((0.0, 0.5), (0.5, 2.0), (2.0, 10.0))
    us = [0.5 * (b - a) * u0 + 0.5 * (a + b) for a, b in panels]
    ws = [0.5 * (b - a) * w0 for a, b in panels]
    return torch.cat(us), torch.cat(ws)


def semiclassical_density(ndim, V_hf, mu, temperature, e_cut=0.0):
    """Local semiclassical Hartree-Fock thermal density in d = 1, 2 or 3 dimensions:

        n_sc(x) = int_{p^2/2 + V_hf(x) - mu >= e_cut} (d^d p / (2 pi)^d) n_B(p^2/2 + V_hf(x) - mu).

    With Delta = max(V_hf - mu, 0), x0 = max(e_cut - Delta, 0) / T and a = Delta / T,
    all integrals converge smoothly in u = sqrt(x - x0) (2D is exact in closed form).
    Returns a float64 tensor of the same shape and device as ``V_hf``.
    """
    if ndim not in (1, 2, 3):
        raise ValueError("ndim must be 1, 2 or 3")
    T = float(temperature)
    V = torch.as_tensor(V_hf, dtype=torch.float64)
    if T <= 0.0:
        return torch.zeros_like(V)
    delta = torch.clamp(V - float(mu), min=0.0)
    a = delta / T
    x0 = torch.clamp(float(e_cut) - delta, min=0.0) / T
    z = a + x0                                                 # minimal dimensionless energy >= 0
    if ndim == 2:
        # Exact: (T / 2 pi) int_{x0}^inf dx / (exp(x + a) - 1) = -(T / 2 pi) log(1 - exp(-z))
        # Clamp tiny z to avoid log(0) if e_cut = 0 and Delta = 0
        z_safe = torch.clamp(z, min=1e-12)
        return -(T / (2.0 * math.pi)) * torch.where(
            z_safe < 40.0, torch.log(-torch.expm1(-z_safe)), -torch.exp(-z_safe)
        )
    u, w = _semi_quad()
    u, w = u.to(V.device), w.to(V.device)
    flat_a = a.reshape(-1, 1)
    flat_x0 = x0.reshape(-1, 1)
    u2 = (u * u)[None, :]
    arg = flat_a + flat_x0 + u2                                # (M, Q)
    arg_safe = torch.clamp(arg, min=1e-12, max=700.0)
    # 1 / (exp(arg) - 1), zero for arg > 700
    occ = torch.where(arg < 700.0, 1.0 / torch.expm1(arg_safe), torch.zeros_like(arg))
    if ndim == 1:
        # (1 / pi) sqrt(T / 2) int_0^inf (2 u / sqrt(x0 + u^2)) du / (exp(a + x0 + u^2) - 1)
        pref = math.sqrt(2.0 * T) / math.pi
        jac = torch.where(flat_x0 > 0, u[None, :] / torch.sqrt(flat_x0 + u2), torch.ones_like(u2))
        val = pref * ((jac * occ) @ w)
    else:
        # (T^(3/2) / (sqrt(2) pi^2)) int_0^inf 2 u sqrt(x0 + u^2) du / (exp(a + x0 + u^2) - 1)
        # Note at a = x0 = 0: 2 u^2 / (exp(u^2) - 1) -> 2 smoothly as u -> 0.
        pref = math.sqrt(2.0) * (T ** 1.5) / (math.pi ** 2)
        jac = u[None, :] * torch.sqrt(flat_x0 + u2)
        val = pref * ((jac * occ) @ w)
    return val.reshape(V.shape)


# --- Self-consistent modal HFB-Popov solver -----------------------------------------

def _split_model(model, t):
    """Extract static external potential, contact coupling, dipolar terms, and remaining local terms."""
    grid = model.grid
    for term in model.terms:
        if not hasattr(term, "local"):
            raise NotImplementedError(f"hfb_popov does not support non-local term {type(term).__name__}")
    V_ext = torch.zeros(grid.shape, dtype=torch.float64, device=grid.device)
    g_contact = 0.0
    dipolar_terms = []
    other_terms = []
    for term in model.local_terms:
        if isinstance(term, Potential):
            V_ext = V_ext + term.local(None, t).to(torch.float64)
        elif isinstance(term, Contact):
            g_contact += float(term.at(t))
            other_terms.append(term)
        elif isinstance(term, (Dipolar, Quasi2DDipolar)):
            dipolar_terms.append(term)
            other_terms.append(term)
        else:
            other_terms.append(term)
    return V_ext, g_contact, dipolar_terms, other_terms


def _thermal_mean_field(g_contact, dipolar_terms, n_th, real_dtype):
    """V_th = 2 g n_tilde + sum Phi_dd[n_tilde] (float64)."""
    V = (2.0 * g_contact) * n_th
    for dd in dipolar_terms:
        V = V + dd.potential(n_th.to(real_dtype)).to(torch.float64)
    return V


def _hf_potential(V_ext, g_contact, dipolar_terms, n0, n_th, real_dtype):
    """V_HF = V_ext + 2 g (n0 + n_tilde) + sum Phi_dd[n0 + n_tilde] for semiclassical tail."""
    ntot = n0 + n_th
    V = V_ext + (2.0 * g_contact) * ntot
    for dd in dipolar_terms:
        V = V + dd.potential(ntot.to(real_dtype)).to(torch.float64)
    return V


def hfb_popov(model, psi0, temperature, *, total_atoms=None, n_modes=16, semiclassical_tail=True,
              quantum_depletion=None, mixing=0.5, tol=1e-5, max_iter=60, gs_tol=None, bdg_tol=1e-6,
              t=0.0, strict=True, verbose=False):
    """Self-consistent finite-temperature Hartree-Fock-Bogoliubov-Popov solver (fixed total N).

    Solves the coupled condensate GPE and gapless Popov Bogoliubov equations:

        [-1/2 nabla^2 + V_ext + g (n0 + 2 n_tilde) + Phi_dd[n0 + n_tilde] + ...] psi0 = mu psi0,
        n_tilde(x) = sum_{omega_j > 0} [(|u_j|^2 + |v_j|^2) n_B(omega_j) (+ |v_j|^2)] + n_sc(x),

    with N0 + int n_tilde dV = N. When ``model`` contains an :class:`dipgpe.LHY` term,
    ``quantum_depletion`` defaults to False so T = 0 quantum fluctuations are not double-counted;
    otherwise it defaults to False as well (thermal Popov) and may be set True for full Popov.
    ``semiclassical_tail=True`` adds the exact local Hartree-Fock momentum integral above the
    highest computed Bogoliubov mode ``omega[-1]``, removing sensitivity to ``n_modes``.

    Returns ``(psi0, n_th, info)`` where ``psi0`` is the condensate wavefunction (norm N0),
    ``n_th`` is the non-condensate density (float64, integral N_th), and ``info`` holds
    ``mu``, ``N0``, ``N_th``, ``condensate_fraction``, ``omega``, ``u``, ``v``, ``n_modal``,
    ``n_tail``, ``iterations``, ``converged``, ``condensed``, ``delta_n``, ``delta_mu``.
    """
    grid = model.grid
    T = float(temperature)
    if T < 0.0:
        raise ValueError("temperature must be non-negative")
    N_total = float(norm(grid, psi0)) if total_atoms is None else float(total_atoms)
    if N_total <= 0.0:
        raise ValueError("total_atoms must be positive")
    if quantum_depletion is None:
        quantum_depletion = False
    if quantum_depletion and any(isinstance(term, LHY) for term in model.local_terms):
        raise ValueError("quantum_depletion=True with LHY would double-count T = 0 quantum fluctuations")

    V_ext, g_contact, dipolar_terms, other_terms = _split_model(model, t)
    n_th = torch.zeros(grid.shape, dtype=torch.float64, device=grid.device)
    psi = normalize(grid, psi0, N_total)
    N0 = N_total
    mu_prev = None
    x0_bdg = None
    converged = False
    condensed = True
    delta_n = delta_mu = float("inf")
    omega = u = v = None
    n_modal = n_tail = torch.zeros_like(n_th)

    for it in range(1, max_iter + 1):
        V_th = _thermal_mean_field(g_contact, dipolar_terms, n_th, grid.real_dtype)
        eff_model = GPE(grid, Potential((V_ext + V_th).to(grid.real_dtype)), *other_terms)
        psi, gs_info = ground_state(eff_model, normalize(grid, psi, N0), tol=gs_tol, t=t,
                                    preconditioner="combined" if torch.any(V_ext != 0) else "kinetic")
        mu = float(gs_info["mu"])

        if T == 0.0 and not quantum_depletion:
            n_new = torch.zeros_like(n_th)
            n_modal = n_tail = n_new
            omega = torch.empty(0, dtype=torch.float64, device=grid.device)
            u = v = torch.empty((0,) + grid.shape, dtype=torch.complex128, device=grid.device)
            delta_n = delta_mu = 0.0
            converged = True
            break

        # Solve Popov BdG modes. For an ideal gas (no nonlinear terms), M = L has psi0 in its
        # kernel, so solve L u = omega u directly on the complement of psi0 (with v = 0).
        has_nonlinear = any(getattr(m, "nonlinear", True) for m in eff_model.local_terms)
        if not has_nonlinear:
            omega, u_modes, _ = constrained_hessian(eff_model, psi, n_modes=n_modes, tol=bdg_tol,
                                                    x0=x0_bdg, t=t)
            x0_bdg = u_modes
            u = u_modes
            v = torch.zeros_like(u)
        else:
            w_all, f_all, bdg_info = bogoliubov(
                eff_model, psi, q=0.0, n_modes=n_modes + 1, tol=bdg_tol, x0=x0_bdg, t=t
            )
            x0_bdg = bdg_info["g"]
            scale_w = max(float(w_all[-1]), 1.0)
            keep = w_all > 1e-4 * scale_w
            omega = w_all[keep]
            if len(omega) == 0:
                raise RuntimeError("hfb_popov: no positive-frequency Bogoliubov modes found")
            u, v = _uv(omega, f_all[keep], bdg_info["g"][keep])
        if T > 0.0:
            x_occ = omega.to(grid.device) / T
            occ = torch.where(x_occ < 700.0, 1.0 / torch.expm1(torch.clamp(x_occ, min=1e-12, max=700.0)),
                              torch.zeros_like(x_occ))
        else:
            occ = torch.zeros_like(omega, device=grid.device)
        occ_view = occ.reshape((-1,) + (1,) * grid.ndim)
        u2, v2 = u.abs() ** 2, v.abs() ** 2
        n_modal = ((u2 + v2) * occ_view).sum(dim=0)
        if quantum_depletion:
            n_modal = n_modal + v2.sum(dim=0)

        if semiclassical_tail and T > 0.0:
            n0_field = density(psi).to(torch.float64)
            V_hf = _hf_potential(V_ext, g_contact, dipolar_terms, n0_field, n_th, grid.real_dtype)
            e_cut = float(omega[-1])
            n_tail = semiclassical_density(grid.ndim, V_hf, mu, T, e_cut=e_cut)
        else:
            n_tail = torch.zeros_like(n_modal)

        n_new = n_modal + n_tail
        N_th_new = float(grid.integrate(n_new))
        delta_n = float(grid.integrate((n_new - n_th).abs())) / N_total
        delta_mu = abs(mu - mu_prev) / max(abs(mu), 1.0) if mu_prev is not None else float("inf")
        if verbose:
            print(f"hfb_popov it={it}: N0/N={N0 / N_total:.5f}, N_th_new/N={N_th_new / N_total:.5f}, "
                  f"mu={mu:.6f}, dn={delta_n:.2e}, dmu={delta_mu:.2e}", flush=True)

        if N_th_new >= N_total:
            # Above critical temperature T_c (condensate depleted)
            n_mixed = (1.0 - mixing) * n_th + mixing * n_new
            if float(grid.integrate(n_mixed)) >= 0.999 * N_total:
                n_th = n_new
                N0 = 0.0
                condensed = False
                break
            n_th = n_mixed
        else:
            n_th = (1.0 - mixing) * n_th + mixing * n_new

        N_th_cur = float(grid.integrate(n_th))
        N0 = max(N_total - N_th_cur, 1e-6 * N_total)
        mu_prev = mu
        if delta_n < tol and delta_mu < tol:
            # Re-solve condensate once at the converged n_th so (psi, mu, n_th) are mutually consistent
            V_th = _thermal_mean_field(g_contact, dipolar_terms, n_th, grid.real_dtype)
            eff_model = GPE(grid, Potential((V_ext + V_th).to(grid.real_dtype)), *other_terms)
            psi, gs_info = ground_state(eff_model, normalize(grid, psi, N0), tol=gs_tol, t=t,
                                        preconditioner="combined" if torch.any(V_ext != 0) else "kinetic")
            mu = float(gs_info["mu"])
            converged = True
            break

    if not converged and condensed and strict:
        raise RuntimeError(f"hfb_popov: did not converge in {max_iter} iterations "
                           f"(delta_n={delta_n:.2e}, delta_mu={delta_mu:.2e})")

    N_th = float(grid.integrate(n_th))
    info = {
        "mu": mu,
        "N0": N0 if condensed else 0.0,
        "N_th": N_th,
        "condensate_fraction": (N0 / N_total) if condensed else 0.0,
        "omega": omega.cpu() if omega is not None else torch.empty(0),
        "u": u,
        "v": v,
        "n_modal": n_modal,
        "n_tail": n_tail,
        "iterations": it,
        "converged": converged,
        "condensed": condensed,
        "delta_n": delta_n,
        "delta_mu": delta_mu,
    }
    return psi, n_th, info


# --- Finite-T 3D dipolar Bogoliubov thermal-fluctuation LDA term --------------------

@functools.lru_cache(maxsize=None)
def _thermal_universal_table():
    """Universal 1D dimensionless Bogoliubov thermal integrals F0(s^2), F1(s^2), s*F2(s^2)
    tabulated in s = sqrt(alpha) = sqrt(n c / T) on a stretched grid u = log(1 + s) in [0, u_max].

        F0(a) = int_0^inf sqrt(x) log(1 - exp(-sqrt(x(x + 2a)))) dx
        F1(a) = dF0/da = int_0^inf x^(3/2) / y / (exp(y) - 1) dx,   y = sqrt(x(x + 2a))
        F2(a) = dF1/da = -int_0^inf x^(5/2) / y^3 * [1/(e^y-1) + y e^y/(e^y-1)^2] dx

    Because F0 and F1 are analytic in s = sqrt(a) at s = 0 (F1(s^2) = sqrt(pi)/2 zeta(3/2)
    - sqrt(2) pi s + O(s^2)), cubic Hermite interpolation in u = log(1 + s) achieves ~1e-9
    accuracy across all s in [0, 300], and the exact phonon asymptotics apply above s_max.
    """
    # Integrate over w = sqrt(y) where y = sqrt(x(x + 2a)) = w^2, dy = 2 w dw:
    # removes the y^(-1/2) singularity of F1(0) at y = 0 so every integrand is smooth for all a >= 0.
    q0, qw0 = _gauss_legendre(64)
    panels = ((0.0, 0.5), (0.5, 2.0), (2.0, 7.0))              # w = 7 -> y = 49, exp(-49) ~ 5e-22
    ws = torch.cat([0.5 * (b - a) * q0 + 0.5 * (a + b) for a, b in panels])
    ww = torch.cat([0.5 * (b - a) * qw0 for a, b in panels])
    ys = ws * ws
    wy = (2.0 * ws) * ww

    u_max = math.log1p(300.0)
    n_grid = 512
    u_grid = torch.linspace(0.0, u_max, n_grid, dtype=torch.float64)
    s_grid = torch.expm1(u_grid)                               # s = sqrt(alpha) in [0, 300]
    a = (s_grid * s_grid)[:, None]                             # (G, 1)
    y = ys[None, :]                                            # (1, Q)
    r = torch.sqrt(y * y + a * a)
    # Stable x = sqrt(y^2 + a^2) - a = y^2 / (sqrt(y^2 + a^2) + a)
    x = (y * y) / (r + a)
    dx_dy = y / r
    expm1_y = torch.expm1(y)
    occ = 1.0 / expm1_y
    log_term = torch.log(-torch.expm1(-y))                     # log(1 - e^-y) < 0

    F0 = (torch.sqrt(x) * log_term * dx_dy) @ wy
    F1 = ((x ** 1.5) / y * occ * dx_dy) @ wy
    # dF1/da = -int (x^(5/2) / y^3) * (occ + y * exp(y) * occ^2) dx
    #        = -int (x^(5/2) / (y^2 * r)) * (occ + y * (1 + occ) * occ) dy
    dF1_da = -((x ** 2.5) / (y * y * r) * (occ + y * (1.0 + occ) * occ)) @ wy
    # Analytic limit of s * F2(s^2) at s = 0 is -pi / sqrt(2)
    sF2 = torch.where(s_grid > 0, s_grid * dF1_da, torch.full_like(s_grid, -math.pi / math.sqrt(2.0)))
    # Derivatives with respect to u = log(1 + s) for cubic Hermite interpolation:
    # d/du = (1 + s) d/ds = (1 + s) * 2 s d/da
    dF0_du = (1.0 + s_grid) * (2.0 * s_grid) * F1
    dF1_du = (1.0 + s_grid) * 2.0 * sF2
    return u_max, n_grid, F0, dF0_du, F1, dF1_du, sF2


def _eval_universal(alpha):
    """Evaluate (F0(alpha), F1(alpha), F2(alpha)) on a float64 tensor alpha >= 0."""
    u_max, n_grid, F0, dF0_du, F1, dF1_du, sF2 = _thermal_universal_table()
    dev = alpha.device
    F0, dF0_du, F1, dF1_du, sF2 = (t.to(dev) for t in (F0, dF0_du, F1, dF1_du, sF2))
    du = u_max / (n_grid - 1)
    s = torch.sqrt(torch.clamp(alpha, min=0.0))
    u = torch.log1p(s)
    hi = u >= u_max
    pos = torch.clamp(u / du, max=float(n_grid - 1) - 1e-12)
    i = pos.to(torch.int64)
    t = pos - i.to(torch.float64)
    # Cubic Hermite basis on [0, 1]
    t2, t3 = t * t, t * t * t
    h00 = 2 * t3 - 3 * t2 + 1
    h10 = t3 - 2 * t2 + t
    h01 = -2 * t3 + 3 * t2
    h11 = t3 - t2

    f0 = h00 * F0[i] + h10 * du * dF0_du[i] + h01 * F0[i + 1] + h11 * du * dF0_du[i + 1]
    f1 = h00 * F1[i] + h10 * du * dF1_du[i] + h01 * F1[i + 1] + h11 * du * dF1_du[i + 1]
    # Exact derivative of the cubic Hermite interpolant of F1: dF1/da = (dF1/du) / (2 s (1 + s))
    dh00 = 6 * t2 - 6 * t
    dh10 = 3 * t2 - 4 * t + 1
    dh01 = -6 * t2 + 6 * t
    dh11 = 3 * t2 - 2 * t
    df1_du = (dh00 * F1[i] + dh01 * F1[i + 1]) / du + dh10 * dF1_du[i] + dh11 * dF1_du[i + 1]
    f2 = torch.where(s > 0, df1_du / torch.where(s > 0, 2.0 * s * (1.0 + s), torch.ones_like(s)), torch.zeros_like(s))

    # Exact phonon asymptotics for alpha >= 300^2 = 9e4:
    # F0(a) ~ -(pi^4 / (45 sqrt(2))) a^(-3/2) -> f_th ~ -pi^2 T^4 / (90 c_s^3)
    a_safe = torch.where(hi, alpha, torch.ones_like(alpha))
    c_ph = (math.pi ** 4) / math.sqrt(2.0)
    f0 = torch.where(hi, -c_ph / (45.0 * a_safe ** 1.5), f0)
    f1 = torch.where(hi, c_ph / (30.0 * a_safe ** 2.5), f1)
    f2 = torch.where(hi, -c_ph / (12.0 * a_safe ** 3.5), f2)
    return f0, f1, f2


class ThermalFluctuation:
    """Finite-temperature 3D dipolar Bogoliubov thermal-fluctuation term in LDA
    (Sanchez-Baena et al., Nat. Commun. 14, 1868 (2023), Eqs. (2)-(5)).

    Adds the Helmholtz free-energy density of thermally populated Bogoliubov modes,

        f_th(n, T) = T int (d^3 k / (2 pi)^3) ln(1 - exp(-omega_k(n) / T)),
        Delta mu_th(n, T) = d f_th / dn,

    integrated over angles u = cos(theta) in [0, 1] with positive effective coupling
    c(u) = 4 pi a_s (1 + eps_dd (3 u^2 - 1)) > 0 (analogous to the real part of Q5 in LHY).
    At T = 0 it vanishes identically. Plugs into :class:`dipgpe.GPE` alongside ``Contact``,
    ``Dipolar`` and ``LHY``, supporting ``ground_state``, ``SplitStep``, ``bogoliubov`` and ``mep``.
    """

    nonlinear = True

    def __init__(self, a_s, a_dd, temperature, *, angle_points=32):
        self.a_s = float(a_s)
        self.a_dd = float(a_dd)
        self.temperature = float(temperature)
        if self.a_s <= 0.0:
            raise ValueError("a_s must be positive")
        if self.temperature < 0.0:
            raise ValueError("temperature must be non-negative")
        g = 4.0 * math.pi * self.a_s
        eps_dd = self.a_dd / self.a_s
        u_min = math.sqrt((eps_dd - 1.0) / (3.0 * eps_dd)) if eps_dd > 1.0 else 0.0
        if u_min >= 1.0:
            self._c = torch.empty(0, dtype=torch.float64)
            self._w = torch.empty(0, dtype=torch.float64)
        else:
            q, w = _gauss_legendre(angle_points)
            u = 0.5 * (1.0 - u_min) * q + 0.5 * (1.0 + u_min)
            self._w = 0.5 * (1.0 - u_min) * w
            self._c = g * (1.0 + eps_dd * (3.0 * u * u - 1.0))

        u_max, _, F0, _, _, _, _ = _thermal_universal_table()
        self._f0_zero = float(F0[0])

    def _eval(self, rho):
        """Return (f_th, dmu_th, d2f_dn2) in float64."""
        rho64 = rho.to(torch.float64)
        T = self.temperature
        if T == 0.0 or len(self._c) == 0:
            z = torch.zeros_like(rho64)
            return z, z, z
        dev = rho64.device
        c = self._c.to(dev)                                    # (A,)
        w = self._w.to(dev)                                    # (A,)
        pref = ((2.0 * T) ** 1.5) / (4.0 * math.pi ** 2)
        alpha = (rho64.reshape(-1, 1) / T) * c[None, :]        # (N, A)
        f0, f1, f2 = _eval_universal(alpha)
        f_th = (T * pref) * (f0 @ w)
        dmu = pref * (f1 @ (w * c))
        d2 = (pref / T) * (f2 @ (w * c * c))
        return f_th.reshape(rho64.shape), dmu.reshape(rho64.shape), d2.reshape(rho64.shape)

    def free_energy_density(self, density):
        """Full Helmholtz free-energy density f_th(n, T) (including the n = 0 ideal-gas value)."""
        f_th, _, _ = self._eval(density)
        return f_th

    def local(self, density, t=0.0):
        _, dmu, _ = self._eval(density)
        return dmu.to(density.dtype)

    def energy_density(self, density, t=0.0):
        """f_th(n, T) - f_th(0, T): vanishes at n = 0 (box-size independent for trapped clouds)
        while having the exact derivative local(n) = d f_th / dn."""
        f_th, _, _ = self._eval(density)
        if self.temperature > 0.0 and len(self._c) > 0:
            pref = ((2.0 * self.temperature) ** 1.5) / (4.0 * math.pi ** 2)
            f_zero = self.temperature * pref * self._f0_zero * float(self._w.sum())
            f_th = f_th - f_zero
        return f_th.to(density.dtype)

    def response(self, density, drho, q=0.0, axis=-1, t=0.0):
        _, _, d2 = self._eval(density)
        rdt = drho.real.dtype if drho.is_complex() else drho.dtype
        return d2.to(rdt) * drho
