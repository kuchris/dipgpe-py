"""Split-step Fourier time stepping.

One step of a scheme is the composition

    L(a0) K(b0) L(a1) K(b1) ... K(b_{m-1}) L(a_m)

where K(b) = exp(-i b tau T) is the exact kinetic step in k-space and
L(a) = exp(-i a tau U(|psi|^2)) the pointwise local step. Real time uses
tau = dt; imaginary time uses tau = -i dt and renormalizes after each step.
With a :class:`dipgpe.bath.Bath` (SPGPE) tau = (1 - i gamma) dt, the operator
is L - mu, and the kinetic step projects onto the bath's modes and adds the
noise between its two halves. In real time the last local substep of a step is
merged with the first one of the next step, so Strang costs one FFT pair per step.
Each pointwise part of a substep is one fused kernel on CUDA (:mod:`dipgpe.kernels`).
The implementation before the fused kernels is frozen in tests/reference_stepper.py.
"""

from __future__ import annotations

import cmath
import math
import warnings
from dataclasses import dataclass, replace

import torch

from . import kernels
from .diagnostics import norm
from .thermal_noise import BoseNoise


@dataclass(frozen=True)
class Scheme:
    name: str
    a: tuple  # local-step coefficients, length m + 1
    b: tuple  # kinetic-step coefficients, length m
    order: int


STRANG = Scheme("strang", (0.5, 0.5), (1.0,), 2)

# Yoshida's fourth-order triple jump of Strang steps. The middle weight is
# negative, which is fine in real time but diverges in imaginary time.
_W1 = 1.0 / (2.0 - 2.0 ** (1.0 / 3.0))
_W0 = 1.0 - 2.0 * _W1
YOSHIDA4 = Scheme("yoshida4",
                  (_W1 / 2, (_W1 + _W0) / 2, (_W0 + _W1) / 2, _W1 / 2),
                  (_W1, _W0, _W1), 4)


def max_stable_dt(grid, scheme=STRANG, safety=0.8):
    """Largest real-time dt that avoids the split-step resonance instability.

    For the nonlinear GPE on a non-vanishing background, a split step is
    unstable once the kinetic phase of the highest retained mode,
    |b| dt |k|^2_max / 2 (plus g n dt), reaches ~pi: the discrete kinetic rotation
    resonates with the nonlinear step (cf. Weideman & Herbst 1986). Measured on a
    2D uniform condensate: stable at 0.92 of the bound, unstable at 0.97. In 2D on
    a square grid the bound is dt < dx^2 / pi, so the step is limited by dx^2 like
    explicit schemes. Returns safety * 2 pi / (max|b| |k|^2_max).

    ``grid`` may also be a model. With a :class:`dipgpe.terms.Rotation` the bound is
    unchanged for trapped clouds: measured at Omega = 0.5 and 0.9 (2D, g = 100),
    stable at 0.95 and unstable at 1.1 of it, as without rotation, because the
    kinetic pieces 1/2 (k_x + Omega y)^2 only exceed k_max^2/2 where the density
    vanishes. A rotating state with density at large |r| may need a smaller dt.
    """
    grid = getattr(grid, "grid", grid)
    k2_max = sum((math.pi / dx) ** 2 for dx in grid.dx)
    return safety * 2 * math.pi / (max(abs(b) for b in scheme.b) * k2_max)


class SplitStep:
    """Advances psi under a :class:`dipgpe.model.GPE` with a fixed dt.

    The stepper keeps the physical time ``t`` (start ``t0``), advanced by each
    real-time :meth:`evolve` call. A local substep is evaluated at the time the
    kinetic substeps have reached, so time-dependent potentials stay second order
    (Strang) and the merged boundary substeps share one time.

    keep_norm (real time only): rescale psi to its input norm at the end of each
    :meth:`evolve` call. The GPE conserves the norm exactly, but single-precision
    cuFFT loses about 1e-7 to 4e-7 of it per FFT pair (measured on an RTX 5070 Ti),
    which accumulates linearly in long complex64 runs. This projection removes
    that drift; it does not correct phase round-off. For long runs call evolve in
    chunks (tens to hundreds of steps): drift inside one long call still shifts
    the nonlinear phase rotation.

    A real-time stepper for a nonlinear model warns when dt exceeds
    max_stable_dt(safety=0.9): such runs blow up after a growth time of order
    1 / (g n) (see :func:`max_stable_dt`).

    bath: a :class:`dipgpe.bath.Bath` turns the step into the simple-growth SPGPE.
    Each kinetic substep of weight b becomes K(b/2) [+ noise] K(b/2), with noise
    of variance 2 gamma T b dt per projected mode drawn from a generator seeded
    with bath.seed (independent for each leading batch entry). For g = 0 the
    stationary occupations are then Rayleigh-Jeans up to a relative bias
    (gamma (eps - mu) dt)^2 / 6. Damping changes the density during the local
    step, so U is evaluated at the density halfway through it (one more
    local_potential per step, an FFT pair with Dipolar); freezing the start
    density instead biases the equilibrium at first order (ISSUES P6-1). With a
    cutoff, the local step also adds back (s^2/2) U (1 - P) U psi, s = a tau: the
    projector applied after exp(-i s U) removes that much more than the projected
    flow exp(-i s P U P) does, a loss without matching noise that cooled a
    trapped 3D ensemble by 1.6% at gamma = 0.05, dt = 0.005 (ISSUES P6-3); one
    more FFT pair per step. Real time, positive substeps (STRANG) and no rotation
    only; keep_norm does not apply. With ``spectrum="bose"`` the noise is coloured in
    time (:class:`dipgpe.thermal_noise.BoseNoise` on the projected modes, one increment per
    step); it keeps a state per sample, so the batch shape of psi must not change. With a
    damping profile (Bath.profile, mobility gamma p(k^2/2)) the kinetic step applies gamma p(k^2/2)
    exactly in k-space with noise variance scaled by p, while the local step applies gamma min(p)
    exponentially and the remainder gamma_x(k) = gamma (p - min p) by a second-order exponential
    midpoint step (ETD2). When the bath has a cutoff, :meth:`evolve` projects the field onto the
    cutoff subspace at the end of the call so chunked calls keep the second-order projection-loss
    correction intact.

    Loss terms (:class:`dipgpe.terms.ThreeBodyLoss`, real time only, not with keep_norm):
    a local substep of length h = a dt multiplies psi by (1 + 2 h L3 rho^2)^(-1/4), which is
    exact for the loss alone (d rho/dt = -L3 rho^3), and evaluates U at the loss midpoint
    rho0 / sqrt(1 + h L3 rho0^2). With a bath, rho in the decay is the damping midpoint,
    which keeps the combined step second order. While L3(t) = 0 the step is unchanged.

    Implementation: local terms with a ``power`` (contact, LHY) are evaluated inside
    the fused local kernel; the other local terms are summed into one array first
    (``static`` ones once, at construction). Kinetic phases are kept as per-axis
    factors built in float64; only a noisy bath stores an N^d array (its noise amplitude).
    """

    def __init__(self, model, dt, scheme=STRANG, *, imaginary=False, keep_norm=False, t0=0.0, bath=None):
        if imaginary and min(scheme.a + scheme.b) < 0:
            raise ValueError(f"{scheme.name} has negative substeps; use STRANG in imaginary time")
        self.model = model
        self.dt = float(dt)
        self.scheme = scheme
        self.imaginary = imaginary
        self.keep_norm = keep_norm
        self.bath = bath
        self.t = float(t0)
        self.tau = -1j * self.dt if imaginary else complex(self.dt)
        grid = model.grid
        self.omega = model.rotation
        self._extra = self._sqrt_p = self._p = None  # scale-dependent damping beyond its minimum (k-space)
        self._scat_k = self._scat_noise = None       # energy-damping (scattering) kernel and noise amplitude
        self._gamma_u = bath.gamma if bath is not None else 0.0     # the part applied in the split step
        if bath is not None:
            if imaginary or keep_norm:
                raise ValueError("a bath needs real time without keep_norm")
            if min(scheme.a + scheme.b) < 0:
                raise ValueError(f"{scheme.name} has negative substeps; use STRANG with a bath")
            if self.omega:
                raise NotImplementedError("a bath in the rotating frame is not implemented")
            if bath.scattering > 0 and bath.spectrum != "classical":
                raise NotImplementedError("energy damping (scattering) is only implemented for spectrum='classical'")
            if bath.profile is not None:
                p = bath.mobility(model.grid)
                inside = bath.mask(model.grid) > 0
                p_u = float(p[inside].min())
                self._gamma_u = bath.gamma * p_u
                extra = bath.gamma * (p - p_u) * inside
                self._sqrt_p = torch.sqrt(p).to(model.grid.real_dtype)
                if bool((extra > 0).any()):
                    self._p = p
                    self._extra = extra.to(model.grid.real_dtype)
            self.tau = self.tau * (1 - 1j * self._gamma_u)
        self._losses = tuple(getattr(model, "loss_terms", ()))
        if self._losses and (imaginary or keep_norm):
            raise ValueError("three-body loss needs real time without keep_norm")
        unsupported = [type(t).__name__ for t in model.terms if not hasattr(t, "local") and not hasattr(t, "omega")]
        if unsupported:
            raise NotImplementedError(f"SplitStep cannot apply {', '.join(unsupported)} (ground_state only)")
        nonlinear = any(getattr(term, "nonlinear", True) for term in model.terms)
        limit = max_stable_dt(model, scheme, safety=0.9)
        if not imaginary and nonlinear and self.dt > limit:
            warnings.warn(f"dt = {self.dt:.3g} exceeds the split-step stability limit "
                          f"~{limit:.3g} for this grid; long nonlinear runs will blow up "
                          f"(use max_stable_dt)", RuntimeWarning, stacklevel=2)
        offsets = [0.0]
        for b in scheme.b:
            offsets.append(offsets[-1] + b)
        self._offsets = offsets  # kinetic time reached before local substep j, in units of dt

        # Local terms: pointwise powers go into the fused kernel; the others form one array U.
        self._powers = tuple(t for t in model.local_terms if hasattr(t, "power"))
        arrays = [t for t in model.local_terms if not hasattr(t, "power")]
        self._dynamic = tuple(t for t in arrays if not getattr(t, "static", False))
        self._needs_density = any(getattr(t, "nonlinear", True) for t in self._dynamic)
        fixed = None
        for term in arrays:
            if getattr(term, "static", False):
                u = term.local(None, 0.0)
                fixed = u if fixed is None else fixed + u
        if self.omega:
            centrifugal = (-0.5 * self.omega ** 2 * (grid.x64[0] ** 2 + grid.x64[1] ** 2)).to(grid.real_dtype)
            fixed = centrifugal if fixed is None else fixed + centrifugal
        self._fixed = fixed
        self._has_local = bool(model.local_terms) or bool(self.omega) or bool(self._losses)

        b_set = set(scheme.b)
        self._noisy = False
        self._outside = None          # 1 - P in k-space, when the bath projects
        self._midpoint = bath is not None and self._gamma_u > 0 and any(
            getattr(term, "nonlinear", True) for term in model.local_terms)
        if bath is not None:
            mask = bath.mask(grid)
            self._mask = mask if bath.cutoff is not None else None
            self._rng = None
            k_scale = 0.5 if bath.scattering > 0 else 1.0     # K(b/2) S(b) K(b/2) when scattering is active
            if self._extra is not None:
                self._kinetic = {b: (self._profile_factor(b * k_scale),) for b in b_set}
                self._q = {b: 1.0 for b in b_set}
            else:
                self._kinetic = {b: self._axis_factors(b * k_scale) for b in b_set}
                self._q = {b: self._mu_factor(b * k_scale) for b in b_set}
            if bath.gamma * bath.temperature > 0:
                self._noisy = True
                self._noise = {b: self._noise_amplitude(b * k_scale, mask) for b in b_set}
                self._rng = torch.Generator(device=grid.device).manual_seed(bath.seed)
                self._colored = None
                if bath.spectrum == "bose":
                    if len(scheme.b) != 1:
                        raise ValueError("the coloured bath needs one kinetic substep per step (STRANG)")
                    self._index = torch.nonzero(mask.reshape(-1) > 0).reshape(-1)
            if bath.scattering > 0:
                M_k = bath.scattering_k(grid)
                self._scat_k = M_k.to(grid.real_dtype)
                if bath.temperature > 0:
                    self._scat_noise = {
                        b: torch.sqrt((2.0 * bath.temperature * b * self.dt / grid.dV) * M_k).to(grid.real_dtype)
                        for b in b_set
                    }
                    if self._rng is None:
                        self._rng = torch.Generator(device=grid.device).manual_seed(bath.seed)
            if bath.cutoff is not None and bool((mask == 0).any()):
                self._outside = 1 - mask
        elif self.omega:
            self._rot_x = {b: self._rotation_factor_x(b / 2) for b in b_set}
            self._rot_yz = {b: self._rotation_factors_yz(b) for b in b_set}
        else:
            self._kinetic = {b: self._axis_factors(b) for b in b_set}

    def _axis_factors(self, c):
        """exp(-i c tau k_i^2 / 2) for each axis, built in float64 so phases stay accurate."""
        grid = self.model.grid
        return tuple(torch.exp((-0.5j * c * self.tau) * ki * ki).to(grid.dtype) for ki in grid.k64)

    def _profile_factor(self, c):
        """exp(-i c dt (1 - i gamma p(k^2/2)) (k^2/2 - mu)), built in float64."""
        grid = self.model.grid
        eps = 0.5 * sum(ki * ki for ki in grid.k64) - self.bath.mu
        return torch.exp((-c * self.dt) * (self.bath.gamma * self._p + 1j) * eps).to(grid.dtype)

    def _mu_factor(self, c):
        """exp(i c tau mu): the bath's chemical potential in the kinetic step (1 without one)."""
        mu = self.bath.mu if self.bath is not None else 0.0
        return cmath.exp(1j * c * self.tau * mu) if mu else 1.0

    def _noise_amplitude(self, b, mask):
        """Noise amplitude K(b/2) P sigma per mode, stored whole: a step that needs it reads it
        once, and K(b) stays a single factor (see dipgpe.kernels)."""
        if self._extra is not None:
            amp = self._profile_factor(b / 2) * mask * self.bath.noise_scale(self.model.grid, b * self.dt)
        else:
            half = None
            for f in self._axis_factors(b / 2):
                half = f if half is None else half * f
            amp = half * self._mu_factor(b / 2) * mask * self.bath.noise_scale(self.model.grid, b * self.dt)
        return amp if self._sqrt_p is None else amp * self._sqrt_p

    def set_bath_mu(self, mu):
        """Move the bath's chemical potential, e.g. to follow a ramp at fixed density
        (benchmarks/tube_ramp.py). Rebuilds the factors that contain mu and keeps the noise
        generator and its state."""
        if self.bath is None:
            raise ValueError("set_bath_mu needs a bath")
        self.bath = replace(self.bath, mu=float(mu))
        k_scale = 0.5 if self._scat_k is not None else 1.0
        if self._extra is not None:
            self._kinetic = {b: (self._profile_factor(b * k_scale),) for b in self._kinetic}
        else:
            self._q = {b: self._mu_factor(b * k_scale) for b in self._q}
        if self._noisy:
            mask = self.bath.mask(self.model.grid)
            self._noise = {b: self._noise_amplitude(b * k_scale, mask) for b in self._noise}

    def _rotation_factor_x(self, c):
        """exp(-i c tau (k_x + Omega y)^2 / 2) in (k_x, y) space; constant along z."""
        grid = self.model.grid
        phase = 0.5 * (grid.k64[0] + self.omega * grid.x64[1]) ** 2
        return torch.exp((-1j * c * self.tau) * phase).to(grid.dtype)

    def _rotation_factors_yz(self, c):
        """exp(-i c tau [(k_y - Omega x)^2 + k_z^2] / 2) in (x, k_y, k_z) space, as an
        (x, k_y) factor and, in 3D, a k_z factor."""
        grid = self.model.grid
        phase = 0.5 * (grid.k64[1] - self.omega * grid.x64[0]) ** 2
        factors = (torch.exp((-1j * c * self.tau) * phase).to(grid.dtype),)
        if grid.ndim == 3:
            factors += (self._axis_factors(c)[2],)
        return factors

    def _array(self, rho, t):
        """Sum of the local terms without a ``power`` (plus the centrifugal part), or None."""
        U = self._fixed
        for term in self._dynamic:
            u = term.local(rho, t)
            U = u if U is None else U + u
        return U

    def _coefficients(self, t):
        return tuple((term.power, term.at(t)) for term in self._powers)

    def _loss_rate(self, t):
        return sum(term.at(t) for term in self._losses) if self._losses else 0.0

    @staticmethod
    def _decay(rho, h, L3, power=0.25):
        """(1 + 2 h L3 rho^2)^(-1/4), the amplitude factor of the loss alone over h; power 1/2 with
        h/2 gives the density factor at the midpoint. Through log1p: 1 + x rounds x ~ 1e-3 to
        ~1e-4 relative in single precision, which biased the decay of a uniform state by 4e-5."""
        return torch.exp(-power * torch.log1p((2 * h * L3) * rho * rho))

    def _local(self, psi, a, t, c=None):
        """Local substep of weight a; c (imaginary time) rescales psi first."""
        if a == 0.0 or not self._has_local:
            return psi if c is None else psi * c
        if self.bath is not None:
            return self._local_bath(psi, a, t)
        L3 = self._loss_rate(t)
        if L3:
            return self._local_loss(psi, a, t, L3)
        if not self.model.local_terms and not self.omega:
            return psi
        rho = None
        if self._needs_density:
            rho = kernels.density(psi)
            if c is not None:
                rho.mul_(c * c)
        return kernels.local_phase(psi, self._array(rho, t), self._coefficients(t), a * self.tau, c)

    def _local_loss(self, psi, a, t, L3):
        """Real-time local substep with three-body loss and no bath (see the class docstring)."""
        h = a * self.dt
        rho0 = kernels.density(psi)
        rho = rho0 * self._decay(rho0, 0.5 * h, L3, 0.5)                # loss midpoint
        powers = self._coefficients(t)
        U = self._array(rho, t)
        if powers or U is not None:
            psi = kernels.apply_potential(psi, kernels.bath_potential(rho, U, powers), a * self.tau)
        return psi * self._decay(rho0, h, L3)

    def _local_bath(self, psi, a, t):
        if self._extra is not None:
            return self._local_bath_profile(psi, a, t)
        s = a * self.tau
        powers = self._coefficients(t)
        L3 = self._loss_rate(t)
        if self._needs_density or powers or L3:
            rho0 = rho = kernels.density(psi)
            if self._midpoint:
                # Damping changes the density during the substep (d rho/ds = -2 gamma U rho):
                # evaluate U at the density halfway through it (midpoint rule, second order).
                rho = kernels.bath_potential(rho, self._array(rho, t), powers, m=-a * self.dt * self._gamma_u)
            if L3:
                damped = rho                                          # the decay uses the damping midpoint
                rho = rho * self._decay(rho0, 0.5 * a * self.dt, L3, 0.5)
            U = kernels.bath_potential(rho, self._array(rho, t), powers)
        else:
            U = self._array(None, t)
        if U is None:                                                 # only a loss term, switched off
            out = psi
        elif self._outside is None:
            out = kernels.apply_potential(psi, U, s)
        else:
            # The next kinetic step projects: P exp(-i s U) psi = exp(-i s P U P) psi
            # - (s^2/2) P U (1 - P) U psi + O(s^3) for psi in P; add the second-order loss back.
            grid = self.model.grid
            w = grid.ifft(grid.fft(U * psi) * self._outside)
            out = kernels.apply_potential(psi, U, s, w, 0.5 * s * s)
        return out if not L3 else out * self._decay(damped, a * self.dt, L3)

    def _local_bath_profile(self, psi, a, t):
        """Second-order ETD2-midpoint local substep for a non-uniform damping profile:
        d psi/dt = -(i + gamma_u) U(rho) psi - gamma_x(k) P[U(rho) psi] - (L3/2) rho^2 psi."""
        grid = self.model.grid
        h, s = a * self.dt, a * self.tau
        powers = self._coefficients(t)
        L3 = self._loss_rate(t)
        rho0 = kernels.density(psi) if (self._needs_density or powers or L3) else None
        U0 = kernels.bath_potential(rho0, self._array(rho0, t), powers) if rho0 is not None else self._array(None, t)
        if U0 is None:
            return psi
        half_exp = kernels.apply_potential(psi, U0, 0.5 * s)
        y1 = half_exp - (0.5 * h) * grid.ifft(grid.fft(U0 * psi) * self._extra)
        if L3:
            damped = kernels.density(y1)
            y1 = y1 * self._decay(rho0, 0.5 * h, L3, 0.25)
        if self._needs_density or powers:
            rho_m = kernels.density(y1)
            U = kernels.bath_potential(rho_m, self._array(rho_m, t), powers)
        else:
            U = U0
        if self._outside is None:
            out = kernels.apply_potential(psi, U, s)
        else:
            w = grid.ifft(grid.fft(U * psi) * self._outside)
            out = kernels.apply_potential(psi, U, s, w, 0.5 * s * s)
        extra = grid.ifft(grid.fft(U * y1) * self._extra)
        out = out - h * kernels.apply_potential(extra, U, 0.5 * s)
        return out if not L3 else out * self._decay(damped, h, L3)

    def _bath_kinetic_once(self, psi, b):
        grid = self.model.grid
        psi_k = grid.fft(psi)
        G = z = None
        if self._noisy:
            G = self._noise[b]
            z = self._increment(psi_k, b)
        return grid.ifft(kernels.bath_kinetic(psi_k, self._kinetic[b], self._q[b], self._mask, G, z))

    def _scattering_potential(self, psi, t):
        """Energy-damping potential V_eps = -M * [-2 Im(psi* P[L psi])]."""
        grid = self.model.grid
        Lpsi = grid.ifft(0.5 * grid.k2 * grid.fft(psi))
        if self.model.local_terms:
            rho = kernels.density(psi) if (self._needs_density or self._powers) else None
            U = kernels.bath_potential(rho, self._array(rho, t), self._coefficients(t)) if rho is not None else self._array(None, t)
            if U is not None:
                Lpsi = Lpsi + U * psi
        if self._outside is not None:
            Lpsi = grid.ifft(grid.fft(Lpsi) * self._mask)
        div_j = -2.0 * (psi.real * Lpsi.imag - psi.imag * Lpsi.real)
        return -torch.fft.irfftn(torch.fft.rfftn(div_j, dim=grid.dims) * self._scat_k,
                                 s=grid.shape, dim=grid.dims)

    def _apply_scattering_phase(self, psi, phi):
        """Unitary Stratonovich step exp(-i P phi P) psi for a real potential increment phi.

        Without a cutoff, exp(-i phi) psi is exact. With a cutoff, the implicit midpoint
        (I + i/2 P phi P) y = (I - i/2 P phi P) psi is strictly norm-conserving on P and
        reproduces the projected Stratonovich-to-Ito drift -1/2 P[phi P(phi psi)] exactly.
        """
        if self._outside is None:
            return psi * torch.exp((-1j) * phi)
        grid = self.model.grid
        mask = self._mask
        tol = 1e-12 if grid.dtype == torch.complex128 else 1e-6
        scale = float(psi.abs().max())
        if scale == 0.0:
            return psi
        y = psi
        for _ in range(16):
            prod = phi * (0.5 * (psi + y))
            y_next = psi - 1j * grid.ifft(grid.fft(prod) * mask)
            if float((y_next - y).abs().max()) <= tol * scale:
                return y_next
            y = y_next
        return y

    def _scattering_step(self, psi, b, t):
        """Full-SPGPE number-conserving energy-damping substep of duration h = b dt."""
        grid = self.model.grid
        h = b * self.dt
        if self._scat_noise is not None:
            xi = torch.randn(psi.shape, dtype=grid.real_dtype, device=grid.device, generator=self._rng)
            dU = torch.fft.irfftn(torch.fft.rfftn(xi, dim=grid.dims) * self._scat_noise[b],
                                  s=grid.shape, dim=grid.dims)
        else:
            dU = 0.0
        V0 = self._scattering_potential(psi, t)
        psi_mid = self._apply_scattering_phase(psi, 0.5 * (V0 * h + dU))
        V_mid = self._scattering_potential(psi_mid, t)
        return self._apply_scattering_phase(psi, V_mid * h + dU)

    def _kinetic_step(self, psi, b, t=0.0):
        grid = self.model.grid
        if self.bath is not None:
            if self._scat_k is None:
                return self._bath_kinetic_once(psi, b)
            psi = self._bath_kinetic_once(psi, b)
            psi = self._scattering_step(psi, b, t)
            return self._bath_kinetic_once(psi, b)
        if not self.omega:
            return grid.ifft(kernels.multiply(grid.fft(psi), *self._kinetic[b]))
        # Symmetric split X(b/2) YZ(b) X(b/2) of the rotating-frame kinetic step.
        x_dim, yz_dims = grid.dims[0], grid.dims[1:]
        psi = torch.fft.ifft(kernels.multiply(torch.fft.fft(psi, dim=x_dim), self._rot_x[b]), dim=x_dim)
        psi = torch.fft.ifftn(kernels.multiply(torch.fft.fftn(psi, dim=yz_dims), *self._rot_yz[b]), dim=yz_dims)
        return torch.fft.ifft(kernels.multiply(torch.fft.fft(psi, dim=x_dim), self._rot_x[b]), dim=x_dim)

    def _increment(self, psi_k, b):
        """Noise per mode for one kinetic substep: complex standard normal (classical bath), or the
        coloured Bose increments on the projected modes and zero elsewhere."""
        grid = self.model.grid
        if self.bath.spectrum != "bose":
            return torch.randn(psi_k.shape, dtype=grid.dtype, device=grid.device, generator=self._rng)
        batch = tuple(psi_k.shape[: psi_k.dim() - grid.ndim])
        if self._colored is None:
            self._colored = BoseNoise(batch + (len(self._index),), self.bath.temperature, b * self.dt,
                                      device=grid.device, dtype=grid.dtype, generator=self._rng)
        elif self._colored.shape[:-1] != batch:
            raise ValueError("the coloured bath keeps a state per sample: the batch shape of psi changed")
        z = torch.zeros(psi_k.shape, dtype=grid.dtype, device=grid.device)
        z.view(batch + (-1,))[..., self._index] = self._colored.increment()
        return z

    def _factors(self, psi, target):
        """sqrt(target / N) per leading entry, shaped to broadcast over the spatial axes."""
        grid = self.model.grid
        scale = torch.sqrt(target / norm(grid, psi)).to(grid.real_dtype)
        return scale.reshape(scale.shape + (1,) * grid.ndim)

    def evolve(self, psi, steps):
        """Return psi advanced by ``steps`` steps of size dt (real time also advances t)."""
        a, b = self.scheme.a, self.scheme.b
        if steps <= 0:
            return psi
        if self.imaginary:
            # Renormalize before every local substep, so the nonlinear terms
            # always see the target amplitude. Renormalizing only once per step
            # leaves a first-order bias of relative size ~ mu * dt in the fixed
            # point (measured: 1.3% virial residual at mu*dt = 0.04). The factor
            # is applied inside the local kernel.
            target = norm(self.model.grid, psi)
            for _ in range(steps):
                psi = self._local(psi, a[0], self.t)
                for j, bj in enumerate(b):
                    psi = self._kinetic_step(psi, bj)
                    psi = self._local(psi, a[j + 1], self.t, c=self._factors(psi, target))
                psi = psi * self._factors(psi, target)
            return psi
        target = norm(self.model.grid, psi) if self.keep_norm else None
        dt, offsets, last = self.dt, self._offsets, len(b) - 1
        psi = self._local(psi, a[0], self.t)
        for s in range(steps):
            t_step = self.t + s * dt
            for j, bj in enumerate(b):
                coeff = a[j + 1] + (a[0] if j == last and s < steps - 1 else 0.0)
                t_mid = t_step + (offsets[j] + 0.5 * bj) * dt
                psi = self._local(self._kinetic_step(psi, bj, t_mid), coeff, t_step + offsets[j + 1] * dt)
        if self._outside is not None:
            grid = self.model.grid
            psi = grid.ifft(grid.fft(psi) * self._mask)
        self.t += steps * dt
        return psi if target is None else psi * self._factors(psi, target)
