"""Double sound in the 164Dy tube supersolid (n = 2500/um, omega_perp = 2 pi x 150 Hz).

Step 1 (``static``): generalized elastic parameters and the hydrodynamic speeds
of sound from ground states, following Platt, Baillie & Blakie,
arXiv:2403.19151 (equations quoted verbatim from the paper):
  alpha_rhorho = (d^2 E / d rho^2)_a                                  (8)
  alpha_uu     = a^2 (d^2 E / d a^2)_rho                              (10)
  alpha_rhou   = a (d^2 E / d rho d a)                                (11)
  m c_pm^2 = (a_D +- sqrt(a_D^2 - 4 b_D)) / 2                         (18)
  a_D = rho alpha_rhorho - 2 alpha_rhou + alpha_uu / rho_n            (19)
  b_D = (rho_s / rho_n) (alpha_rhorho alpha_uu - alpha_rhou^2)        (20)
with E(rho, a) the energy per unit length of the ground state with mean line
density rho in a unit cell of length a, the equilibrium a minimizing E at fixed
rho, rho_s = f_s rho and rho_n = rho - rho_s. (The same equations follow from the
linearized two-fluid hydrodynamics derived independently here.) The paper finds
these within ~1% of Bogoliubov speeds for this system.

The superfluid fraction is computed two ways: from a phase twist,
E(q) - E(0) = rho_s q^2 a / 2 per cell with dipgpe.Twist (exact for the GPE), and
from Leggett's upper and lower bounds (paper's Eqs. 6-7), whose mean the
literature uses. For the uniform superfluid (a_s > a_rot* = 92.32 a0) there is
one branch with m c^2 = rho alpha_rhorho. Also reported: the speed from the
compressibility with the lattice relaxed, m c_k^2 = rho (alpha_rhorho -
alpha_rhou^2 / alpha_uu) (Blakie et al., arXiv:2306.04794, Eqs. 16-18).

Step 2 (``ripples``): real-time ripples. The one-cell ground state at the
equilibrium lattice constant is tiled over M cells, given a weak localized phase
kick at z = 0 and evolved (Strang, real time). Recorded every ``--every`` time
units, each averaged over exactly one cell (which removes the lattice
modulation): line density n(z, t), line current j(z, t), and the lattice
displacement u(z, t) = -arg A(z, t) / G from the demodulated density
A = <n(z) exp(-i G z)>_cell, G = 2 pi / a0. Analysis: the two hydrodynamic
branches have density-to-strain ratios r_pm = -(rho_n c^2 - rho_s alpha_rhou) /
(c^2 - rho_s alpha_rhorho) (from the linearized equations, rho = n), so
(dn, du/dz) splits pointwise into eps_+ and eps_-, each of which should travel
as its own front; front speeds come from the centroids of |eps_pm| on each
side, and frequencies from a two-frequency matrix-pencil fit of each Fourier
component dn_q(t).

Units: oscillator units (l = 0.641 um, 1 / omega_perp); speeds also in mm/s.

Usage:
  uv run python benchmarks/tube_double_sound.py static [--dx 0.25] [--a-list 91.5,92.0,...]
  uv run python benchmarks/tube_double_sound.py ripples --a-s 92.0 [--cells 128 --time 120 --width 6]
"""

import argparse
import json
import math
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "benchmarks"))
import dipgpe  # noqa: E402
from tube_supersolid import UNITS, tube_model  # noqa: E402

from tube_cell import L_PERP, N_PER_UM, RHO, Cell  # noqa: E402,F401  (shared tube cell)

A_ROT = 92.32
SPEED_MM_S = UNITS.length * 2 * math.pi * 150 * 1e3   # l * omega_perp in mm/s


def contrast(psi):
    line = (psi.abs() ** 2).sum((0, 1))
    return float((line.max() - line.min()) / (line.max() + line.min()))


def leggett_bounds(grid, psi, rho, a):
    """Upper and lower bounds on f_s (Platt et al. Eqs. 6-7)."""
    dA, dz = grid.dx[0] * grid.dx[1], grid.dx[2]
    dens = (psi.abs() ** 2).to(torch.float64)
    line = dens.sum((0, 1)) * dA
    upper = a / (rho * float((dz / line).sum()))
    lower = a / rho * float((dA / ((dz / dens.clamp_min(1e-300)).sum(2))).sum())
    return upper, lower


def equilibrium_cell(cell, rho, guess, step=0.2, tol=1e-3):
    """Lattice constant minimizing E(rho, a) (parabola through bracketing points)."""
    E = {}
    def f(a):
        if a not in E:
            E[a] = cell.solve(rho, a)[0]
        return E[a]
    a = guess
    while step > tol:
        lo, mid, hi = a - step, a, a + step
        f_lo, f_mid, f_hi = f(lo), f(mid), f(hi)
        if f_mid > min(f_lo, f_hi):          # minimum outside: move towards it
            a = lo if f_lo < f_hi else hi
            continue
        denom = f_lo - 2 * f_mid + f_hi
        a = mid + 0.5 * step * (f_lo - f_hi) / denom if denom > 0 else mid
        step /= 4
    return a


def static_point(a_s, dx, delta, guess):
    N_z = int(round(guess / dx))
    cell = Cell(a_s, dx, N_z)
    t0 = time.time()
    E_mid, grid, psi = cell.solve(RHO, guess)
    C = contrast(psi)
    out = {"a_s": a_s, "dx": dx, "N_z": N_z, "delta": delta}
    if C < 0.01:                             # uniform superfluid: one branch
        h = delta * RHO
        E_p, E_m = cell.solve(RHO + h, guess)[0], cell.solve(RHO - h, guess)[0]
        a_rr = (E_p - 2 * E_mid + E_m) / h ** 2
        c = math.sqrt(RHO * a_rr)
        out.update(phase="superfluid", contrast=C, alpha_rhorho=a_rr, f_s=1.0, c=c, c_mm_s=c * SPEED_MM_S)
    else:
        a0 = equilibrium_cell(cell, RHO, guess)
        E0, grid, psi = cell.solve(RHO, a0)
        C = contrast(psi)
        upper, lower = leggett_bounds(grid, psi, RHO, a0)
        psi0 = cell.psi
        # E(q) - E(0) = rho_s q^2 / 2 + O(q^4) (weak links: 1 - cos(q a)); Richardson in q^2.
        f_q = {q: (cell.solve(RHO, a0, q=q)[0] - E0) / (0.5 * RHO * q * q) for q in (0.03, 0.06)}
        f_twist = (4 * f_q[0.03] - f_q[0.06]) / 3
        h, k = delta * RHO, delta * a0
        Eg, C_min = {}, C
        for i in (-1, 0, 1):
            for j in (-1, 0, 1):
                cell.psi = psi0
                if (i, j) == (0, 0):
                    Eg[i, j] = E0
                    continue
                Eg[i, j], _, psi_ij = cell.solve(RHO + i * h, a0 + j * k)
                C_min = min(C_min, contrast(psi_ij))
        a_rr = (Eg[1, 0] - 2 * E0 + Eg[-1, 0]) / h ** 2
        a_uu = a0 ** 2 * (Eg[0, 1] - 2 * E0 + Eg[0, -1]) / k ** 2
        a_ru = a0 * (Eg[1, 1] - Eg[1, -1] - Eg[-1, 1] + Eg[-1, -1]) / (4 * h * k)
        f_s = f_twist
        rho_s, rho_n = f_s * RHO, (1 - f_s) * RHO
        aD = RHO * a_rr - 2 * a_ru + a_uu / rho_n
        bD = rho_s / rho_n * (a_rr * a_uu - a_ru ** 2)
        disc = aD * aD - 4 * bD
        c_plus, c_minus = math.sqrt(0.5 * (aD + math.sqrt(disc))), math.sqrt(0.5 * (aD - math.sqrt(disc)))
        c_k = math.sqrt(RHO * (a_rr - a_ru ** 2 / a_uu))
        out.update(phase="supersolid", contrast=C, a0=a0, a0_um=UNITS.microns(a0), f_s_twist=f_twist,
                   f_s_q=f_q, f_s_upper=upper, f_s_lower=lower, contrast_min_stencil=C_min, alpha_rhorho=a_rr, alpha_uu=a_uu, alpha_rhou=a_ru,
                   c_plus=c_plus, c_minus=c_minus, c_k=c_k, c_plus_mm_s=c_plus * SPEED_MM_S,
                   c_minus_mm_s=c_minus * SPEED_MM_S, c_k_mm_s=c_k * SPEED_MM_S)
    out["seconds"] = time.time() - t0
    return out


def cell_average(f, n_cell):
    """Moving average over exactly one cell (n_cell points), periodic, centred."""
    k = torch.ones(n_cell, dtype=f.dtype, device=f.device) / n_cell
    ext = torch.cat([f[..., -(n_cell // 2):], f, f[..., :n_cell - 1 - n_cell // 2]], dim=-1)
    return torch.nn.functional.conv1d(ext.reshape(1, 1, -1), k.reshape(1, 1, -1)).reshape(f.shape)


def observables(grid, psi, n_cell, G, z):
    dA = grid.dx[0] * grid.dx[1]
    line = (psi.abs() ** 2).sum((0, 1)) * dA
    dpsi = grid.ifft(1j * grid.k[2] * grid.fft(psi))
    current = (psi.conj() * dpsi).imag.sum((0, 1)) * dA
    demod = cell_average((line * torch.exp(-1j * G * z)).to(torch.complex128), n_cell)
    return cell_average(line, n_cell), cell_average(current, n_cell), demod


def ripples(args, run):
    static = json.loads(static_file(args.static).read_text())
    row = min(static["rows"], key=lambda r: abs(r["a_s"] - args.a_s))
    if abs(row["a_s"] - args.a_s) > 1e-9:
        raise SystemExit(f"a_s = {args.a_s} not in {args.static}")
    dx = row["dx"]
    a0 = row.get("a0", args.guess)
    N_z = int(round(args.guess / dx))
    cell = Cell(args.a_s, dx, N_z)
    E0, g1, psi1 = cell.solve(RHO, a0)
    M = args.cells
    grid = dipgpe.Grid((cell.Np, cell.Np, N_z * M), (L_PERP, L_PERP, a0 * M), dtype=torch.complex128, device="cuda")
    model = tube_model(grid, args.a_s)
    ground = psi1.repeat(1, 1, M)
    z = grid.x64[2].reshape(-1)
    G = 2 * math.pi / a0
    sigma = args.width * a0
    psi = ground * torch.exp(1j * args.kick * torch.exp(-z * z / (2 * sigma * sigma))).to(grid.dtype)
    dt = args.dt or 0.5 * dipgpe.max_stable_dt(grid)
    stepper = dipgpe.SplitStep(model, dt)
    every = max(1, round(args.every / dt))
    n0, j0, A0 = observables(grid, ground, N_z, G, z)
    frames = {"t": [], "n": [], "j": [], "u": []}
    t0 = time.time()
    steps = round(args.time / dt)
    for s_ in range(0, steps + 1, every):
        if s_:
            psi = stepper.evolve(psi, every)
        n_, j_, A_ = observables(grid, psi, N_z, G, z)
        frames["t"].append(s_ * dt)
        frames["n"].append((n_ - n0).cpu())
        frames["j"].append(j_.cpu())
        frames["u"].append((-torch.angle(A_ / A0) / G).cpu() if row["phase"] == "supersolid"
                           else torch.zeros_like(n_).cpu())
    torch.cuda.synchronize()
    wall = time.time() - t0
    out = {"a_s": args.a_s, "phase": row["phase"], "a0": a0, "cells": M, "dx": dx, "dt": dt,
           "kick": args.kick, "width": args.width, "wall_s": wall, "z": z.cpu().tolist(),
           "t": frames["t"], "static": row,
           "norm_drift": float(dipgpe.norm(grid, psi) / dipgpe.norm(grid, ground) - 1)}
    for key in ("n", "j", "u"):
        out[key] = torch.stack(frames[key]).tolist()
    print(f"a_s = {args.a_s}: {M} cells of {a0:.4f} l, grid {tuple(grid.shape)}, dt = {dt:.4g}, "
          f"{steps} steps in {wall:.0f} s", flush=True)
    out["analysis"], _ = analyse_ripples(out)
    output = run.save_json("ripples.json", out, also=args.output, large=True, indent=None)
    run.result(**{b: {k: v for k, v in out["analysis"][b].items() if k not in ("predicted",)}
                  for b in out["analysis"] if b != "spectral"})
    print(f"wrote {output}", flush=True)


def matrix_pencil(x, dt, modes):
    """Angular frequencies of a real signal modelled as a sum of ``modes`` cosines."""
    import numpy as np
    x = np.asarray(x, dtype=float)
    Lp = len(x) // 2
    Y = np.array([x[i:i + Lp + 1] for i in range(len(x) - Lp)])
    _, _, Vh = np.linalg.svd(Y, full_matrices=False)
    V = Vh[:2 * modes].conj().T
    lam = np.linalg.eigvals(np.linalg.pinv(V[:-1]) @ V[1:])
    return sorted(float(abs(np.angle(l_))) / dt for l_ in lam if np.angle(l_) > 1e-9)


def front_speed(t, field, z, side, z_min, t_max=None):
    """Speed of the peak of |field| on one side of the kick (parabolic sub-grid
    refinement), fitted from the time the peak stays beyond z_min up to t_max
    (before the pulses meet across the periodic boundary)."""
    import numpy as np
    dz = z[1] - z[0]
    pos = []
    for f in np.abs(field):
        g = np.where(side * z > 0, f, 0.0)
        i = int(np.argmax(g))
        if 0 < i < len(g) - 1 and g[i - 1] + g[i + 1] - 2 * g[i] < 0:
            i = i + 0.5 * (g[i - 1] - g[i + 1]) / (g[i - 1] + g[i + 1] - 2 * g[i])
        pos.append(z[0] + i * dz)
    t, pos = np.asarray(t), np.asarray(pos)
    beyond = side * pos > z_min
    first = len(beyond) - int(np.argmin(beyond[::-1])) if not beyond.all() else 0
    sel = np.zeros_like(beyond)
    sel[first:] = True                       # from the time the peak stays beyond z_min
    if t_max is not None:
        sel &= t <= t_max
    if sel.sum() < 4:
        return float("nan"), pos
    return float(np.polyfit(t[sel], pos[sel], 1)[0]) * side, pos


def analyse_ripples(out, q_fit=0.15):
    """Spectral and real-space analysis of a ripple run.

    Spectral: for each Fourier component q (up to ``q_fit``) the two branch
    frequencies (matrix pencil on dn_q) and, by least squares with those
    frequencies, each branch's ratio dn_q / (i q u_q), extrapolated to q -> 0. Real space: the fields are
    low-pass filtered (q <= 4 / kick width), split into the two branches with the
    hydrodynamic ratios r_pm (no fitted input), and the peak of each branch is
    tracked beyond 3 kick widths; its speed is compared with the group velocity
    c0 + 3 b q_eff^2 + 5 d q_eff^4 at the packet's rms wavenumber (fit of omega/q
    as c0 + b q^2 + d q^4 over q <= q_fit / 2, using components whose period is at
    most twice the record length)."""
    import numpy as np
    z, t = np.asarray(out["z"]), np.asarray(out["t"])
    n, u = np.asarray(out["n"]), np.asarray(out["u"])
    row = out["static"]
    dz, dt_rec = z[1] - z[0], t[1] - t[0]
    Ltot = len(z) * dz
    sigma = out["width"] * out["a0"]
    supersolid = row["phase"] == "supersolid"
    nk, uk = np.fft.fft(n, axis=1), np.fft.fft(u, axis=1)
    qs_ = 2 * math.pi * np.fft.fftfreq(len(z), dz)
    branches = ("c_minus", "c_plus") if supersolid else ("c",)
    spec = {b: {"q": [], "c": [], "ratio": []} for b in branches}
    for m in range(1, len(z) // 2):
        q = qs_[m]
        if q > q_fit:
            break
        w = matrix_pencil(nk[:, m].real, dt_rec, len(branches))
        if len(w) != len(branches):
            continue
        cols = []
        for wi in w:
            cols += [np.exp(-1j * wi * t), np.exp(1j * wi * t)]
        E = np.stack(cols, 1)
        an = np.linalg.lstsq(E, nk[:, m], rcond=None)[0]
        ae = np.linalg.lstsq(E, 1j * q * uk[:, m], rcond=None)[0] if supersolid else None
        for i, b in enumerate(branches):
            spec[b]["q"].append(q)
            spec[b]["c"].append(w[i] / q)
            spec[b]["ratio"].append(float((an[2 * i] / ae[2 * i]).real) if supersolid else None)
    result = {"spectral": spec}
    T = t[-1] - t[0]
    for b in branches:
        q, c = np.asarray(spec[b]["q"]), np.asarray(spec[b]["c"])
        # Reliable: the record spans at least half a period of the mode; long waves only.
        sel = (T * c * q / (2 * math.pi) >= 0.5) & (q <= q_fit / 2)
        A = np.stack([np.ones(sel.sum()), q[sel] ** 2, q[sel] ** 4], 1)
        c0, bq, dq = np.linalg.lstsq(A, c[sel], rcond=None)[0]
        result[b] = {"predicted": row[b], "spectral_c0": float(c0), "dispersion_b": float(bq),
                     "dispersion_d": float(dq), "fit_q": [float(q[sel].min()), float(q[sel].max()), int(sel.sum())]}
        if supersolid:
            r0 = np.linalg.lstsq(A, np.asarray(spec[b]["ratio"])[sel], rcond=None)[0][0]
            result[b].update(ratio_predicted=None, ratio_spectral=float(r0))
    # Real space: low-pass, split with the hydrodynamic ratios, track peaks.
    keep = np.abs(qs_) <= 4 / sigma
    n_f = np.fft.ifft(nk * keep, axis=1).real
    u_f = np.fft.ifft(uk * keep, axis=1).real
    fields = {}
    if supersolid:
        f_s = row["f_s_twist"]
        rho_s, rho_n = f_s * RHO, (1 - f_s) * RHO
        r = {}
        for b in branches:
            c2 = row[b] ** 2
            r[b] = -(rho_n * c2 - rho_s * row["alpha_rhou"]) / (c2 - rho_s * row["alpha_rhorho"])
            result[b]["ratio_predicted"] = r[b]
        strain = np.fft.ifft(1j * qs_ * uk * keep, axis=1).real
        det = r["c_minus"] - r["c_plus"]
        fields["c_plus"] = (r["c_minus"] * strain - n_f) / det
        fields["c_minus"] = (n_f - r["c_plus"] * strain) / det
    else:
        fields["c"] = n_f
    for b in branches:
        f = fields[b]
        t_max = (Ltot / 2 - 3 * sigma) / row[b]
        right, _ = front_speed(t, f, z, +1, 3 * sigma, t_max)
        left, _ = front_speed(t, f, z, -1, 3 * sigma, t_max)
        spectrum = np.abs(np.fft.fft(f[-1]))[: len(z) // 2] ** 2
        q_eff = float(np.sqrt((spectrum * qs_[: len(z) // 2] ** 2).sum() / spectrum.sum()))
        v_g = (result[b]["spectral_c0"] + 3 * result[b]["dispersion_b"] * q_eff ** 2
               + 5 * result[b]["dispersion_d"] * q_eff ** 4)
        result[b].update(front_right=right, front_left=left, q_eff=q_eff, group_velocity=v_g)
    for b in branches:
        v = result[b]
        extra = (f", ratio dn/eps spectral {v['ratio_spectral']:.1f} vs hydrodynamic {v['ratio_predicted']:.1f}"
                 if supersolid else "")
        print(f"  {b}: hydrodynamic {v['predicted']:.4f}, spectral c(q->0) {v['spectral_c0']:.4f} "
              f"({100 * (v['spectral_c0'] / v['predicted'] - 1):+.2f}%), fronts {v['front_right']:.4f} / "
              f"{v['front_left']:.4f} vs group velocity {v['group_velocity']:.4f} at q_eff {v['q_eff']:.3f}{extra}",
              flush=True)
    return result, fields


def plot(args, run):
    """Figure: interwoven ripples, their split into the two branches, S(q, w), speeds vs a_s."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    figure_run = run
    run = json.loads(ripple_file(args.ripples).read_text())
    static = json.loads(static_file(args.static).read_text())
    _, fields = analyse_ripples(run)
    z, t = np.asarray(run["z"]), np.asarray(run["t"])
    n, u = np.asarray(run["n"]), np.asarray(run["u"])
    row = run["static"]
    zu, tu = UNITS.microns(1.0), 1e3 / (2 * math.pi * 150)          # um per l, ms per 1/omega
    ext = [z[0] * zu, z[-1] * zu, t[0] * tu, t[-1] * tu]
    fig, axes = plt.subplots(2, 3, figsize=(15, 8.5), constrained_layout=True)
    def spacetime(ax, f, title, speeds=()):
        v = np.abs(f).max()
        ax.imshow(f, origin="lower", aspect="auto", extent=ext, cmap="RdBu_r", vmin=-v, vmax=v)
        for c, style in speeds:
            for sgn in (1, -1):
                ax.plot(sgn * c * t * zu, t * tu, style, lw=1)
        ax.set_xlim(ext[0], ext[1]); ax.set_ylim(ext[2], ext[3])
        ax.set_xlabel("z (um)"); ax.set_ylabel("t (ms)"); ax.set_title(title, fontsize=10)
    lines = [(row["c_plus"], "k--"), (row["c_minus"], "k:")] if row["phase"] == "supersolid" else [(row["c"], "k--")]
    spacetime(axes[0, 0], n, "cell-averaged density dn(z, t): interwoven ripples", lines)
    if row["phase"] == "supersolid":
        spacetime(axes[0, 1], u, "lattice displacement u(z, t)", lines)
        spacetime(axes[0, 2], fields["c_plus"], f"branch + (c+ = {row['c_plus_mm_s']:.3f} mm/s, dashed)",
                  [(row["c_plus"], "k--")])
        spacetime(axes[1, 0], fields["c_minus"], f"branch - (c- = {row['c_minus_mm_s']:.3f} mm/s, dotted)",
                  [(row["c_minus"], "k:")])
    dz = z[1] - z[0]
    Ltot = z[-1] - z[0] + dz
    nq = np.fft.rfft(n, axis=1)[:, :40]
    window = np.hanning(len(t))[:, None]
    Sw = np.abs(np.fft.rfft(nq.real * window, axis=0)) ** 2
    q = 2 * math.pi * np.arange(nq.shape[1]) / Ltot
    w = 2 * math.pi * np.fft.rfftfreq(len(t), t[1] - t[0])
    ax = axes[1, 1]
    ax.pcolormesh(q[1:], w, np.log10(Sw[:, 1:] / Sw[:, 1:].max() + 1e-8), cmap="magma", vmin=-5, vmax=0, shading="auto")
    for c, style in lines:
        ax.plot(q, c * q, style.replace("k", "w"), lw=1)
    q_show = min(q[-1], 5 / (run["width"] * run["a0"]))
    ax.set_xlim(0, q_show)
    ax.set_ylim(0, 1.2 * max(c for c, _ in lines) * q_show)
    ax.set_xlabel("q (1/l)"); ax.set_ylabel("omega (omega_perp)"); ax.set_title("S(q, omega) of dn(z, t)", fontsize=10)
    ax = axes[1, 2]
    rows = static["rows"]
    ss = [r for r in rows if r["phase"] == "supersolid"]
    sf = [r for r in rows if r["phase"] == "superfluid"]
    ax.plot([r["a_s"] for r in ss], [r["c_plus_mm_s"] for r in ss], "o-", label="c+ (hydrodynamics)")
    ax.plot([r["a_s"] for r in ss], [r["c_minus_mm_s"] for r in ss], "s-", label="c- (hydrodynamics)")
    ax.plot([r["a_s"] for r in ss], [r["c_k_mm_s"] for r in ss], "--", label="c_k (compressibility)")
    ax.plot([r["a_s"] for r in sf], [r["c_mm_s"] for r in sf], "o-", label="c (superfluid)")
    for path in args.measured or []:
        m = json.loads(ripple_file(path).read_text())
        a, _ = analyse_ripples(m)
        for key, mk in (("c_plus", "k^"), ("c_minus", "kv"), ("c", "k^")):
            if key in a:
                ax.plot([m["a_s"]], [a[key]["spectral_c0"] * SPEED_MM_S], mk, ms=7)
    ax.axvline(A_ROT, color="gray", lw=0.8)
    ax.set_xlabel("a_s (a0)"); ax.set_ylabel("speed (mm/s)")
    ax.set_title("speeds of sound; triangles: measured (spectral, q -> 0)", fontsize=10)
    ax.legend(fontsize=8)
    fig.suptitle(f"164Dy tube, n = 2500/um, a_s = {run['a_s']} a0 ({row['phase']}, f_s = {row.get('f_s_twist', 1.0):.3f})")
    fig.savefig(figure_run.file("double_sound.png"), dpi=90)
    if args.output:
        fig.savefig(args.output, dpi=90)
    print(f"wrote {figure_run.file('double_sound.png')} and {args.output}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("static")
    s.add_argument("--dx", type=float, default=0.25)
    s.add_argument("--delta", type=float, default=0.01, help="relative finite-difference step in rho and a")
    s.add_argument("--a-list", default="91.0,91.5,91.8,92.0,92.1,92.2,92.25,92.4,92.6,93.0")
    s.add_argument("--guess", type=float, default=4.4, help="initial lattice constant (l)")
    s.add_argument("--output", type=Path, default=None, help="extra copy of the result JSON (the run directory always keeps one)")
    r = sub.add_parser("ripples")
    r.add_argument("--a-s", type=float, required=True)
    r.add_argument("--static", default=None, help="static results: path or run id (default: latest static run)")
    r.add_argument("--cells", type=int, default=128)
    r.add_argument("--time", type=float, default=120.0)
    r.add_argument("--dt", type=float, default=None)
    r.add_argument("--every", type=float, default=0.5)
    r.add_argument("--kick", type=float, default=0.05, help="phase kick amplitude (rad)")
    r.add_argument("--width", type=float, default=6.0, help="kick width in cells")
    r.add_argument("--guess", type=float, default=4.4)
    r.add_argument("--output", type=Path, default=None)
    f = sub.add_parser("plot")
    f.add_argument("--ripples", required=True, help="ripple run id or JSON path")
    f.add_argument("--static", default=None, help="static results: path or run id (default: latest static run)")
    f.add_argument("--measured", nargs="*", help="ripple run ids or JSON paths whose speeds are overlaid")
    f.add_argument("--output", type=Path, default=ROOT / "docs" / "figures" / "double_sound.png")
    args = ap.parse_args()
    with dipgpe.runs.Run(f"tube_double_sound_{args.cmd}", vars(args)) as run:
        if args.cmd == "ripples":
            return ripples(args, run)
        if args.cmd == "plot":
            return plot(args, run)
        return static(args, run)


def static_file(ref):
    """Static results: a path or run id, by default the latest static run (or the
    pre-dipgpe.runs file in results/)."""
    if ref:
        return dipgpe.runs.resolve(ref, "static.json")
    latest = dipgpe.runs.latest("tube_double_sound_static")
    return latest / "static.json" if latest else ROOT / "results" / "tube_double_sound_static_dx0.25.json"


def ripple_file(ref):
    return dipgpe.runs.resolve(ref, "ripples.json")


def static(args, run):
    rows = []
    print(f"n = {N_PER_UM:.0f}/um = {RHO:.2f}/l, a_rot* = {A_ROT} a0, speeds in l*omega = {SPEED_MM_S:.4f} mm/s",
          flush=True)
    for a_s in [float(v) for v in args.a_list.split(",")]:
        r = static_point(a_s, args.dx, args.delta, args.guess)
        rows.append(r)
        if r["phase"] == "superfluid":
            print(f"a_s = {a_s:6.2f}: superfluid  c = {r['c']:.4f} ({r['c_mm_s']:.3f} mm/s)  "
                  f"[{r['seconds']:.0f} s]", flush=True)
        else:
            print(f"a_s = {a_s:6.2f}: supersolid  C = {r['contrast']:.3f}  a0 = {r['a0']:.4f} l  "
                  f"f_s = {r['f_s_twist']:.4f} (Leggett {r['f_s_lower']:.4f}-{r['f_s_upper']:.4f})  "
                  f"alpha_rr = {r['alpha_rhorho']:.5f}, alpha_uu = {r['alpha_uu']:.3f}, alpha_ru = {r['alpha_rhou']:.4f}  "
                  f"c+ = {r['c_plus']:.4f}, c- = {r['c_minus']:.4f}, c_k = {r['c_k']:.4f} "
                  f"({r['c_plus_mm_s']:.3f} / {r['c_minus_mm_s']:.3f} / {r['c_k_mm_s']:.3f} mm/s)  "
                  f"[{r['seconds']:.0f} s]", flush=True)
    output = run.save_json("static.json", {"n_per_um": N_PER_UM, "rho": RHO, "speed_unit_mm_s": SPEED_MM_S,
                                           "rows": rows}, also=args.output)
    run.result(**{f"{r['a_s']}": {k: r.get(k) for k in ("phase", "f_s_twist", "c_plus", "c_minus", "c")}
                  for r in rows})
    print(f"wrote {output}")


if __name__ == "__main__":
    main()
