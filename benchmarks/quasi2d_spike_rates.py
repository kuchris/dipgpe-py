"""Thermally activated local collapse of a flattened dipolar condensate (Phase 6 rate benchmark).

Reproduces the SGPE spike-formation times of Linscott & Blakie, arXiv:1409.1766v1
(PRA 90, 053605 (2014)); quotes and the plan in docs/reports/Linscott_Blakie_2014_benchmark_plan.md.
Quasi-2D model in units l_z, hbar omega_z (hbar = m = 1): box L = 80, projector
k < sqrt(10) (5097 plane waves), n0 = 4, contact nu_s / (n0 sqrt(2 pi)) plus
Quasi2DDipolar(nu_d / n0), bath mu = 1, gamma = 0.1. The initial state is the
condensate plus classically occupied Bogoliubov quasiparticles (their Eqs. (17)-(20));
a trajectory has spiked when max |Psi|^2 > 30 (their criterion) and is then
removed from the batch. t_s is the exponential maximum-likelihood mean (the plain
mean when every trajectory spiked), its error from a bootstrap over trajectories,
and ln t_s against hbar omega_z / k_B T is fitted by weighted least squares.
Targets: slopes c = 1.25 +- 0.09 (set 1: nu_s = -0.301, nu_d = 1.404) and
4.1 +- 0.4 (set 2: -0.201, 1.354). The default temperatures are those of their
Fig. 6 (set 2 read from the figure).

Usage:
  python benchmarks/quasi2d_spike_rates.py --set 1
  python benchmarks/quasi2d_spike_rates.py --set 2 --dt 0.005 --T 0.5 0.6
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
import dipgpe  # noqa: E402

SETS = {1: (-0.301, 1.404), 2: (-0.201, 1.354)}
TEMPERATURES = {1: [0.45, 0.4, 0.375, 0.35, 0.325, 0.3, 0.275, 0.25, 0.225, 0.2],
                2: [0.7, 0.65, 0.625, 0.6, 0.575, 0.55, 0.525, 0.5, 0.45, 0.4]}
TARGET = {1: (1.25, 0.09), 2: (4.1, 0.4)}
N0 = 4.0


def build(nu_s, nu_d, N, L, dtype, device="cuda"):
    grid = dipgpe.Grid((N, N), (L, L), dtype=dtype, device=device)
    dd = dipgpe.Quasi2DDipolar(grid, nu_d / N0)
    model = dipgpe.GPE(grid, dipgpe.Contact(nu_s / N0 / math.sqrt(2 * math.pi)), dd)
    return grid, model, dd


def u2d(grid, nu_s, dd):
    """Full in-plane interaction U_2D(k) (contact + dipolar) on the FFT grid, float64."""
    return nu_s / N0 / math.sqrt(2 * math.pi) + dd._kernel([grid.k64[0], grid.k64[1]])


def thermal_bogoliubov(grid, nu_s, dd, T, k_cut, B, seed, occupation=1.0):
    """Linscott & Blakie Eq. (17): sqrt(n0) + sum_k (u_k alpha_k - v_k alpha*_-k) e^{ik.rho} / sqrt(A),
    alpha_k = sqrt(T / 2 eps_k) (u_r + i u_i), over 0 < |k| < k_cut. ``occupation`` scales <|alpha_k|^2>
    (1: classical Bose-Einstein as in the paper; 0: pure condensate), for tests of the initial transient."""
    k2 = (grid.k64[0] ** 2 + grid.k64[1] ** 2).expand(grid.shape)
    e = 0.5 * k2
    U = u2d(grid, nu_s, dd).expand(grid.shape)
    keep = (k2 > 0) & (k2 < k_cut ** 2)
    eps = torch.sqrt(torch.clamp(e * (e + 2 * N0 * U), min=0.0))
    if bool((e * (e + 2 * N0 * U))[keep].min() <= 0):
        raise ValueError("dynamically unstable uniform state")
    safe = torch.where(keep, eps, torch.ones_like(eps))
    u = torch.sqrt(0.5 * ((e + N0 * U) / safe + 1))
    v = torch.sqrt(torch.clamp(0.5 * ((e + N0 * U) / safe - 1), min=0.0)) * torch.sign(U)
    gen = torch.Generator(device="cpu").manual_seed(seed)
    z = torch.complex(torch.randn((B,) + grid.shape, generator=gen, dtype=torch.float64),
                      torch.randn((B,) + grid.shape, generator=gen, dtype=torch.float64)).to(grid.device)
    alpha = torch.where(keep, torch.sqrt(occupation * T / (2 * safe)), torch.zeros_like(safe)) * z
    alpha_minus = torch.roll(torch.flip(alpha, dims=(-2, -1)), shifts=(1, 1), dims=(-2, -1))   # alpha at -k
    a = u * alpha - v * alpha_minus.conj()
    A = grid.length[0] * grid.length[1]
    psi = math.sqrt(N0) + torch.fft.ifftn(a * (grid.size / math.sqrt(A)), dim=grid.dims)
    return psi.to(grid.dtype)


def spike_times(nu_s, nu_d, T, *, n, batch, seed, t_max, dt, gamma, N, L, k_cut, threshold, check, dtype, also=(),
                occupation=1.0, trace=None):
    """Times at which max |Psi|^2 first exceeds ``threshold`` (inf if not by t_max), one per trajectory,
    and (n, len(also)) first-crossing times of the lower levels ``also`` (recorded on the way).
    A list ``trace`` receives, at every check of the first batch, (t, alive, median and 90% quantile of
    max |Psi|^2 over the alive trajectories, mean condensate fraction)."""
    grid, model, dd = build(nu_s, nu_d, N, L, dtype)
    times, also_times = [], []
    for b0 in range(0, n, batch):
        B = min(batch, n - b0)
        s = seed + 1000 * b0
        psi = thermal_bogoliubov(grid, nu_s, dd, T, k_cut, B, s, occupation)
        step = dipgpe.SplitStep(model, dt, bath=dipgpe.Bath(gamma, T, 1.0, cutoff=0.5 * k_cut ** 2, seed=s + 1))
        out = torch.full((B,), math.inf, dtype=torch.float64)
        out_also = torch.full((B, len(also)), math.inf, dtype=torch.float64)
        alive = torch.arange(B)
        every = max(1, round(check / dt))
        steps = 0
        while len(alive) and steps * dt < t_max:
            psi = step.evolve(psi, every)
            steps += every
            peak = (psi.real ** 2 + psi.imag ** 2).amax(dim=(-2, -1)).cpu()
            if not torch.isfinite(peak).all():
                raise FloatingPointError("non-finite field before the spike criterion was met")
            if trace is not None and b0 == 0:
                frac = (psi.mean(dim=(-2, -1)).abs() ** 2 / (psi.abs() ** 2).mean(dim=(-2, -1))).mean()
                trace.append((steps * dt, len(alive), float(peak.median()), float(peak.quantile(0.9)), float(frac)))
            for j, level in enumerate(also):
                first = (peak > level) & torch.isinf(out_also[alive, j])
                out_also[alive[first], j] = steps * dt
            hit = peak > threshold
            if hit.any():
                out[alive[hit]] = steps * dt
                alive = alive[~hit]
                psi = psi[~hit.to(psi.device)]
        times.append(out)
        also_times.append(out_also)
    return torch.cat(times), torch.cat(also_times)


def mean_time(t, t_max):
    """Exponential maximum-likelihood mean (censored at t_max)."""
    spiked = torch.isfinite(t)
    k = int(spiked.sum())
    return (float(t[spiked].sum()) + (len(t) - k) * t_max) / k if k else math.inf


def bootstrap_log_error(t, t_max, reps=2000, seed=0):
    gen = torch.Generator().manual_seed(seed)
    idx = torch.randint(len(t), (reps, len(t)), generator=gen)
    logs = torch.tensor([math.log(mean_time(t[i], t_max)) for i in idx])
    return float(logs[torch.isfinite(logs)].std())


def arrhenius_fit(x, y, s):
    """Weighted least squares y = a + c x; returns c, its standard error, a."""
    w = [1 / v ** 2 for v in s]
    S, Sx, Sy = sum(w), sum(wi * xi for wi, xi in zip(w, x)), sum(wi * yi for wi, yi in zip(w, y))
    Sxx, Sxy = sum(wi * xi * xi for wi, xi in zip(w, x)), sum(wi * xi * yi for wi, xi, yi in zip(w, x, y))
    D = S * Sxx - Sx * Sx
    c, a = (S * Sxy - Sx * Sy) / D, (Sxx * Sy - Sx * Sxy) / D
    chi2 = sum(wi * (yi - a - c * xi) ** 2 for wi, xi, yi in zip(w, x, y))
    return c, math.sqrt(S / D), a, chi2 / max(1, len(x) - 2)


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--set", type=int, choices=(1, 2), required=True)
    p.add_argument("--T", type=float, nargs="+", default=None)
    p.add_argument("--n", type=int, default=128, help="trajectories per temperature")
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--t-max", type=float, default=None, help="default: 10x the Fig. 6 line, at least 40")
    p.add_argument("--dt", type=float, default=0.01)
    p.add_argument("--gamma", type=float, default=0.1)
    p.add_argument("--N", type=int, default=192)
    p.add_argument("--L", type=float, default=80.0)
    p.add_argument("--k-cut", type=float, default=math.sqrt(10))
    p.add_argument("--threshold", type=float, default=30.0)
    p.add_argument("--also", type=float, nargs="*", default=[22.3],
                   help="lower peak densities whose first crossing is also recorded (default n_A = 22.3)")
    p.add_argument("--check", type=float, default=0.1, help="time between spike checks")
    p.add_argument("--dtype", choices=("complex64", "complex128"), default="complex64")
    p.add_argument("--occupation", type=float, default=1.0,
                   help="scale of the initial quasiparticle occupation (1: the paper's Eq. 17)")
    p.add_argument("--trace", action="store_true", help="save max|Psi|^2 statistics against time (first batch)")
    args = p.parse_args()
    nu_s, nu_d = SETS[args.set]
    temps = args.T or TEMPERATURES[args.set]
    dtype = getattr(torch, args.dtype)
    line = {1: lambda x: 3.95 + 1.25 * (x - 5.0), 2: lambda x: 4.4 + 4.1 * (x - 2.5)}[args.set]   # Fig. 6, read
    with dipgpe.runs.Run(f"quasi2d_spike_rates_set{args.set}", vars(args)) as run:
        grid, _, _ = build(nu_s, nu_d, args.N, args.L, dtype)
        modes = int((grid.k2 < args.k_cut ** 2).sum())
        print(f"set {args.set}: nu_s = {nu_s}, nu_d = {nu_d}, {modes} projected modes, N = {args.N}, dt = {args.dt}, "
              f"gamma = {args.gamma}, {args.dtype}", flush=True)
        rows = []
        for T in temps:
            t_max = args.t_max or max(40.0, 10 * math.exp(line(1 / T)))
            t0 = time.time()
            trace = [] if args.trace else None
            t = spike_times(nu_s, nu_d, T, n=args.n, batch=args.batch, seed=args.seed + round(1e4 * T),
                            t_max=t_max, dt=args.dt, gamma=args.gamma, N=args.N, L=args.L, k_cut=args.k_cut,
                            threshold=args.threshold, check=args.check, dtype=dtype, also=tuple(args.also),
                            occupation=args.occupation, trace=trace)
            if trace is not None:
                run.save_json(f"trace_T{T:g}.json", [dict(zip(("t", "alive", "peak_median", "peak_q90", "fraction"), r))
                                                     for r in trace])
            t, t_also = t
            tm = mean_time(t, t_max)
            err = bootstrap_log_error(t, t_max)
            spiked = int(torch.isfinite(t).sum())
            row = {"T": T, "x": 1 / T, "n": len(t), "spiked": spiked, "t_max": t_max, "t_mean": tm,
                   "ln_t": math.log(tm), "ln_t_err": err, "fig6_ln_t": line(1 / T), "wall_s": time.time() - t0}
            for j, level in enumerate(args.also):
                ta = t_also[:, j]
                row[f"t_mean_{level:g}"] = mean_time(ta, t_max)
                row[f"ln_t_{level:g}"] = math.log(row[f"t_mean_{level:g}"])
                row[f"ln_t_{level:g}_err"] = bootstrap_log_error(ta, t_max)
            rows.append(row)
            run.save_json(f"times_T{T:g}.json", {"threshold": [x if math.isfinite(x) else None for x in t.tolist()],
                                                 **{f"{lv:g}": [x if math.isfinite(x) else None for x in t_also[:, j].tolist()]
                                                    for j, lv in enumerate(args.also)}})
            print(f"T = {T:<6g} x = {1 / T:.3f}: {spiked}/{len(t)} spiked by t = {t_max:.0f}, t_s = {tm:.2f}, "
                  f"ln t_s = {math.log(tm):.3f} +- {err:.3f} (Fig. 6 line {line(1 / T):.2f}), {row['wall_s']:.0f} s"
                  + "".join(f"; first > {lv:g}: ln t = {row[f'ln_t_{lv:g}']:.3f} +- {row[f'ln_t_{lv:g}_err']:.3f}"
                            for lv in args.also), flush=True)
        c, c_err, a, red_chi2 = arrhenius_fit([r["x"] for r in rows], [r["ln_t"] for r in rows],
                                              [r["ln_t_err"] for r in rows])
        target, target_err = TARGET[args.set]
        z = (c - target) / math.hypot(c_err, target_err)
        print(f"slope c = {c:.3f} +- {c_err:.3f} (reduced chi2 {red_chi2:.2f}), intercept {a:.3f}; "
              f"Linscott & Blakie {target} +- {target_err}: {z:+.2f} combined sigma", flush=True)
        for lv in args.also:
            if min(r[f"ln_t_{lv:g}_err"] for r in rows) == 0:       # every trajectory crossed at the first check
                print(f"first crossing of {lv:g}: not resolved by the check interval at some T, no fit", flush=True)
                continue
            c2, c2_err, _, chi2_2 = arrhenius_fit([r["x"] for r in rows], [r[f"ln_t_{lv:g}"] for r in rows],
                                                  [r[f"ln_t_{lv:g}_err"] for r in rows])
            print(f"first crossing of {lv:g}: slope {c2:.3f} +- {c2_err:.3f} (reduced chi2 {chi2_2:.2f})", flush=True)
        run.save_json("temperatures.json", rows)
        run.result(slope=c, slope_err=c_err, intercept=a, reduced_chi2=red_chi2, target=target,
                   target_err=target_err, z=z, modes=modes)


if __name__ == "__main__":
    main()
