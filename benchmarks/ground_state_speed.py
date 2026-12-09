"""Time to a converged ground state: dipgpe.ground_state (preconditioned conjugate
gradient) against the imaginary-time split step it replaced.

The reference is the former dipgpe.ground_state: Strang imaginary time with
renormalization before every substep, stopping when |d mu / d tau| / mu < tol
(checked every 500 steps). Both start from the same seed. Reported: wall time
(median of --repeats runs, CUDA synchronized), iterations or steps, energy per
atom, the eigenstate residual ||H psi - mu psi|| / ||psi|| and the line contrast.

Cases (164Dy tube, see tube_supersolid.py, complex128):
  uniform   z-uniform tube state, n = 2500/um, a_s = 92.0 a0, 192^2 x 36
  crystal   critical crystal, n = 2500/um, a_s = 92.0 a0, cell 4.5 l, 192^2 x 36
            (imaginary time slows down near the continuous transition)
  droplets  droplet array, n = 700/um, a_s = 85.0 a0, cell 24 l, 64^2 x 96 (dx = 0.25)
and a 2D Thomas-Fermi cloud (g = 1000, 256^2).

Usage: uv run python benchmarks/ground_state_speed.py [--repeats 3] [--output results/ground_state_speed.json]
"""

import argparse
import json
import math
import platform
import statistics
import subprocess
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "benchmarks"))
import dipgpe  # noqa: E402
from tube_supersolid import UNITS, tube_model  # noqa: E402


def imaginary_time(model, psi, dt, tol, check_every=500, max_steps=2_000_000):
    """The former dipgpe.ground_state (imaginary-time Strang split step)."""
    stepper = dipgpe.SplitStep(model, dt, imaginary=True)
    mu_old = dipgpe.chemical_potential(model, psi)
    steps = 0
    while steps < max_steps:
        psi = stepper.evolve(psi, check_every)
        steps += check_every
        mu = dipgpe.chemical_potential(model, psi)
        if bool(((mu - mu_old).abs() <= tol * check_every * dt * mu.abs()).all()):
            return psi, steps
        mu_old = mu
    raise RuntimeError("imaginary time did not converge")


def tube_case(n, a_s, L, dx, L_perp, seed):
    Np, Nz = int(round(L_perp / dx)), max(8, int(round(L / dx)))
    grid = dipgpe.Grid((Np, Np, Nz), (L_perp, L_perp, L), dtype=torch.complex128, device="cuda")
    x, y, z = grid.x64
    if seed == "droplet":
        f = sum(torch.exp(-(z - m * L) ** 2 / (2 * 0.6 ** 2)) for m in (-1, 0, 1)) + 0.05
    else:
        f = 1 + seed * torch.cos(2 * math.pi * z / L)
    psi0 = dipgpe.normalize(grid, (torch.exp(-(x * x + y * y) / 2) * f).to(grid.dtype), UNITS.per_micron(n) * L)
    return tube_model(grid, a_s), psi0


def tf_case():
    grid = dipgpe.Grid((256, 256), 24.0, dtype=torch.complex128, device="cuda")
    model = dipgpe.GPE(grid, dipgpe.Potential(dipgpe.harmonic(grid)), dipgpe.Contact(1000.0))
    return model, dipgpe.normalize(grid, dipgpe.gaussian(grid, 0.0, 2.0))


CASES = {  # name: (builder, imaginary-time dt, imaginary-time tol)
    "uniform": (lambda: tube_case(2500.0, 92.0, 4.5, 0.125, 24.0, 0.0), 0.002, 1e-11),
    "crystal": (lambda: tube_case(2500.0, 92.0, 4.5, 0.125, 24.0, 0.4), 0.002, 1e-9),
    "droplets": (lambda: tube_case(700.0, 85.0, 24.0, 0.25, 16.0, "droplet"), 0.005, 1e-10),
    "thomas_fermi_2d": (tf_case, 0.02 / math.sqrt(1000.0 / math.pi), 1e-10),
}


def summary(model, psi):
    grid = model.grid
    rho = psi.abs() ** 2
    line = rho.sum(tuple(range(rho.dim() - 1))) if grid.ndim == 3 else rho.sum(0)
    return {"energy_per_atom": float(dipgpe.energy(model, psi) / dipgpe.norm(grid, psi)),
            "residual": float(dipgpe.residual(model, psi)),
            "contrast": float((line.max() - line.min()) / (line.max() + line.min()))}


def timed(fn, repeats):
    times, out = [], None
    for _ in range(repeats):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        out = fn()
        torch.cuda.synchronize()
        times.append(time.perf_counter() - t0)
    return statistics.median(times), times, out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--cases", default=",".join(CASES))
    ap.add_argument("--output", type=Path, default=None, help="extra copy of the result JSON (the run directory always keeps one)")
    args = ap.parse_args()
    with dipgpe.runs.Run("ground_state_speed", vars(args)) as run:
        return _run(args, run)


def _run(args, run):
    try:
        driver = subprocess.run(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
                                capture_output=True, text=True).stdout.strip()
    except OSError:
        driver = "unknown"
    env = {"gpu": torch.cuda.get_device_name(), "driver": driver, "torch": torch.__version__,
           "python": platform.python_version(), "repeats": args.repeats}
    print(env, flush=True)
    rows = []
    for name in args.cases.split(","):
        build, dt, tol = CASES[name]
        model, psi0 = build()
        t_cg, all_cg, (psi, info) = timed(lambda: dipgpe.ground_state(model, psi0), args.repeats)
        cg = {"time_s": t_cg, "times_s": all_cg, "iterations": info["iterations"], **summary(model, psi)}
        t_it, all_it, (psi_it, steps) = timed(lambda: imaginary_time(model, psi0, dt, tol), args.repeats)
        it = {"time_s": t_it, "times_s": all_it, "steps": steps, "dt": dt, "tol": tol, **summary(model, psi_it)}
        row = {"case": name, "grid": list(model.grid.shape), "dtype": str(model.grid.dtype),
               "conjugate_gradient": cg, "imaginary_time": it, "speedup": t_it / t_cg}
        rows.append(row)
        print(f"{name:16s} {str(tuple(model.grid.shape)):16s} CG {t_cg:7.2f} s ({cg['iterations']} it, "
              f"res {cg['residual']:.1e}, E/N {cg['energy_per_atom']:.10f}, C {cg['contrast']:.4f}) | "
              f"imaginary time {t_it:7.2f} s ({steps} steps, res {it['residual']:.1e}, "
              f"E/N {it['energy_per_atom']:.10f}, C {it['contrast']:.4f}) | x{t_it / t_cg:.0f}", flush=True)
    output = run.save_json("ground_state_speed.json", {"environment": env, "cases": rows}, also=args.output)
    run.result(speedup={r["case"]: r["speedup"] for r in rows})
    print(f"wrote {output}")


if __name__ == "__main__":
    main()
