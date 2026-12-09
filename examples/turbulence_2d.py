"""Decaying 2D quantum turbulence in a uniform condensate.

Units: g = n0 = 1, so the healing length xi = 1 and the sound speed c = 1.
The box holds N x N points at spacing dx (in xi). Initial state:
  --ic vortices      random vortices (zero net charge, minimum separation 4 xi)
                     imprinted on the uniform state;
  --ic random_phase  uniform density with a random phase field band-limited to
                     |k| < k_cut; vortices nucleate and then annihilate.
The field is evolved with Strang SSFM at dipgpe.max_stable_dt. At each checkpoint the run records the
vortex count, norm, energy and the kinetic-energy decomposition; spectra are
saved at a few checkpoints. Evolution time (excluding diagnostics) and peak
GPU memory are reported.

Usage:
  python examples/turbulence_2d.py --N 4096 --vortices 2000 --T 1000
  python examples/turbulence_2d.py --N 4096 --ic random_phase --T 1000
  python examples/turbulence_2d.py --N 1024 --ic random_phase --live 8765   # watch at http://localhost:8765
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
from dipgpe.fields import imprint_vortices, random_phase, random_vortices  # noqa: E402
from dipgpe.spectra import energy_spectra, kinetic_energies  # noqa: E402
from dipgpe.vortices import find_vortices  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--N", type=int, default=4096)
    ap.add_argument("--dx", type=float, default=0.5, help="grid spacing in healing lengths")
    ap.add_argument("--ic", choices=["vortices", "random_phase"], default="vortices")
    ap.add_argument("--vortices", type=int, default=2000)
    ap.add_argument("--k_cut", type=float, default=0.3, help="random_phase band limit (1/xi)")
    ap.add_argument("--phase_amplitude", type=float, default=4.0, help="random_phase std (rad)")
    ap.add_argument("--T", type=float, default=1000.0)
    ap.add_argument("--checkpoints", type=int, default=20)
    ap.add_argument("--dtype", choices=["complex64", "complex128"], default="complex64")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--output", type=Path, default=None, help="extra copy of the result JSON (the run directory always keeps one)")
    ap.add_argument("--live", type=int, nargs="?", const=8765, default=None, metavar="PORT",
                    help="serve live progress and previews at http://localhost:PORT")
    args = ap.parse_args()
    with dipgpe.runs.Run("turbulence_2d", vars(args)) as run:
        return _run(args, run)


def _run(args, run):

    dtype = getattr(torch, args.dtype)
    L = args.N * args.dx
    grid = dipgpe.Grid((args.N, args.N), L, dtype=dtype, device="cuda")
    model = dipgpe.GPE(grid, dipgpe.Contact(1.0))
    dt_max = dipgpe.max_stable_dt(grid)
    steps_per_chunk = math.ceil(args.T / args.checkpoints / dt_max)
    dt = args.T / args.checkpoints / steps_per_chunk
    print(f"N={args.N} L={L:g} dx={args.dx} ic={args.ic} T={args.T} dt={dt:.4g} "
          f"{args.dtype} on {torch.cuda.get_device_name(0)}")

    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    if args.ic == "vortices":
        positions, charges = random_vortices(grid, args.vortices, 4.0, seed=args.seed)
        psi = imprint_vortices(grid, torch.ones(grid.shape, dtype=dtype, device="cuda"),
                               positions, charges, 1.0)
    else:
        psi = random_phase(grid, args.k_cut, args.phase_amplitude, seed=args.seed)
    torch.cuda.synchronize()
    setup_s = time.perf_counter() - t0
    print(f"setup (initial state) {setup_s:.1f} s")

    stepper = dipgpe.SplitStep(model, dt, keep_norm=dtype == torch.complex64)
    N0, E0 = float(dipgpe.norm(grid, psi)), float(dipgpe.energy(model, psi))
    history, spectra = [], {}
    live = None
    if args.live is not None:
        live = run.live(f"2D turbulence N={args.N} ({args.ic})", args.T, args.live)
        print(f"live view: {live.url}")
    spectrum_at = {0, args.checkpoints // 4, args.checkpoints // 2, args.checkpoints}

    def checkpoint(i):
        p, q = find_vortices(grid, psi)
        energies = kinetic_energies(grid, psi)
        row = {"t": stepper.t, "vortices": int(len(q)), "net_charge": int(q.sum()),
               "norm_rel": float(dipgpe.norm(grid, psi)) / N0 - 1,
               "energy_rel": float(dipgpe.energy(model, psi)) / E0 - 1, **energies}
        history.append(row)
        if i in spectrum_at:
            k, s = energy_spectra(grid, psi)
            spectra[f"{stepper.t:g}"] = {"k": k.tolist(), **{n: v.tolist() for n, v in s.items()}}
        if live is not None:
            live.checkpoint(stepper.t, {"vortices": row["vortices"], "energy_rel": row["energy_rel"],
                                        "E_incompressible": energies["incompressible"],
                                        "E_compressible": energies["compressible"]},
                            grid, psi, (p, q))
        print(f"t={row['t']:8.1f} vortices={row['vortices']:6d} E_i={energies['incompressible']:.4e} "
              f"E_c={energies['compressible']:.4e} E_q={energies['quantum']:.4e} "
              f"dE/E={row['energy_rel']:+.2e}")

    checkpoint(0)
    evolve_s = 0.0
    for i in range(1, args.checkpoints + 1):
        torch.cuda.synchronize()
        t1 = time.perf_counter()
        for _ in range(math.ceil(steps_per_chunk / 50)):
            n = min(50, steps_per_chunk - (_ * 50))
            psi = stepper.evolve(psi, n)
        torch.cuda.synchronize()
        evolve_s += time.perf_counter() - t1
        checkpoint(i)
    total_s = time.perf_counter() - t0
    steps = steps_per_chunk * args.checkpoints
    if live is not None:
        live.close()
    peak = torch.cuda.max_memory_allocated() / 2 ** 30
    print(f"evolution {evolve_s:.1f} s for {steps} steps ({1e3 * evolve_s / steps:.3f} ms/step), "
          f"total with setup and diagnostics {total_s:.1f} s, peak GPU memory {peak:.2f} GiB")

    result = {"args": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()},
              "L": L, "dt": dt, "steps": steps, "setup_s": setup_s, "evolve_s": evolve_s,
              "total_s": total_s, "ms_per_step": 1e3 * evolve_s / steps, "peak_memory_gib": peak,
              "gpu": torch.cuda.get_device_name(0), "torch": torch.__version__,
              "history": history, "spectra": spectra}
    output = run.save_json("turbulence_2d.json", result, also=args.output, large=True, indent=None)
    print(f"wrote {output}")


if __name__ == "__main__":
    main()
