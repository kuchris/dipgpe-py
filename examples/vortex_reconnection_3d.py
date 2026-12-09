"""Two vortex rings colliding off-axis in a uniform 3D condensate (reconnection).

Units: g = n0 = 1 (xi = 1/sqrt(g n0) = 1, c = 1). Ring A (centre (+offset/2, 0,
-gap/2)) moves along +z, ring B (centre (-offset/2, 0, +gap/2)) along -z, both of
radius R. Where they overlap, antiparallel segments meet and reconnect. The run
records the number of vortex-line piercing points (a proxy for line length),
the number of connected vortex lines and each line's centroid, norm and
energy; evolution time and peak GPU memory are reported. With this symmetric
set-up the circles cross at two points (x = 0, y = +-sqrt(R^2 - offset^2/4)), so
the rings reconnect twice: the count stays at two loops, but each new loop joins
the outer arc of one ring to the inner arc of the other, so the loop centroids
jump outward in x (measured at 256^3 and 512^3 alike: |x| 5.7 -> 11.4 between
t = 165 and 170) and the loops leap along z.

Usage:
  python examples/vortex_reconnection_3d.py --N 256 --L 128
  python examples/vortex_reconnection_3d.py --N 512 --L 128      # same physics, dx = 0.25
  python examples/vortex_reconnection_3d.py --live 8765          # watch at http://localhost:8765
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
from dipgpe.fields import imprint_vortex_rings  # noqa: E402
from dipgpe.vortices import find_vortex_points, line_components  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--N", type=int, default=256)
    ap.add_argument("--L", type=float, default=128.0)
    ap.add_argument("--R", type=float, default=16.0)
    ap.add_argument("--offset", type=float, default=16.0)
    ap.add_argument("--gap", type=float, default=40.0)
    ap.add_argument("--T", type=float, default=250.0)
    ap.add_argument("--checkpoints", type=int, default=50)
    ap.add_argument("--dtype", choices=["complex64", "complex128"], default="complex64")
    ap.add_argument("--output", type=Path, default=None, help="extra copy of the result JSON (the run directory always keeps one)")
    ap.add_argument("--live", type=int, nargs="?", const=8765, default=None, metavar="PORT",
                    help="serve live progress and previews at http://localhost:PORT")
    args = ap.parse_args()
    with dipgpe.runs.Run("vortex_reconnection_3d", vars(args)) as run:
        return _run(args, run)


def _run(args, run):

    dtype = getattr(torch, args.dtype)
    grid = dipgpe.Grid((args.N,) * 3, args.L, dtype=dtype, device="cuda")
    model = dipgpe.GPE(grid, dipgpe.Contact(1.0))
    steps_per_chunk = math.ceil(args.T / args.checkpoints / dipgpe.max_stable_dt(grid))
    dt = args.T / args.checkpoints / steps_per_chunk
    print(f"N={args.N}^3 L={args.L} dx={grid.dx[0]} R={args.R} offset={args.offset} gap={args.gap} "
          f"T={args.T} dt={dt:.4g} {args.dtype} on {torch.cuda.get_device_name(0)}")

    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    rings = [{"center": (args.offset / 2, 0.0, -args.gap / 2), "radius": args.R, "sign": 1},
             {"center": (-args.offset / 2, 0.0, args.gap / 2), "radius": args.R, "sign": -1}]
    psi = imprint_vortex_rings(grid, torch.ones(grid.shape, dtype=dtype, device="cuda"), rings, 1.0)
    torch.cuda.synchronize()
    setup_s = time.perf_counter() - t0
    stepper = dipgpe.SplitStep(model, dt, keep_norm=dtype == torch.complex64)
    N0, E0 = float(dipgpe.norm(grid, psi)), float(dipgpe.energy(model, psi))
    history = []
    live = None
    if args.live is not None:
        live = run.live(f"3D ring reconnection N={args.N}^3", args.T, args.live)
        print(f"live view: {live.url}")

    def checkpoint():
        points, _, _ = find_vortex_points(grid, psi, min_density=1e-4)
        labels, lines = line_components(grid, points)
        points = points.cpu()
        centroids = [points[labels == i].mean(0).tolist() for i in range(lines)]
        centroids.sort(key=lambda c: (round(c[0], 3), round(c[1], 3)))
        row = {"t": stepper.t, "points": int(len(points)), "lines": lines, "centroids": centroids,
               "norm_rel": float(dipgpe.norm(grid, psi)) / N0 - 1,
               "energy_rel": float(dipgpe.energy(model, psi)) / E0 - 1}
        history.append(row)
        if live is not None:
            live.checkpoint(stepper.t, {"lines": lines, "points": row["points"],
                                        "energy_rel": row["energy_rel"]}, grid, psi, (points,))
        where = " ".join(f"({c[0]:+5.1f},{c[1]:+5.1f},{c[2]:+5.1f})" for c in centroids[:4])
        print(f"t={row['t']:7.1f} points={row['points']:6d} lines={lines:3d} "
              f"dE/E={row['energy_rel']:+.2e} centroids {where}")

    checkpoint()
    evolve_s = 0.0
    for _ in range(args.checkpoints):
        torch.cuda.synchronize()
        t1 = time.perf_counter()
        done = 0
        while done < steps_per_chunk:
            n = min(50, steps_per_chunk - done)
            psi = stepper.evolve(psi, n)
            done += n
        torch.cuda.synchronize()
        evolve_s += time.perf_counter() - t1
        checkpoint()
    total_s = time.perf_counter() - t0
    steps = steps_per_chunk * args.checkpoints
    if live is not None:
        live.close()
    peak = torch.cuda.max_memory_allocated() / 2 ** 30
    print(f"setup {setup_s:.1f} s, evolution {evolve_s:.1f} s for {steps} steps "
          f"({1e3 * evolve_s / steps:.2f} ms/step), total {total_s:.1f} s, peak GPU memory {peak:.2f} GiB")
    result = {"args": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()},
              "dx": grid.dx[0], "dt": dt, "steps": steps, "setup_s": setup_s, "evolve_s": evolve_s,
              "total_s": total_s, "ms_per_step": 1e3 * evolve_s / steps, "peak_memory_gib": peak,
              "gpu": torch.cuda.get_device_name(0), "torch": torch.__version__, "history": history}
    output = run.save_json("reconnection_3d.json", result, also=args.output, large=True, indent=None)
    print(f"wrote {output}")


if __name__ == "__main__":
    main()
