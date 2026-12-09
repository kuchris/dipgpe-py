"""Vortex shedding behind a moving Gaussian obstacle in a uniform 2D condensate.

Units: g = n0 = 1 (xi = 1, c = 1). An obstacle of height V0 > mu = 1 (nearly
impenetrable) and width w moves along x at speed v; above a critical speed of
order 0.4 c it nucleates vortex pairs. The script counts vortices (outside the
obstacle) after the obstacle has travelled a fixed distance, for several speeds.

Usage:
  python examples/vortex_shedding.py [--speeds 0.2 0.3 0.4 0.5 0.6]
  python examples/vortex_shedding.py --live 8765      # watch at http://localhost:8765
"""

import argparse
import math
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import dipgpe  # noqa: E402
from dipgpe.vortices import find_vortices  # noqa: E402


def shed(speed, height=5.0, width=4.0, distance=80.0, N=(512, 256), L=(256.0, 128.0), live=None):
    grid = dipgpe.Grid(N, L, dtype=torch.complex64, device="cuda")
    start = -L[0] / 4
    obstacle = dipgpe.gaussian_obstacle(grid, height, width, lambda t: (start + speed * t, 0.0))
    model = dipgpe.GPE(grid, dipgpe.Potential(obstacle), dipgpe.Contact(1.0))
    # Start from the ground state with the obstacle at rest, then move it.
    rest = dipgpe.GPE(grid, dipgpe.Potential(obstacle(0.0)), dipgpe.Contact(1.0))
    if live is not None:
        live.stage(f"v = {speed:.2f} c: ground state with the obstacle at rest")
    psi, _ = dipgpe.ground_state(rest, torch.ones(grid.shape, dtype=grid.dtype, device="cuda"), live=live)
    if live is not None:
        live.stage(f"v = {speed:.2f} c: obstacle moving")
    dt = dipgpe.max_stable_dt(grid)
    steps = math.ceil(distance / speed / dt)
    stepper = dipgpe.SplitStep(model, distance / speed / steps, keep_norm=True)
    for i in range(steps // 50):
        psi = stepper.evolve(psi, 50)
        if live is not None and i % 10 == 0:
            found = find_vortices(grid, psi, min_density=1e-4)
            live.report({"t": stepper.t, "vortices": len(found[1])}, grid, psi, found)
    psi = stepper.evolve(psi, steps % 50)
    # Ignore phase noise inside the obstacle (density ~0) but keep vortex cores.
    _, charges = find_vortices(grid, psi, min_density=1e-4)
    return len(charges), int(charges.sum())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--speeds", type=float, nargs="+", default=[0.2, 0.3, 0.4, 0.5, 0.6])
    ap.add_argument("--live", type=int, nargs="?", const=8765, default=None, metavar="PORT",
                    help="serve live progress and previews at http://localhost:PORT")
    args = ap.parse_args()
    with dipgpe.runs.Run("vortex_shedding", vars(args)) as run:
        return _run(args, run)


def _run(args, run):
    live = None
    if args.live is not None:
        live = run.live("vortex shedding", len(args.speeds), args.live,
                       progress_label="speeds done", params=vars(args))
        print(f"live view: {live.url}")
    for i, v in enumerate(args.speeds):
        count, net = shed(v, live=live)
        if live is not None:
            live.checkpoint(i + 1, {"speed": v, "vortices": count})
        print(f"v = {v:.2f} c: {count} vortices (net charge {net}) after the obstacle moved 80 xi")
    if live is not None:
        live.close()


if __name__ == "__main__":
    main()
