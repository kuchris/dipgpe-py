"""Vortices and nonclassical rotational inertia in a trapped 2D dipolar supersolid.

System and reference (Gallemí, Roccuzzo, Stringari & Recati, arXiv:2005.05718,
quoted verbatim): 164Dy with "add = 131 aB", "N = 40000 atoms and trapping
frequencies ωx,y,z = 2π × (60, 60, 120) Hz", dipoles along z, eGPE with LHY;
Fig. 3 uses εdd = 1.347, 1.404 and 1.483 "in the superfluid, supersolid and
crystal regimes". Statements tested here: "κ = 1 in the superfluid phase, it
decreases monotonically in the supersolid phase and eventually becomes zero in
the droplet crystal phase" (κ: angular momentum per particle carried by a
vortex, in units of ħ), and "In the supersolid region they start deviating from
each other with fNCRI > κ. In the droplet crystal phase fNCRI remains finite,
while κ = 0", with fNCRI = 1 − Θ/Θrig. Earlier work by the same group: supersolids
"host quantized vortices in the low density region between the density peaks".

Method (oscillator units of ωx = 2π × 60 Hz, l = 1.0135 µm). Ground states with
dipgpe.ground_state (conjugate gradient), the rotating frame through dipgpe.Rotation:
  * Ω = 0 from a noisy Gaussian (seeded), then continuation to small Ω without
    vortices: Θ = <Lz>/Ω (Richardson from Ω = 0.01, 0.02), Θrig = N <x² + y²>.
  * two branches followed in Ω by continuation: the vortex-free branch upward
    from Ω = 0, and a central-vortex branch (phase winding imprinted on the
    vortex-free state at the largest Ω) downward. The critical frequency Ω_c is
    where their rotating-frame energies E − Ω<Lz> cross, and κ is the jump
    (<Lz>_vortex − <Lz>_free) / N there (both interpolated linearly in Ω), as in
    the paper's angular momentum curves. The vortex count in the z = 0 plane
    inside the cloud is checked on every state of both branches.
  * vortices located in the z = 0 plane (plaquette winding, dipgpe.vortices); each
    must carry charge ±1; their position is compared with the droplets (local
    maxima of the column density).

Usage:
  uv run python benchmarks/supersolid_rotation.py states [--n 128 --L 24] [--eps 1.347,1.404,1.483]
  uv run python benchmarks/supersolid_rotation.py droplets [--eps 1.404]
  uv run python benchmarks/supersolid_rotation.py lattice [--eps 1.409 --N 110000 --omegas 0.4,0.6667,0.8333]
  uv run python benchmarks/supersolid_rotation.py plot RUN_ID_1.347 RUN_ID_1.404 RUN_ID_1.483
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
from dipgpe.units import OscillatorUnits  # noqa: E402
from dipgpe.vortices import find_vortices  # noqa: E402

UNITS = OscillatorUnits(164, 2 * math.pi * 60)
A_DD = UNITS.bohr(131.0)


def make_grid(n, L, dtype=torch.complex128, nz=None, Lz=None):
    """Cubic grid, or n x n x nz with height Lz (then the dipolar term uses the
    cylindrical cutoff, so the box only needs about twice the cloud's height)."""
    if nz is None:
        return dipgpe.Grid((n, n, n), L, dtype=dtype, device="cuda")
    return dipgpe.Grid((n, n, nz), (L, L, Lz), dtype=dtype, device="cuda")


class StructureMonitor:
    """Stop a rotating minimization once the structure is settled: the vortices in
    the z = 0 plane keep their number and charges and move less than ``move`` (l),
    and E/N changes by less than ``dE``, over ``checks`` consecutive callbacks."""

    def __init__(self, grid, model, N, radius, move=0.02, dE=1e-7, checks=2):
        self.grid, self.model, self.N, self.radius = grid, model, N, radius
        self.move, self.dE, self.checks = move, dE, checks
        self.prev, self.calm = None, 0

    def __call__(self, it, psi):
        pos, q = cloud_vortices(self.grid, psi, self.radius)
        E = float(dipgpe.energy(self.model, psi)) / self.N
        settled = False
        if self.prev is not None:
            ppos, pq, pE = self.prev
            same = len(q) == len(pq) and sorted(q.tolist()) == sorted(pq.tolist())
            if same and len(q):
                shift = float(torch.cdist(pos, ppos).min(1).values.max())
            else:
                shift = 0.0 if same else float("inf")
            settled = same and shift < self.move and abs(E - pE) < self.dE
        self.calm = self.calm + 1 if settled else 0
        self.prev = (pos, q, E)
        return self.calm >= self.checks


def _solver(args):
    """Minimizer options shared by every stage."""
    return {"reuse": not getattr(args, "no_reuse", False), "max_angle": getattr(args, "max_angle", 0.05)}


def solve(args, grid, eps, omega, seed_psi):
    """Ground state on grid; with args.coarse > 1, first on a coarser complex64 grid
    (finds the vortex and droplet arrangement cheaply), Fourier-interpolated and
    polished in complex128 on grid. Returns (psi, info) with per-stage counts."""
    stages = []
    psi = seed_psi
    if getattr(args, "coarse", 1) > 1:
        cgrid = (make_grid(grid.shape[0] // args.coarse, grid.length[0], torch.complex64)
                 if grid.shape[2] == grid.shape[0] and grid.length[2] == grid.length[0] else
                 make_grid(grid.shape[0] // args.coarse, grid.length[0], torch.complex64,
                           grid.shape[2] // args.coarse, grid.length[2]))
        t = time.time()
        c_seed = dipgpe.normalize(cgrid, dipgpe.resample(seed_psi, grid, cgrid), args.N)
        psi_c, info_c = dipgpe.ground_state(make_model(cgrid, eps, omega), c_seed, tol=args.coarse_tol,
                                        max_iter=min(args.max_iter, args.coarse_max_iter), strict=False,
                                        preconditioner=getattr(args, "preconditioner", "kinetic"), **_solver(args))
        stages.append({"stage": "coarse", "grid": list(cgrid.shape), "iterations": info_c["iterations"],
                       "residual": float(info_c["residual"].max()), "seconds": time.time() - t})
        psi = dipgpe.normalize(grid, dipgpe.resample(psi_c, cgrid, grid), args.N)
    t = time.time()
    model = make_model(grid, eps, omega)
    monitor = None
    if getattr(args, "structure_stop", False) and omega:
        r2 = (grid.x64[0] ** 2 + grid.x64[1] ** 2).expand(grid.shape)
        rms = math.sqrt(float(((psi.abs() ** 2) * r2).sum() / (psi.abs() ** 2).sum()))
        monitor = StructureMonitor(grid, model, args.N, 1.6 * rms)
    psi, info = dipgpe.ground_state(model, psi, tol=args.tol, max_iter=args.max_iter, strict=False,
                                preconditioner=getattr(args, "preconditioner", "kinetic"),
                                callback=monitor, callback_every=1000, **_solver(args))
    stages.append({"stage": "fine", "grid": list(grid.shape), "iterations": info["iterations"],
                   "residual": float(info["residual"].max()), "seconds": time.time() - t,
                   "stopped_by_structure": bool(info.get("stopped")), "capped": float(info["capped"].max())})
    info["stages"] = stages
    return psi, info


def make_model(grid, eps, omega=0.0, lam=2.0):
    a_s = A_DD / eps
    x, y, z = grid.x64
    V = (0.5 * (x * x + y * y + lam * lam * z * z)).to(grid.real_dtype)
    terms = [dipgpe.Potential(V), dipgpe.Contact(4 * math.pi * a_s),
             dipgpe.Dipolar(grid, 4 * math.pi * A_DD, direction=(0, 0, 1),
                        cutoff="cylinder" if grid.length[2] < grid.length[0] else "sphere"),
             dipgpe.LHY(dipgpe.lhy_coefficient(a_s, A_DD))]
    if omega:
        terms.append(dipgpe.Rotation(omega))
    return dipgpe.GPE(grid, *terms)


def seed_state(grid, N, width=3.0, noise=0.05, seed=1):
    x, y, z = grid.x64
    g = torch.Generator().manual_seed(seed)
    eta = (1 + noise * torch.randn(grid.shape, generator=g, dtype=torch.float64)).to(grid.device)
    return dipgpe.normalize(grid, (torch.exp(-(x * x + y * y) / (2 * width ** 2) - z * z / 2) * eta).to(grid.dtype), N)


def column(grid, psi):
    return (psi.abs() ** 2).sum(2) * grid.dx[2]


def droplets(grid, n2, threshold=0.3, contrast=1.3):
    """Droplets: local maxima of the column density above threshold * max that
    exceed ``contrast`` times the azimuthal mean at their radius (a rotationally
    symmetric superfluid has none). Returns positions and peak values."""
    mx = torch.nn.functional.max_pool2d(n2[None, None], 5, 1, 2)[0, 0]
    x = grid.x64[0].reshape(-1, 1).expand(n2.shape)
    y = grid.x64[1].reshape(1, -1).expand(n2.shape)
    r = torch.sqrt(x * x + y * y)
    cand = torch.nonzero((n2 == mx) & (n2 > threshold * n2.max()), as_tuple=False)
    keep = []
    for ix, iy in cand.tolist():
        ring = (r - r[ix, iy]).abs() < grid.dx[0]
        if float(n2[ix, iy]) > contrast * float(n2[ring].mean()):
            keep.append((ix, iy))
    if not keep:
        return torch.zeros(0, 2, dtype=torch.float64), torch.zeros(0)
    ix, iy = map(list, zip(*keep))
    return torch.stack([x[ix, iy], y[ix, iy]], 1).cpu(), n2[ix, iy].cpu()


def plane_vortices(grid, psi, rel_density=1e-3):
    """Vortices in the z = 0 plane: positions (n, 2) and charges."""
    g2 = dipgpe.Grid(grid.shape[:2], grid.length[:2], dtype=grid.dtype, device=grid.device)
    sl = psi[:, :, grid.shape[2] // 2].contiguous()
    pos, q = find_vortices(g2, sl, min_density=rel_density * float((sl.abs() ** 2).max()))
    return pos.cpu(), q.cpu()


def lab_energy(grid, eps, psi):
    return float(dipgpe.energy(make_model(grid, eps), psi))


def cloud_vortices(grid, psi, radius):
    # Supersolid vortices sit where the density is < 1% of the droplet peaks, so
    # the threshold is low; the radius cut removes phase noise of the dilute edge.
    pos, q = plane_vortices(grid, psi, 1e-5)
    keep = pos.pow(2).sum(1).sqrt() < radius
    return pos[keep], q[keep]


def crossing(rows):
    """Lowest Omega where the single-vortex branch (exactly one vortex) becomes lower
    in rotating-frame energy than the vortex-free branch (no vortex), with the jump
    in <Lz>/N there; both linear in Omega between the bracketing points."""
    free = {r["omega"]: r for r in rows if r["branch"] == "free" and r["vortex_charges"] == []}
    vtx = {r["omega"]: r for r in rows if r["branch"] == "vortex" and r["vortex_charges"] == [1]}
    omegas = sorted(set(free) & set(vtx))
    for a, b in zip(omegas, omegas[1:]):
        da = vtx[a]["E_rot_per_N"] - free[a]["E_rot_per_N"]
        db = vtx[b]["E_rot_per_N"] - free[b]["E_rot_per_N"]
        if da > 0 >= db:
            s_ = da / (da - db)
            jump = lambda o: vtx[o]["L_per_N"] - free[o]["L_per_N"]
            return a + s_ * (b - a), jump(a) + s_ * (jump(b) - jump(a))
    return None, None


def run_eps(eps, n, L, N, omegas, omegas_ncri=(0.01, 0.02), tol=1e-8, omega_show=0.15):
    grid = make_grid(n, L)
    t0 = time.time()
    psi0, info0 = dipgpe.ground_state(make_model(grid, eps), seed_state(grid, N), tol=tol, max_iter=100000)
    n2 = column(grid, psi0)
    drops, _ = droplets(grid, n2)
    r2 = (grid.x64[0] ** 2 + grid.x64[1] ** 2).expand(grid.shape)
    theta_rig = float(((psi0.abs() ** 2) * r2).sum() * grid.dV)
    radius = 0.8 * math.sqrt(2 * theta_rig / N)
    # Nonclassical rotational inertia from small-Omega linear response (no vortex).
    theta, psi = {}, psi0
    for om in omegas_ncri:
        psi, _ = dipgpe.ground_state(make_model(grid, eps, om), psi, tol=tol, max_iter=100000)
        theta[om] = float(dipgpe.angular_momentum(grid, psi)) / om
    w1, w2 = omegas_ncri
    theta0 = (theta[w1] * w2 ** 2 - theta[w2] * w1 ** 2) / (w2 ** 2 - w1 ** 2)   # remove O(Omega^2)
    f_ncri = 1 - theta0 / theta_rig

    def record(branch, om, state):
        L_ = float(dipgpe.angular_momentum(grid, state))
        E_lab = float(dipgpe.energy(make_model(grid, eps), state))
        _, q = cloud_vortices(grid, state, radius)
        return {"branch": branch, "omega": om, "L_per_N": L_ / N, "E_rot_per_N": (E_lab - om * L_) / N,
                "vortex_charges": q.tolist()}

    rows, free_states = [], {}
    for om in omegas:                                    # vortex-free branch, upward
        psi, _ = dipgpe.ground_state(make_model(grid, eps, om), psi, tol=tol, max_iter=100000)
        free_states[om] = psi
        rows.append(record("free", om, psi))
    x, y, _ = grid.x64
    winding = torch.exp(1j * torch.atan2(y, x)).to(grid.dtype)
    vort = free_states[omegas[-1]] * winding
    vortex_last = None
    show = min(omegas, key=lambda o: abs(o - omega_show))
    for om in reversed(omegas):                          # central-vortex branch, downward
        vort, _ = dipgpe.ground_state(make_model(grid, eps, om), vort, tol=tol, max_iter=100000)
        rows.append(record("vortex", om, vort))
        if om == show:
            vortex_last = vort
    omega_c, kappa = crossing(rows)
    vpos, vq = cloud_vortices(grid, vortex_last, radius)
    n2v = column(grid, vortex_last)
    vdrops, _ = droplets(grid, n2v)
    vortices = []
    for p, q in zip(vpos.tolist(), vq.tolist()):
        ix = int(round((p[0] + L / 2) / grid.dx[0])) % n
        iy = int(round((p[1] + L / 2) / grid.dx[1])) % n
        d_drop = float(((vdrops - torch.tensor(p)) ** 2).sum(1).sqrt().min()) if len(vdrops) else float("nan")
        vortices.append({"x": p[0], "y": p[1], "charge": int(q), "rel_to_peak": float(n2v[ix, iy] / n2v.max()),
                         "nearest_droplet": d_drop})
    spacing = (float(torch.cdist(drops, drops).add(1e9 * torch.eye(len(drops))).min(1).values.mean())
               if len(drops) > 1 else float("nan"))
    out = {"eps": eps, "a_s_bohr": 131.0 / eps, "N": N, "grid": [n, L], "droplets": len(drops),
           "droplet_positions": drops.tolist(), "droplet_spacing": spacing, "theta_rig": theta_rig,
           "theta": theta, "f_ncri": f_ncri, "omega_c": omega_c, "kappa": kappa, "branches": rows,
           "omega_show": show, "vortices_shown": vortices, "iterations_ground": info0["iterations"], "seconds": time.time() - t0}
    tensors = {"n2": n2.cpu(), "n2_vortex": n2v.cpu(), "phase_vortex": torch.angle(vortex_last[:, :, n // 2]).cpu(),
               "free_shown": column(grid, free_states[show]).cpu()}
    return out, tensors


def plot(args, run):
    """Column densities and phases of the vortex states, L(Omega) branches, f_NCRI and kappa."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    loaded = [load_states(f) for f in args.inputs]
    rows = [rs[0] for rs, _ in loaded]
    tens = [fs[str(r["eps"])] for (_, fs), r in zip(loaded, rows)]
    labels = {1.347: "superfluid", 1.404: "supersolid", 1.483: "droplet crystal"}
    fig, axes = plt.subplots(2, len(rows) + 1, figsize=(4.2 * (len(rows) + 1), 8), constrained_layout=True)
    for k, (r, t) in enumerate(zip(rows, tens)):
        n, L = r["grid"]
        half = L / 2
        win = 7.0
        ext = [-half, half, -half, half]
        ax = axes[0, k]
        ax.imshow(t["n2_vortex"].T, origin="lower", extent=ext, cmap="viridis")
        for d in r["droplet_positions"]:
            pass
        for v in r["vortices_shown"]:
            ax.plot(v["x"], v["y"], "o", mfc="none", mec="w" if v["charge"] > 0 else "r", ms=10, mew=1.5)
        ax.set_xlim(-win, win); ax.set_ylim(-win, win)
        ax.set_title(f"eps_dd = {r['eps']} ({labels.get(r['eps'], '')}), Omega = {r['omega_show']} w_x\n"
                     f"column density; circles: vortices", fontsize=9)
        ax.set_xlabel("x (l)"); ax.set_ylabel("y (l)")
        ax = axes[1, k]
        ax.imshow(t["phase_vortex"].T, origin="lower", extent=ext, cmap="twilight", vmin=-math.pi, vmax=math.pi)
        dens = t["n2_vortex"]
        ax.contour(dens.T, levels=[0.05 * float(dens.max())], colors="k", linewidths=0.6, extent=ext)
        ax.set_xlim(-win, win); ax.set_ylim(-win, win)
        ax.set_title("phase in the z = 0 plane (contour: 5% of peak column density)", fontsize=9)
        ax.set_xlabel("x (l)"); ax.set_ylabel("y (l)")
    ax = axes[0, -1]
    for r in rows:
        for branch, style in (("free", "-o"), ("vortex", "--s")):
            b = sorted((x for x in r["branches"] if x["branch"] == branch), key=lambda x: x["omega"])
            ax.plot([x["omega"] for x in b], [x["L_per_N"] for x in b], style, ms=3,
                    label=f"{r['eps']} {branch}")
        if r["omega_c"]:
            ax.axvline(r["omega_c"], lw=0.6, color="gray")
    ax.set_xlabel("Omega / omega_x"); ax.set_ylabel("<L_z> / N (hbar)")
    ax.set_title("angular momentum of the two branches", fontsize=9); ax.legend(fontsize=7)
    ax = axes[1, -1]
    eps = [r["eps"] for r in rows]
    ax.plot(eps, [r["f_ncri"] for r in rows], "o-", label="f_NCRI = 1 - Theta/Theta_rig")
    ax.plot(eps, [r["kappa"] if r["kappa"] is not None else float("nan") for r in rows], "s-", label="kappa (vortex)")
    ax.set_xlabel("eps_dd"); ax.set_ylim(-0.05, 1.05); ax.legend(fontsize=8)
    ax.set_title("superfluid response", fontsize=9)
    fig.suptitle("164Dy, N = 40000, omega = 2 pi x (60, 60, 120) Hz (Gallemi et al. 2020 parameters)")
    fig.savefig(run.file("supersolid_rotation.png"), dpi=90)
    if args.output:
        fig.savefig(args.output, dpi=90)
    print(f"wrote {run.file('supersolid_rotation.png')} and {args.output}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("states")
    s.add_argument("--n", type=int, default=128)
    s.add_argument("--L", type=float, default=24.0)
    s.add_argument("--N", type=int, default=40000)
    s.add_argument("--eps", default="1.347,1.404,1.483")
    s.add_argument("--omegas", default="0.05,0.1,0.125,0.15,0.175,0.2,0.225,0.25,0.275,0.3",
                   help="rotation frequencies of the two branches (omega_x)")
    s.add_argument("--output", type=Path, default=None, help="extra copy of the result JSON (the run directory always keeps one)")
    r = sub.add_parser("droplets", help="robustness of the droplet arrangement (seeds, grid, droplet number)")
    r.add_argument("--eps", type=float, default=1.404)
    r.add_argument("--n", type=int, default=128)
    r.add_argument("--n-fine", type=int, default=160)
    r.add_argument("--L", type=float, default=24.0)
    r.add_argument("--N", type=int, default=40000)
    v = sub.add_parser("lattice", help="many-vortex rotating ground states")
    v.add_argument("--eps", type=float, default=1.409)
    v.add_argument("--N", type=int, default=110000)
    v.add_argument("--n", type=int, default=192)
    v.add_argument("--L", type=float, default=40.0)
    v.add_argument("--nz", type=int, default=None, help="points along z (with --Lz: cylindrical cutoff)")
    v.add_argument("--Lz", type=float, default=None, help="box height (l); default: cubic box")
    v.add_argument("--omegas", default="0.4,0.6667,0.8333")
    v.add_argument("--seeds", type=int, default=3)
    v.add_argument("--seed", type=int, default=1)
    v.add_argument("--width", type=float, default=4.0)
    v.add_argument("--max-iter", type=int, default=100000)
    v.add_argument("--tol", type=float, default=1e-7, help="ground-state residual tolerance")
    v.add_argument("--start-from", default=None, help="lattice run id whose saved states seed this run")
    v.add_argument("--no-continuation", action="store_true", help="only random vortex seeds")
    v.add_argument("--coarse", type=int, default=1,
                   help="coarse-grid factor: solve first on n/coarse points in complex64, then polish")
    v.add_argument("--only-seed", type=int, default=None, help="run only this random seed index (for comparisons)")
    v.add_argument("--seed-list", default=None, help="comma-separated random seed indices to run (others skipped)")
    v.add_argument("--triangular", action="store_true", help="add a triangular-lattice vortex seed")
    v.add_argument("--coarse-tol", type=float, default=1e-4, help="residual tolerance of the coarse stage")
    v.add_argument("--coarse-max-iter", type=int, default=20000)
    v.add_argument("--preconditioner", choices=["kinetic", "combined"], default="combined")
    v.add_argument("--no-reuse", action="store_true", help="re-evaluate E and H psi at every line-search point")
    v.add_argument("--max-angle", type=float, default=0.05, help="step-angle cap of the minimizer (rad)")
    v.add_argument("--structure-stop", action="store_true",
                   help="stop each rotating state once vortices and energy no longer change (StructureMonitor)")
    lp = sub.add_parser("lattice-plot")
    lp.add_argument("inputs", nargs="+", help="lattice run ids")
    lp.add_argument("--output", type=Path, default=ROOT / "docs" / "figures" / "vortex_lattice.png")
    f = sub.add_parser("plot")
    f.add_argument("inputs", nargs="+", help="states run ids or JSON files (one eps each)")
    f.add_argument("--output", type=Path, default=ROOT / "docs" / "figures" / "supersolid_rotation.png")
    args = ap.parse_args()
    with dipgpe.runs.Run(f"supersolid_rotation_{args.cmd}", vars(args)) as run:
        if args.cmd == "plot":
            return plot(args, run)
        if args.cmd == "droplets":
            return droplet_robustness(args, run)
        if args.cmd == "lattice":
            return vortex_lattice(args, run)
        if args.cmd == "lattice-plot":
            return lattice_plot(args, run)
        return states(args, run)


def droplet_robustness(args, run):
    """Is the three-droplet triangle the ground state? Different noise seeds, a finer
    grid, and seeds with 2 or 4 droplets; energies, droplet radii, angles, spacings."""
    rows = []
    cases = [(args.n, s_, "noise") for s_ in (1, 2, 3)] + [(args.n_fine, 1, "noise")] + \
            [(args.n, k, f"{k}-droplet") for k in (2, 4)]
    for n, seed, kind in cases:
        grid = make_grid(n, args.L)
        if kind == "noise":
            psi0 = seed_state(grid, args.N, seed=seed)
        else:
            x, y, z = grid.x64
            f = sum(torch.exp(-((x - 1.7 * math.cos(2 * math.pi * j / seed)) ** 2
                                + (y - 1.7 * math.sin(2 * math.pi * j / seed)) ** 2) / 0.5 - z * z / 2)
                    for j in range(seed))
            psi0 = dipgpe.normalize(grid, f.to(grid.dtype), args.N)
        model = make_model(grid, args.eps)
        psi, info = dipgpe.ground_state(model, psi0, tol=1e-8, max_iter=100000)
        pos, _ = droplets(grid, column(grid, psi))
        ang = sorted(math.degrees(math.atan2(p_[1], p_[0])) % 360 for p_ in pos.tolist())
        d = torch.cdist(pos, pos)
        row = {"grid": n, "seed": seed, "kind": kind, "energy_per_atom": float(dipgpe.energy(model, psi)) / args.N,
               "droplets": len(pos), "radii": [math.hypot(*p_) for p_ in pos.tolist()], "angles_deg": ang,
               "spacings": sorted({round(float(v), 4) for v in d[d > 0]}), "iterations": info["iterations"]}
        rows.append(row)
        print(f"grid {n}^3, {kind} seed {seed}: E/N = {row['energy_per_atom']:.6f}, droplets {row['droplets']}, "
              f"radii {[round(r, 2) for r in row['radii']]}, angles {[round(a) for a in ang]}", flush=True)
    run.save_json("droplet_robustness.json", {"eps": args.eps, "N": args.N, "rows": rows})
    run.result(energies={f"{r['kind']}_{r['seed']}_n{r['grid']}": r["energy_per_atom"] for r in rows},
               droplets={f"{r['kind']}_{r['seed']}_n{r['grid']}": r["droplets"] for r in rows})


def imprint(grid, psi, positions):
    """psi times exp(i sum arg(r - r_j)) for straight vortex lines along z at positions."""
    x, y, _ = grid.x64
    phase = torch.zeros(grid.shape, dtype=torch.float64, device=grid.device)
    for px, py in positions:
        phase = phase + torch.atan2(y - py, x - px)
    return psi * torch.exp(1j * phase).to(grid.dtype)


def lattice_analysis(grid, psi, radius):
    """Vortices in the z = 0 plane, droplets, and how the vortices sit in the crystal."""
    pos, q = cloud_vortices(grid, psi, radius)
    n2 = column(grid, psi)
    drops, _ = droplets(grid, n2)
    L = grid.length[0]
    n = grid.shape[0]
    out = {"vortices": [], "droplets": drops.tolist(), "charges": q.tolist()}
    r = pos.pow(2).sum(1).sqrt()
    bulk = r < 0.6 * radius
    if len(pos) > 1:
        d = torch.cdist(pos, pos) + 1e9 * torch.eye(len(pos), dtype=pos.dtype)
        nn = d.min(1).values
        coord = ((d < 1.25 * nn[:, None]).sum(1)).tolist()
    else:
        nn, coord = torch.full((len(pos),), float("nan")), [0] * len(pos)
    for i, (p_, qq) in enumerate(zip(pos.tolist(), q.tolist())):
        ix = int(round((p_[0] + L / 2) / grid.dx[0])) % n
        iy = int(round((p_[1] + L / 2) / grid.dx[1])) % n
        rec = {"x": p_[0], "y": p_[1], "charge": int(qq), "bulk": bool(bulk[i]), "nn_distance": float(nn[i]),
               "coordination": int(coord[i]), "rel_column_density": float(n2[ix, iy] / n2.max())}
        if len(drops) >= 3:
            dd = ((drops - torch.tensor(p_)) ** 2).sum(1).sqrt().sort().values[:3]
            rec["three_nearest_droplets"] = dd.tolist()
            rec["interstitial_spread"] = float((dd.max() - dd.min()) / dd.mean())   # 0: centroid of a triangle
        out["vortices"].append(rec)
    bulk_recs = [v for v in out["vortices"] if v["bulk"]]
    out["n_vortices"] = len(pos)
    out["net_charge"] = int(q.sum()) if len(q) else 0
    out["bulk_mean_coordination"] = (sum(v["coordination"] for v in bulk_recs) / len(bulk_recs)) if bulk_recs else None
    out["mean_rel_density_at_vortices"] = (sum(v["rel_column_density"] for v in out["vortices"]) / len(pos)) if len(pos) else None
    return out, n2


def vortex_lattice(args, run):
    """Rotating ground states with many vortices: the lowest rotating-frame energy among
    several seeds (random vortex imprints at the Feynman density, and continuation in Omega).
    Results and states (complex64) are saved after every Omega; ``--start-from`` continues
    from another lattice run's saved states."""
    grid = make_grid(args.n, args.L, nz=args.nz, Lz=args.Lz)
    t0 = time.time()
    start = None
    if args.start_from:                                  # continue from a previous lattice run's saved states
        src = dipgpe.runs.resolve(args.start_from)
        saved = sorted((src / "data").glob("psi_omega_*.pt"), key=lambda f: float(f.stem.split("_")[-1]))
        psi0 = torch.load(src / "data" / "psi_omega_0.0.pt").to(grid.device, grid.dtype)
        start = torch.load(saved[-1]).to(grid.device, grid.dtype)
        print(f"start from {src.name}: Omega = 0 and Omega = {saved[-1].stem.split('_')[-1]} states", flush=True)
    else:
        psi0, info0 = solve(args, grid, args.eps, 0.0, seed_state(grid, args.N, width=args.width, seed=args.seed))
        print(f"  Omega = 0 stages: {info0['stages']}", flush=True)
    torch.save(psi0.to(torch.complex64).cpu(), run.data("psi_omega_0.0.pt"))
    r2 = (grid.x64[0] ** 2 + grid.x64[1] ** 2).expand(grid.shape)
    rms = math.sqrt(float(((psi0.abs() ** 2) * r2).sum() / (psi0.abs() ** 2).sum()))
    a0, n2_0 = lattice_analysis(grid, psi0, 2.5 * rms)
    print(f"eps = {args.eps}, N = {args.N}: Omega = 0 droplets {len(a0['droplets'])}, rms radius {rms:.2f} l "
          f"({time.time() - t0:.0f} s)", flush=True)
    rows, fields = [], {"omega_0": {"n2": n2_0.cpu()}}
    prev = start if start is not None else psi0

    def save():                                          # after every Omega, so a stopped run keeps its results
        run.save_json("lattice.json", {"eps": args.eps, "N": args.N, "grid": [args.n, args.L], "omega_0": a0,
                                       "rows": rows, "start_from": args.start_from})
        torch.save(fields, run.data("fields.pt"))
    save()
    gen = torch.Generator().manual_seed(args.seed)
    for om in [float(o) for o in args.omegas.split(",")]:
        model = make_model(grid, args.eps, om)
        R = 1.4 * rms / (1 - om * om) ** 0.5                     # rough radius of the rotating cloud
        n_v = max(1, round(om * (0.8 * R) ** 2))                 # Feynman: Omega / pi vortices per area
        cands = []
        seeds = [] if args.no_continuation else [("continuation", prev)]
        for k in range(args.seeds):
            rr = 0.8 * R * torch.sqrt(torch.rand(n_v, generator=gen, dtype=torch.float64))
            th = 2 * math.pi * torch.rand(n_v, generator=gen, dtype=torch.float64)
            wanted = ([args.only_seed] if args.only_seed is not None else
                      [int(v) for v in args.seed_list.split(",")] if args.seed_list else None)
            if wanted is not None and k not in wanted:
                continue                                 # draw the numbers anyway: seeds stay reproducible
            seeds.append((f"random_{k}", imprint(grid, psi0, list(zip((rr * th.cos()).tolist(), (rr * th.sin()).tolist())))))
        if args.triangular:                              # Abrikosov-like start: triangular lattice at the Feynman density
            spacing = math.sqrt(2 * math.pi / (math.sqrt(3) * om))
            pts = []
            m = int(R / spacing) + 2
            for i in range(-m, m + 1):
                for j in range(-m, m + 1):
                    px, py = spacing * (i + 0.5 * j), spacing * (math.sqrt(3) / 2) * j
                    if math.hypot(px, py) < 0.8 * R:
                        pts.append((px + 1e-3, py + 1e-3))   # avoid a core exactly on a grid symmetry point
            seeds.append(("triangular", imprint(grid, psi0, pts)))
        for label, seed_psi in seeds:
            t1 = time.time()
            psi, info = solve(args, grid, args.eps, om, seed_psi)
            if not info["converged"]:
                print(f"  (not converged: residual {float(info['residual'].max()):.2e} after {info['iterations']} it)",
                      flush=True)
            E = float(dipgpe.energy(model, psi)) / args.N                 # rotating-frame energy per atom
            Lz = float(dipgpe.angular_momentum(grid, psi)) / args.N
            cands.append((E, label, psi, Lz, info["stages"], time.time() - t1, bool(info["converged"])))
            torch.save(psi.to(torch.complex64).cpu(), run.data(f"candidate_omega_{om}_{label}.pt"))
            run.result(**{f"candidate_omega_{om}_{label}": {"E_rot_per_N": E, "Lz_per_N": Lz,
                                                              "converged": info["converged"],
                                                              "residual": float(info["residual"].max())}})
            print(f"  Omega = {om:.4f} {label:12s}: E_rot/N = {E:.6f}, Lz/N = {Lz:.3f} "
                  f"({time.time() - t1:.0f} s; " + ", ".join(f"{st['stage']} {st['iterations']} it {st['seconds']:.0f} s"
                                                         for st in info["stages"]) + ")", flush=True)
        # Converged candidates first: an unconverged energy is only an upper bound
        # of its own minimum, so it cannot rule that state out (or in).
        cands.sort(key=lambda c: (not c[6], c[0]))
        E, label, psi, Lz, _, _, ok = cands[0]
        if not ok:
            print(f"  WARNING: no candidate converged at Omega = {om:.4f}; best is provisional", flush=True)
        ana, n2 = lattice_analysis(grid, psi, R)
        rows.append({"omega": om, "best": label, "best_converged": ok, "E_rot_per_N": E, "Lz_per_N": Lz,
                     "candidates": [{"label": c[1], "E_rot_per_N": c[0], "Lz_per_N": c[3], "stages": c[4],
                                     "seconds": c[5], "converged": c[6]} for c in cands],
                     "feynman_estimate": n_v, **ana})
        fields[f"omega_{om}"] = {"n2": n2.cpu(), "phase": torch.angle(psi[:, :, grid.shape[2] // 2]).cpu()}
        print(f"Omega = {om:.4f}: best {label}, vortices {ana['n_vortices']} (net charge {ana['net_charge']}), "
              f"droplets {len(ana['droplets'])}, bulk coordination {ana['bulk_mean_coordination']}, "
              f"mean n/n_max at vortices {ana['mean_rel_density_at_vortices']}", flush=True)
        prev = psi
        torch.save(psi.to(torch.complex64).cpu(), run.data(f"psi_omega_{om}.pt"))
        save()
        run.result(**{f"omega_{r['omega']}": {"vortices": r["n_vortices"], "coordination": r["bulk_mean_coordination"],
                                              "droplets": len(r["droplets"])} for r in rows})


def lattice_plot(args, run):
    """Column densities with vortices (circles) and droplets (crosses) for lattice runs."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    runs_ = []
    for ref in args.inputs:
        path = dipgpe.runs.resolve(ref, "lattice.json")
        runs_.append((json.loads(path.read_text()), torch.load(path.parent / "data" / "fields.pt")))
    ncol = 1 + max(len(r["rows"]) for r, _ in runs_)
    fig, axes = plt.subplots(len(runs_), ncol, figsize=(3.6 * ncol, 3.8 * len(runs_)), squeeze=False,
                             constrained_layout=True)
    for i, (res, fields) in enumerate(runs_):
        n, L = res["grid"]
        ext = [-L / 2, L / 2, -L / 2, L / 2]
        panels = [("omega_0", 0.0, res["omega_0"])] + [(f"omega_{r['omega']}", r["omega"], r) for r in res["rows"]]
        win = max(6.0, max(math.hypot(*d) for r in [res["omega_0"]] + res["rows"] for d in r["droplets"]) + 3
                  if any(r["droplets"] for r in [res["omega_0"]] + res["rows"]) else 8.0)
        for j, (key, om, r) in enumerate(panels):
            ax = axes[i, j]
            ax.imshow(fields[key]["n2"].T, origin="lower", extent=ext, cmap="viridis")
            for v in r.get("vortices", []):
                ax.plot(v["x"], v["y"], "o", mfc="none", mec="w" if v["charge"] > 0 else "r", ms=6, mew=1.2)
            for d in r["droplets"]:
                ax.plot(d[0], d[1], "+", color="orange", ms=5)
            ax.set_xlim(-win, win); ax.set_ylim(-win, win)
            coord = r.get("bulk_mean_coordination")
            ax.set_title(f"eps_dd {res['eps']}, Omega = {om:.3f} w_x\n{len(r.get('vortices', []))} vortices"
                         + (f", bulk coordination {coord:.1f}" if coord else ""), fontsize=8)
            ax.set_xlabel("x (l)"); ax.set_ylabel("y (l)")
        for j in range(len(panels), ncol):
            axes[i, j].axis("off")
    fig.suptitle(f"164Dy, N = {runs_[0][0]['N']}, omega = 2 pi x (60, 60, 120) Hz; circles: vortices, +: droplets")
    out = run.file("vortex_lattice.png")
    fig.savefig(out, dpi=90)
    if args.output:
        fig.savefig(args.output, dpi=90)
    print(f"wrote {out} and {args.output}")


def load_states(ref):
    """(rows, fields) of a states run id or a JSON path (fields from the .pt beside it)."""
    path = dipgpe.runs.resolve(ref, "states.json") if not str(ref).endswith(".json") else Path(ref)
    pt = path.parent / "data" / "fields.pt"
    return json.loads(path.read_text())["rows"], torch.load(pt if pt.exists() else path.with_suffix(".pt"))


def states(args, run):
    rows, fields = [], {}
    for eps in [float(e) for e in args.eps.split(",")]:
        r, t = run_eps(eps, args.n, args.L, args.N, [float(o) for o in args.omegas.split(",")])
        rows.append(r)
        fields[str(eps)] = t
        vs = ", ".join(f"({v['x']:+.2f},{v['y']:+.2f}) q={v['charge']:+d} n/n_max={v['rel_to_peak']:.3f} "
                       f"d_drop={v['nearest_droplet']:.2f}" for v in r["vortices_shown"])
        for b in r["branches"]:
            print(f"    {b['branch']:6s} Omega = {b['omega']:.3f}: L/N = {b['L_per_N']:.4f}, "
                  f"E_rot/N = {b['E_rot_per_N']:.6f}, vortex charges {b['vortex_charges']}", flush=True)
        print(f"eps = {eps} (a_s = {r['a_s_bohr']:.2f} a0): droplets {r['droplets']} (spacing {r['droplet_spacing']:.2f} l), "
              f"f_NCRI = {r['f_ncri']:.4f}, kappa = {r['kappa']}, Omega_c = {r['omega_c']} omega_x, "
              f"vortices [{vs}]  [{r['seconds']:.0f} s]", flush=True)
    output = run.save_json("states.json", {"rows": rows}, also=args.output)
    torch.save(fields, run.data("fields.pt"))
    if args.output:
        torch.save(fields, Path(args.output).with_suffix(".pt"))
    run.result(**{str(r["eps"]): {k: r[k] for k in ("droplets", "f_ncri", "kappa", "omega_c")} for r in rows})
    print(f"wrote {output}")


if __name__ == "__main__":
    main()
