"""Step cost versus grid size: ms/step for a Strang step with trap + contact terms.

Also reports the step cost in units of one psi-sized device copy, a rough
memory-roofline yardstick: an FFT pair plus the pointwise local step cannot
cost less than a few copies. Desktop GPU load is not controlled; each value is
the median of repeated timings.

Usage:
  python benchmarks/throughput.py [--output results/throughput.json] [--live 8765]
"""

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import dipgpe  # noqa: E402

SHAPES = [(1 << 16,), (1 << 20,), (256, 256), (512, 512), (1024, 1024), (2048, 2048),
          (4096, 4096), (8192, 8192), (64, 64, 64), (128, 128, 128), (256, 256, 256),
          (384, 384, 384), (512, 512, 512)]


def timed(fn, n, repeat):
    times = []
    for _ in range(repeat):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(n):
            fn()
        torch.cuda.synchronize()
        times.append((time.perf_counter() - t0) / n)
    return statistics.median(times)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--output", type=Path, default=None, help="extra copy of the result JSON (the run directory always keeps one)")
    ap.add_argument("--repeat", type=int, default=5)
    ap.add_argument("--live", type=int, nargs="?", const=8765, default=None, metavar="PORT",
                    help="serve live progress and previews at http://localhost:PORT")
    args = ap.parse_args()
    with dipgpe.runs.Run("throughput", vars(args)) as run:
        return _run(args, run)


def _run(args, run):

    free = torch.cuda.mem_get_info()[0]
    rows = []
    live = None
    if args.live is not None:
        live = run.live("step throughput", 2 * len(SHAPES), args.live,
                       progress_label="configs done", params=vars(args))
        print(f"live view: {live.url}")
    done = 0
    print(f"{torch.cuda.get_device_name(0)}, torch {torch.__version__}")
    print(f"{'shape':>18s} {'dtype':>10s} {'ms/step':>10s} {'ns/point':>9s} {'copies':>7s}")
    for shape in SHAPES:
        for dtype in (torch.complex64, torch.complex128):
            done += 1
            if live is not None:
                live.stage(f"{shape} {str(dtype).removeprefix('torch.')}")
            points = 1
            for n in shape:
                points *= n
            itemsize = 8 if dtype == torch.complex64 else 16
            # psi, FFT output, kinetic factor, potential, temporaries: stay well inside memory.
            if 8 * points * itemsize > 0.8 * free:
                continue
            grid = dipgpe.Grid(shape, 20.0, dtype=dtype, device="cuda")
            stepper = dipgpe.SplitStep(dipgpe.GPE(grid, dipgpe.Potential(dipgpe.harmonic(grid)), dipgpe.Contact(100.0)), 1e-3)
            state = {"psi": dipgpe.normalize(grid, dipgpe.gaussian(grid, 0.0, 2.0))}
            n = max(3, min(200, int(2e8 // points)))

            def step_once():
                state["psi"] = stepper.evolve(state["psi"], n)

            step_once()
            t_step = timed(step_once, 1, args.repeat) / n
            copy_dst = torch.empty_like(state["psi"])
            t_copy = timed(lambda: copy_dst.copy_(state["psi"]), n, args.repeat)
            row = {"shape": list(shape), "dtype": str(dtype).removeprefix("torch."),
                   "ms_per_step": 1e3 * t_step, "ns_per_point": 1e9 * t_step / points,
                   "step_in_copies": t_step / t_copy}
            rows.append(row)
            print(f"{str(shape):>18s} {row['dtype']:>10s} {row['ms_per_step']:10.3f} "
                  f"{row['ns_per_point']:9.3f} {row['step_in_copies']:7.1f}")
            if live is not None:
                live.checkpoint(done, {"ns_per_point": row["ns_per_point"], "step_in_copies": row["step_in_copies"]})
            del grid, stepper, state, copy_dst
            torch.cuda.empty_cache()

    result = {"environment": {"gpu": torch.cuda.get_device_name(0), "torch": torch.__version__,
                              "repeat": args.repeat, "note": "evolve(psi, n): merged Strang "
                              "half-steps, one FFT pair per step; desktop load not controlled"},
              "rows": rows}
    output = run.save_json("throughput.json", result, also=args.output)
    if live is not None:
        live.close()
    print(f"wrote {output}")


if __name__ == "__main__":
    main()
