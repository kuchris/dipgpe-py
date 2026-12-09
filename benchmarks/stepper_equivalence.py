"""Old-vs-new SplitStep: the current (fused-kernel) stepper against the frozen pre-fused one
(tests/reference_stepper.py, git tag stepper-pre-fused) on the models of
tests/test_reference_stepper.py, in complex64 and complex128.

Reported per model and dtype: the worst relative L2 difference over batch entries and the
smallest relative change of psi over the run (so the comparison is not of a state that did
not move). The test asserts the tolerances; this script records the numbers in a run.

Usage: uv run python benchmarks/stepper_equivalence.py [--device cuda]
"""

import argparse
import sys
import warnings
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tests"))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    import os
    os.environ["QS_TEST_DEVICE"] = args.device          # read by tests/util.py at import
    import dipgpe
    from test_reference_stepper import NAMES, compare
    warnings.simplefilter("ignore", RuntimeWarning)
    with dipgpe.runs.Run("stepper_equivalence", vars(args)) as run:
        rows = []
        for dtype in (torch.complex64, torch.complex128):
            for name in NAMES:
                diff, change = compare(name, dtype)
                label = str(dtype).removeprefix("torch.")
                rows.append({"model": name, "dtype": label, "rel_diff": diff, "min_change": change})
                print(f"{label:10s} {name:32s} rel diff {diff:.1e}   change {change:.2f}", flush=True)
        worst = {d: max(r["rel_diff"] for r in rows if r["dtype"] == d) for d in ("complex64", "complex128")}
        run.result(worst_rel_diff=worst)
        run.save_json("stepper_equivalence.json", {"device": args.device, "rows": rows})
        print(f"worst: {worst}")


if __name__ == "__main__":
    main()
