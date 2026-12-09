"""Gate: static ingredients of double sound in the 164Dy tube supersolid (n = 2500/um).

benchmarks/tube_double_sound.py computes the generalized elastic parameters
and the hydrodynamic speeds of sound of Platt, Baillie & Blakie
(arXiv:2403.19151, Eqs. 8-20, quoted in the benchmark). The superfluid fraction
from a phase twist (dipgpe.Twist) must lie between Leggett's bounds, which the
literature reports to be within ~1% of each other for this system; the speed
from the relaxed-lattice compressibility must lie between the two branches
(Blakie et al., arXiv:2306.04794). Reference values (dx 0.25 and 0.125 agree to
4 digits; finite-difference step 0.01 vs 0.005 changes c- by < 0.3%):
a_s = 91.0 a0: a0 = 4.4726 l, f_s = 0.6755, c+ = 2.1188, c- = 0.9380;
a_s = 92.6 a0 (uniform superfluid): c = 1.9986 (oscillator units).
"""

import sys
from pathlib import Path

import pytest

from util import DEVICE

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))
from tube_double_sound import static_point  # noqa: E402


@pytest.mark.gpu
@pytest.mark.slow
@pytest.mark.skipif(DEVICE != "cuda", reason="3D tube states need the GPU for reasonable runtime")
def test_supersolid_elastic_parameters_and_speeds():
    r = static_point(91.0, dx=0.25, delta=0.01, guess=4.4)
    assert r["phase"] == "supersolid"
    assert r["f_s_lower"] <= r["f_s_twist"] <= r["f_s_upper"]
    assert r["f_s_upper"] - r["f_s_lower"] < 0.02
    assert abs(r["a0"] - 4.4726) < 2e-3
    assert abs(r["c_plus"] / 2.1188 - 1) < 3e-3 and abs(r["c_minus"] / 0.9380 - 1) < 3e-3
    assert r["c_minus"] < r["c_k"] < r["c_plus"]
    sf = static_point(92.6, dx=0.25, delta=0.01, guess=4.4)
    assert sf["phase"] == "superfluid" and abs(sf["c"] / 1.9986 - 1) < 1e-3
