<div align="center">

# DipGPE

**A GPU pseudo-spectral Python solver for 1D / 2D / 3D extended Gross–Pitaevskii equations on PyTorch.**

[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776ab.svg)](pyproject.toml)
[![PyTorch CUDA/CPU](https://img.shields.io/badge/PyTorch-CUDA%20%7C%20CPU-ee4c2c.svg)](pyproject.toml)
[![License: GPL v3](https://img.shields.io/badge/License-GPLv3-blue.svg)](LICENSE)
[![Docs & Theory](https://img.shields.io/badge/Docs-%26%20Theory-0891b2.svg)](https://kuchris.github.io/dipgpe-py/)
[![Examples](https://img.shields.io/badge/Examples-12%20GPU%20Recipes-10b981.svg)](https://kuchris.github.io/dipgpe-py/examples.html)
[![Cite](https://img.shields.io/badge/Cite-CITATION.cff-6366f1.svg)](#citing-and-licence)

[Website & Theory Guide](https://kuchris.github.io/dipgpe-py/) · [Examples Gallery](https://kuchris.github.io/dipgpe-py/examples.html) · [User Guide](docs/USER_GUIDE.md) · [Install](#install) · [Cite](#citing-and-licence)

<br />

<img src="docs/assets/results/ex08_rot_supersolid.png" alt="3D rotating 164Dy dipolar supersolid hosting 5 quantized interstitial vortices" width="840" />

<sub><em>3D pancake <sup>164</sup>Dy dipolar supersolid (&epsilon;<sub>dd</sub> = 1.404, N = 40&thinsp;000, cylindrical dipolar cut-off): non-rotating 3-droplet ground state (f<sub>NCRI</sub> = 0.905) and rotating &Omega; = 0.45 state hosting 5 quantized +1 vortices pinned in the low-density interstitials.</em></sub>

</div>

---

- **Real-time dynamics**: Strang (2nd-order) and Yoshida (4th-order) split-step schemes,
  time-dependent potentials/ramps, exact rotating frame (`−Ω L_z`), three-body loss, and batched fields; on CUDA
  the pointwise work of each substep is one fused kernel (`dipgpe.kernels`).
- **Ground states & saddle barriers**: Riemannian preconditioned nonlinear conjugate gradient on
  the norm sphere (`ground_state`, 16×–91× faster than imaginary time while keeping metastable states),
  upwind string minimum energy paths (`mep.string_method`), and Newton–MINRES saddle refinement (`mep.refine_saddle`).
- **Dipolar & LHY physics**: contact, dipolar (spherical, tube, cylindrical, and quasi-2D cut-offs), and
  Lee–Huang–Yang quantum-fluctuation terms for quantum droplets and dipolar supersolids.
- **Spectra, vortices & turbulence**: matrix-free Bloch Bogoliubov–de Gennes spectra (`bdg.bogoliubov`),
  Leggett phase-twist superfluid fraction, NCRI, 2D/3D quantized vortex tracking, and Helmholtz kinetic-energy spectra.
- **Finite temperature**: full microscopic SPGPE (growth `γ` + norm-conserving `1/|k|` scattering `ε` with strict nonlinear Gibbs detailed balance), Bose-calibrated coloured noise, modal HFB–Popov (`hfb.hfb_popov`), and 3D dipolar `ThermalFluctuation`.
- **Provenance & live viewer**: every run records command, parameters, commit, environment,
  results and checksums (`dipgpe.runs`), with live 2D/3D browser playback (`dipgpe.live`).

## Visual highlights

<table>
  <tr>
    <td align="center" width="50%">
      <a href="https://kuchris.github.io/dipgpe-py/examples.html#tube-supersolid-twist">
        <img src="docs/assets/results/ex07_tube_supersolid.png" alt="164Dy tube supersolid" width="100%" />
      </a>
      <br /><sub><strong><sup>164</sup>Dy Tube Supersolid</strong> &amp; Leggett Superfluid Fraction (<em>f<sub>s</sub></em> = 0.672)</sub>
    </td>
    <td align="center" width="50%">
      <a href="https://kuchris.github.io/dipgpe-py/examples.html#vortex-reconnection-3d">
        <img src="docs/assets/results/ex06_rings3d.png" alt="3D vortex ring reconnection" width="100%" />
      </a>
      <br /><sub><strong>3D Vortex Ring Reconnection</strong> (128&sup3; GPU filament tracking)</sub>
    </td>
  </tr>
  <tr>
    <td align="center" width="50%">
      <a href="https://kuchris.github.io/dipgpe-py/examples.html#quantum-turbulence-2d">
        <img src="docs/assets/results/ex05_turbulence2d.png" alt="2D quantum turbulence and Helmholtz spectra" width="100%" />
      </a>
      <br /><sub><strong>2D Quantum Turbulence</strong> &amp; Helmholtz Spectra (<em>k</em><sup>&minus;3</sup> core tail)</sub>
    </td>
    <td align="center" width="50%">
      <a href="https://kuchris.github.io/dipgpe-py/examples.html#finite-t-hfb-popov-and-thermal-lhy">
        <img src="docs/assets/results/ex12_hfb_thermal.png" alt="Finite-T HFB-Popov bimodal condensate and thermal halo" width="100%" />
      </a>
      <br /><sub><strong>Finite-<em>T</em> HFB&ndash;Popov</strong> Bimodal Halo &amp; Dipolar Thermal LHY</sub>
    </td>
  </tr>
</table>

<p align="center">
  <a href="https://kuchris.github.io/dipgpe-py/examples.html"><strong>Browse all 12 GPU-verified examples with plots &amp; code &rarr;</strong></a>
</p>

## Package layout

| Path | Contents |
|---|---|
| `src/dipgpe/grid.py` | `Grid`: uniform periodic grid, wavenumbers, FFTs, integrals |
| `src/dipgpe/terms.py` | `Potential`, `Contact`, `Dipolar`, `LHY`, `Rotation`, `Twist`, helpers |
| `src/dipgpe/model.py` | `GPE`: a grid plus terms |
| `src/dipgpe/stepper.py` | `SplitStep`, schemes, `max_stable_dt` |
| `src/dipgpe/minimize.py` | `ground_state` (preconditioned conjugate gradient) |
| `src/dipgpe/bdg.py` | `bogoliubov` (Bogoliubov–de Gennes spectra), `constrained_hessian` (Morse index) |
| `src/dipgpe/mep.py` | `string_method` (minimum energy paths at fixed norm), `refine_saddle` (Newton for saddle points, fixed N or μ, linear constraints), `break_symmetry` (symmetry-broken saddles) |
| `src/dipgpe/bath.py`, `thermal_noise.py`, `noise.py` | Full SPGPE (growth $\gamma$ + scattering $\varepsilon$), coloured Bose noise, truncated Wigner |
| `src/dipgpe/hfb.py` | finite-$T$ HFB–Popov (`hfb_popov`), semiclassical tail, 3D dipolar `ThermalFluctuation` |
| `src/dipgpe/diagnostics.py`, `fields.py`, `vortices.py`, `spectra.py` | observables, initial states, vortex finding, energy spectra |
| `src/dipgpe/units.py` | SI ↔ oscillator units |
| `src/dipgpe/runs.py`, `live.py`, `viewer/` | run records, live progress viewer |
| `tests/` | physics gates and unit tests (`uv run pytest`) |
| `examples/` | sample test run, turbulence, vortex shedding, 3D reconnection |
| `benchmarks/` | throughput and physics benchmark scripts |

## Install

**Quick install via `pip`** (if you already have PyTorch installed, or on Linux with CUDA):

```bash
pip install git+https://github.com/kuchris/dipgpe-py.git
```

**Full setup with CUDA 12.8 PyTorch, examples, and tests via [uv](https://docs.astral.sh/uv/)** (recommended on Windows/CUDA):

```bash
git clone https://github.com/kuchris/dipgpe-py.git
cd dipgpe-py
uv sync
```

`uv sync` creates `.venv` with Python 3.13, the CUDA 12.8 build of PyTorch (from
the PyTorch index in `pyproject.toml`), DipGPE in editable mode, and dev tools
(`pytest`, `matplotlib`). Run everything through `uv run`, e.g. `uv run pytest`.

## Example

```python
import torch, dipgpe

grid = dipgpe.Grid((256, 256), 16.0, dtype=torch.complex64, device="cuda")
model = dipgpe.GPE(grid, dipgpe.Potential(dipgpe.harmonic(grid)), dipgpe.Contact(100.0))

psi0 = dipgpe.normalize(grid, dipgpe.gaussian(grid, 0.0, 1.5))
psi, info = dipgpe.ground_state(model, psi0)                # energy minimization (CG)
psi = dipgpe.translate(grid, psi, (0.5, 0.0))                # displace: Kohn mode

dt = dipgpe.max_stable_dt(grid)                              # see "Time step" below
stepper = dipgpe.SplitStep(model, dt, keep_norm=True)        # real time, Strang
for _ in range(10):
    psi = stepper.evolve(psi, 100)
    print(dipgpe.center_of_mass(grid, psi).tolist(), float(dipgpe.energy(model, psi)))
```

Use `dipgpe.YOSHIDA4` as the scheme for fourth order in real time. Leading tensor
axes are batch/component axes: stacking several fields evolves them together.
Potentials may be time dependent (`dipgpe.Potential(lambda t: ...)`,
`dipgpe.gaussian_obstacle` for a moving stirrer).

2D vortex tools: `dipgpe.fields.imprint_vortices` / `random_vortices` /
`random_phase` build periodic initial states, `dipgpe.vortices.find_vortices`
locates vortices (charge and sub-cell position), and `dipgpe.spectra` gives the
incompressible / compressible / quantum-pressure energies and spectra. See
`examples/turbulence_2d.py` and `examples/vortex_shedding.py`.

Rotation and 3D vortices: add `dipgpe.Rotation(omega)` to a 2D/3D model for the
rotating frame (-Ω L_z, applied exactly inside the kinetic step);
`dipgpe.fields.imprint_vortex_rings` builds periodic vortex rings,
`dipgpe.vortices.find_vortex_points` finds where 3D vortex lines pierce the grid
plaquettes and `line_components` groups them into lines. See
`examples/vortex_reconnection_3d.py`.

Dipolar gases and quantum droplets: `dipgpe.Dipolar(grid, g_dd, direction, cutoff)`
adds the dipole-dipole interaction (FFT convolution; `cutoff="sphere"` for a
trapped cloud in a box at least twice its size, `"tube"` for a system periodic
along z with the interaction cut at transverse distance R), `dipgpe.LHY(gamma)` the
Lee-Huang-Yang term, with `dipgpe.lhy_coefficient(a_s, a_dd)`; `dipgpe.units` converts
SI parameters (Bohr radii, Hz, atoms per µm). `benchmarks/tube_supersolid.py`
computes the superfluid-to-supersolid transition of 164Dy in a tube.

## Sample test run

```bash
uv run python examples/sample_run.py
```

Five small checks (harmonic ground state, Kohn mode, Bogoliubov spectrum of a
uniform gas, cylindrical vs spherical dipolar cut-off, a 164Dy tube supersolid
cell) printed next to their references; expected output in
`examples/sample_run_expected.txt` (about 3 s on an RTX 5070 Ti).

## Watching a run live

Every long-running script takes `--live [PORT]` (default 8765): the examples
(`turbulence_2d`, `vortex_reconnection_3d`, `vortex_shedding`) and benchmarks
(`tube_supersolid`, `throughput`). Open http://localhost:8765 for
progress and ETA (simulation time, or tasks done), what the run is doing now,
the current step's numbers (e.g. a ground state's μ and convergence rate),
metric curves and a preview picture (2D field with vortices, or a 3D slice with
vortex lines), refreshed every 2 s. Previews render in a background thread
(the 4096² turbulence run took 85 s with it versus 94 s without). The server
stops with the run; `uv run python -m dipgpe.live serve results` shows every run
(dashboard, run view, compare view). Exports:
`uv run python -m dipgpe.live export results/<run> --html run.html --video run.gif --png run.png`
(the HTML is self-contained; MP4 needs ffmpeg on PATH; `--plane xz` or `yz` picks the mid-plane of 3D runs).
In your own scripts: `run = dipgpe.live.LiveRun(directory, title, total, port)`,
then `run.checkpoint(t, metrics, grid, psi)` for progress, `run.stage(text)` and
`run.report(metrics, grid, psi)` for the current step, and
`dipgpe.ground_state(..., live=run)` to watch the minimization converge.

## Run records

Every benchmark and example runs inside `dipgpe.runs.Run`, which creates a permanent
directory `runs/<YYYYMMDD-HHMMSS>_<name>/` (never overwritten) with the command,
parameters, git commit (plus `git.diff` if the tree was dirty), software and GPU
versions, wall time and status (`meta.json`), the key numbers (`result.json`),
the full console output (`log.txt`), small outputs and figures, large outputs in
`data/`, and a SHA256 `MANIFEST`; `runs/index.jsonl` lists all runs. Small files
are committed; `data/` and viewer frames stay local and are copied by the backup:

```bash
uv run python -m dipgpe.runs list
```

```bash
uv run python -m dipgpe.runs find tube_first_order density=700
```

```bash
uv run python -m dipgpe.runs backup D:/qs-runs-backup
```

(`QS_RUNS_BACKUP` sets the default backup destination.)
In your own scripts: `with dipgpe.runs.Run("name", vars(args)) as run:` and write to
`run.file(...)`, `run.data(...)`, `run.save_json(...)`, `run.result(...)`;
`run.live(...)` gives a live view inside the run.

## Time step

For nonlinear runs on a background density the split step is unstable once
the kinetic phase of the highest mode reaches ~π; in 2D on a square grid that
means dt < dx²/π. `dipgpe.max_stable_dt(grid)` returns a safe value and
`SplitStep` warns above it.

## Tests and benchmarks

```bash
uv run pytest              # fast suite (~30 s, parallelized; covers all modules)
uv run pytest --slow       # full physics validation suite (includes slow & GPU gates)
```

Physics gates run on CUDA when available; `QS_TEST_DEVICE=cpu` forces the CPU.
Targeting a specific file (e.g. `uv run pytest tests/test_vortex_lattice.py`)
runs its tests directly even if marked `slow`; pass `-n 0` to run serially.

```bash
uv run python benchmarks/throughput.py
```

## Precision

complex64 is the default for speed; validation also runs in complex128, which
is 3.5–7× slower on this consumer GPU. complex64 has two known limits:
single-precision cuFFT loses ~1e-7 to 4e-7 of the norm per step (remove it with
`keep_norm=True`), and round-off accumulates in neutral modes (soliton
position/phase), giving ~1e-3 relative error after ~1e4 steps.

## Citing and licence

If you use **DipGPE** in academic work, please cite it (you can also click GitHub's **"Cite this repository"** button in the right sidebar, backed by [CITATION.cff](CITATION.cff), or download `.bib` / `.ris` files from the [documentation website](https://kuchris.github.io/dipgpe-py/#citation)):

**BibTeX**

```bibtex
@software{Wong_DipGPE_2026,
  author  = {Wong, Wai Kui},
  title   = {{DipGPE}: a GPU pseudo-spectral solver for extended
             Gross--Pitaevskii equations},
  version = {0.1.0},
  year    = {2026},
  license = {GPL-3.0-or-later},
  url     = {https://github.com/kuchris/dipgpe-py},
  orcid   = {https://orcid.org/0009-0003-4244-809X}
}
```

**Plain text (APS / Phys. Rev.)**

> W. K. Wong, *DipGPE: a GPU pseudo-spectral solver for extended Gross–Pitaevskii equations*, v0.1.0 (2026), https://github.com/kuchris/dipgpe-py.

**Plain text (APA)**

> Wong, W. K. (2026). *DipGPE: a GPU pseudo-spectral solver for extended Gross–Pitaevskii equations* (Version 0.1.0) [Computer software]. https://github.com/kuchris/dipgpe-py

<details>
<summary><strong>RIS format (Zotero / EndNote / Mendeley)</strong></summary>

```ris
TY  - COMP
AU  - Wong, Wai Kui
TI  - DipGPE: a GPU pseudo-spectral solver for extended Gross-Pitaevskii equations
PY  - 2026
ET  - 0.1.0
UR  - https://github.com/kuchris/dipgpe-py
N1  - License: GPL-3.0-or-later; ORCID: https://orcid.org/0009-0003-4244-809X
ER  -
```

</details>

**Licence:** Released under the [GNU General Public License v3.0 (GPLv3)](LICENSE) — free to use, study, modify, and share; any distributed derivative works must remain open-source under GPLv3.
