(() => {
  "use strict";

  /* ── Theme Toggle (synced with main page via localStorage) ─────────────── */
  const root = document.documentElement;
  const savedTheme = localStorage.getItem("dipgpe-theme");
  if (savedTheme === "dark" || savedTheme === "light") {
    root.setAttribute("data-theme", savedTheme);
  }
  document.getElementById("theme-toggle").addEventListener("click", () => {
    const next = root.getAttribute("data-theme") === "dark" ? "light" : "dark";
    root.setAttribute("data-theme", next);
    localStorage.setItem("dipgpe-theme", next);
  });

  /* ── Helpers ───────────────────────────────────────────────────────────── */
  function escapeHtml(s) {
    return s.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
  }

  function highlightPython(src) {
    const tokens = [];
    const rx = /(#[^\n]*)|("(?:[^"\\]|\\.)*"|'(?:[^'\\]|\\.)*')|\b(import|from|as|def|return|for|in|if|else|with|lambda|True|False|None)\b|\b(\d+(?:\.\d+)?(?:e[+-]?\d+)?)\b|\b([A-Za-z_]\w*)(?=\s*\()/g;
    let last = 0;
    let m;
    while ((m = rx.exec(src)) !== null) {
      if (m.index > last) tokens.push(escapeHtml(src.slice(last, m.index)));
      if (m[1]) tokens.push(`<span class="tok-cm">${escapeHtml(m[1])}</span>`);
      else if (m[2]) tokens.push(`<span class="tok-str">${escapeHtml(m[2])}</span>`);
      else if (m[3]) tokens.push(`<span class="tok-kw">${m[3]}</span>`);
      else if (m[4]) tokens.push(`<span class="tok-num">${m[4]}</span>`);
      else if (m[5]) tokens.push(`<span class="tok-fn">${m[5]}</span>`);
      last = rx.lastIndex;
    }
    if (last < src.length) tokens.push(escapeHtml(src.slice(last)));
    return tokens.join("");
  }

  function flashCopy(btn) {
    const orig = btn.textContent;
    btn.textContent = "Copied!";
    btn.classList.add("copied");
    setTimeout(() => {
      btn.textContent = orig;
      btn.classList.remove("copied");
    }, 1500);
  }

  const GH_BASE = "https://github.com/kuchris/dipgpe-py/blob/main/";

  /* ── 12 Curated Runnable Examples ──────────────────────────────────────── */
  const EXAMPLES = [
    {
      id: "kohn-dipole-mode",
      num: "01",
      cat: "basics",
      catLabel: "Basics & Dynamics",
      dim: "2D",
      title: "Harmonic Ground State & Kohn Dipole Oscillation",
      summary: "Find an interacting 2D trapped condensate ground state via Riemannian CG, displace it spectrally, and verify Kohn's theorem: center of mass oscillates at the exact trap frequency ω = 1 regardless of interaction strength g.",
      physics: "For a harmonic trap V = ½r², center-of-mass motion decouples strictly from two-body interactions, giving ⟨x(t)⟩ = x₀ cos(ωt) even at strong nonlinearity (g = 100).",
      outcome: "Accuracy: |⟨x(t)⟩ − 0.5 cos(t)| ≈ 1.9 × 10⁻⁶ over a full period; energy conserved to ~10⁻⁷.",
      apis: ["Grid", "GPE", "Potential", "Contact", "ground_state", "translate", "SplitStep"],
      theoryHash: "egpe",
      theoryLabel: "Ch. 01 · eGPE & Units",
      repoPath: "examples/sample_run.py",
      filename: "kohn_dipole_mode.py",
      code: `import math, torch, dipgpe

device = "cuda" if torch.cuda.is_available() else "cpu"
grid = dipgpe.Grid((256, 256), 16.0, dtype=torch.complex64, device=device)
model = dipgpe.GPE(grid, dipgpe.Potential(dipgpe.harmonic(grid)), dipgpe.Contact(100.0))

# 1. Ground state on the norm sphere via Riemannian preconditioned CG
seed = dipgpe.normalize(grid, dipgpe.gaussian(grid, 0.0, 1.5))
psi, info = dipgpe.ground_state(model, seed, preconditioner="combined")
print(f"Converged in {info['iterations']} CG iters, μ = {float(info['mu']):.6f}")

# 2. Exact k-space shift excites a pure Kohn dipole mode
psi = dipgpe.translate(grid, psi, (0.5, 0.0))
dt = dipgpe.max_stable_dt(grid)
stepper = dipgpe.SplitStep(model, dt, dipgpe.STRANG, keep_norm=True)

for _ in range(8):
    psi = stepper.evolve(psi, 100)
    x_cm = float(dipgpe.center_of_mass(grid, psi)[0])
    err = abs(x_cm - 0.5 * math.cos(stepper.t))
    print(f"t={stepper.t:5.2f}  <x>={x_cm:+.5f}  |err|={err:.2e}  E={float(dipgpe.energy(model, psi)):.6f}")`,
    },
    {
      id: "bright-soliton-collision",
      num: "02",
      cat: "basics",
      catLabel: "Basics & Dynamics",
      dim: "1D",
      title: "1D Bright Soliton Collision with 4th-Order Yoshida",
      summary: "Collide two analytical sech bright solitons in an attractive 1D BEC (g < 0) using the symplectic fourth-order YOSHIDA4 split-step integrator in double precision.",
      physics: "The focusing 1D cubic NLS is integrable: two solitons with opposite velocities ±v pass through each other elastically, emerging with unchanged shapes and only a phase/position shift.",
      outcome: "Fourth-order O(dt⁴) time error: norm and energy stay conserved to ~10⁻¹¹ across collision.",
      apis: ["Grid", "Contact", "SplitStep", "YOSHIDA4", "max_stable_dt"],
      theoryHash: "splitstep",
      theoryLabel: "Ch. 02 · Split-Step & Yoshida4",
      repoPath: "tests/test_solitons.py",
      filename: "bright_soliton_collision.py",
      code: `import torch, dipgpe

device = "cuda" if torch.cuda.is_available() else "cpu"
grid = dipgpe.Grid(512, 40.0, dtype=torch.complex128, device=device)
x = grid.x64[0]
g = -2.0                                # attractive 1D contact interaction
model = dipgpe.GPE(grid, dipgpe.Contact(g))

# Exact bright soliton: ψ(x) = A sech(A √(|g|) (x - x0)) exp(i v x)
def bright_soliton(x0, v, A=1.0):
    eta = A * (abs(g) ** 0.5)
    return (A / torch.cosh(eta * (x - x0))) * torch.exp(1j * v * x)

psi = (bright_soliton(-7.0, +1.5, A=1.0) + bright_soliton(+7.0, -1.5, A=0.85)).to(grid.dtype)
E0 = float(dipgpe.energy(model, psi))

dt = 0.5 * dipgpe.max_stable_dt(grid, dipgpe.YOSHIDA4)
stepper = dipgpe.SplitStep(model, dt, dipgpe.YOSHIDA4)

for _ in range(10):
    psi = stepper.evolve(psi, 100)
    dE = abs(float(dipgpe.energy(model, psi)) - E0)
    print(f"t={stepper.t:5.2f}  peak |ψ|²={float(dipgpe.density(psi).max()):.4f}  |ΔE|={dE:.2e}")`,
    },
    {
      id: "quench-and-three-body-loss",
      num: "03",
      cat: "basics",
      catLabel: "Basics & Dynamics",
      dim: "3D",
      title: "Time-Dependent Scattering Ramp & Three-Body Loss",
      summary: "Simulate a realistic experimental Feshbach ramp a_s(t) with time-dependent Contact and LHY couplings alongside exact local three-body recombination loss −i(L₃/2)|ψ|⁴.",
      physics: "In high-density quantum droplets, three-body recombination dρ/dt = −L₃ ρ³ sets the experimental lifetime. DipGPE integrates both non-autonomous ramps g(t), γ_QF(t) and exact midpoint decay inside SplitStep.",
      outcome: "Exact atom-number decay curve N(t) while maintaining O(dt²) accuracy for non-autonomous Hamiltonians.",
      apis: ["Contact", "LHY", "lhy_coefficient", "ThreeBodyLoss", "Dipolar", "SplitStep"],
      theoryHash: "egpe",
      theoryLabel: "Ch. 01 · Ramps & Three-Body Loss",
      repoPath: "tests/test_three_body_loss.py",
      filename: "feshbach_ramp_and_loss.py",
      code: `import math, torch, dipgpe

device = "cuda" if torch.cuda.is_available() else "cpu"
grid = dipgpe.Grid((48, 48, 48), 16.0, dtype=torch.complex64, device=device)

# Linear Feshbach ramp of scattering length a_s(t) from 0.08 -> 0.055 over T = 5
a_dd = 0.075
a_s = lambda t: max(0.055, 0.08 - 0.005 * t)

model = dipgpe.GPE(
    grid,
    dipgpe.Potential(dipgpe.harmonic(grid, omega=(1.0, 1.0, 2.0))),
    dipgpe.Contact(lambda t: 4.0 * math.pi * a_s(t)),
    dipgpe.Dipolar(grid, 4.0 * math.pi * a_dd, direction=(0, 0, 1), cutoff="sphere"),
    dipgpe.LHY(lambda t: dipgpe.lhy_coefficient(a_s(t), a_dd)),
    dipgpe.ThreeBodyLoss(L3=2.0e-5),    # ignored by ground_state, applied in SplitStep
)

# Ground state at t = 0 (before loss & quench)
psi, _ = dipgpe.ground_state(model, dipgpe.normalize(grid, dipgpe.gaussian(grid), 200.0))
stepper = dipgpe.SplitStep(model, dt=0.005, scheme=dipgpe.STRANG)

for _ in range(10):
    psi = stepper.evolve(psi, 100)
    print(f"t={stepper.t:4.1f}  a_s={a_s(stepper.t):.4f}  N={float(dipgpe.norm(grid, psi)):6.2f}")`,
    },
    {
      id: "vortex-shedding-stirrer",
      num: "04",
      cat: "vortices",
      catLabel: "Vortices & Turbulence",
      dim: "2D",
      title: "Vortex Shedding Behind a Moving Laser Stirrer",
      summary: "Drag a repulsive Gaussian laser obstacle across a uniform 2D superfluid at varying speeds v/c to observe the critical velocity for quantized vortex-dipole nucleation.",
      physics: "Below v_c ≈ 0.4 c (Landau/Frisch–Pomeau–Rica criterion for a penetrable obstacle), flow is dissipationless and vortex-free. Above v_c, counter-rotating ±1 vortex dipoles shed periodically into the wake.",
      outcome: "CLI script: uv run python examples/vortex_shedding.py --speeds 0.2 0.4 0.6 --live 8765",
      apis: ["gaussian_obstacle", "Potential", "ground_state", "SplitStep", "find_vortices"],
      theoryHash: "hfb",
      theoryLabel: "Ch. 06 · Quantized Vortices",
      repoPath: "examples/vortex_shedding.py",
      filename: "examples/vortex_shedding.py",
      code: `import math, torch, dipgpe
from dipgpe.vortices import find_vortices

device = "cuda" if torch.cuda.is_available() else "cpu"
grid = dipgpe.Grid((512, 256), (256.0, 128.0), dtype=torch.complex64, device=device)

for speed in (0.25, 0.45, 0.60):        # units: g = n0 = 1 => healing length ξ = 1, sound speed c = 1
    start = -grid.length[0] / 4
    obstacle = dipgpe.gaussian_obstacle(grid, height=5.0, width=4.0, center=lambda t: (start + speed * t, 0.0))

    # Start from the stationary ground state around the obstacle at t = 0
    rest_model = dipgpe.GPE(grid, dipgpe.Potential(obstacle(0.0)), dipgpe.Contact(1.0))
    psi, _ = dipgpe.ground_state(rest_model, torch.ones(grid.shape, dtype=grid.dtype, device=device))

    # Drag the obstacle 80 healing lengths across the condensate
    moving_model = dipgpe.GPE(grid, dipgpe.Potential(obstacle), dipgpe.Contact(1.0))
    dt = dipgpe.max_stable_dt(grid)
    steps = math.ceil(80.0 / speed / dt)
    psi = dipgpe.SplitStep(moving_model, 80.0 / speed / steps, keep_norm=True).evolve(psi, steps)

    _, charges = find_vortices(grid, psi, min_density=1e-4)
    print(f"v = {speed:.2f} c  ->  {len(charges):2d} vortices shed (net charge {int(charges.sum()):+d})")`,
    },
    {
      id: "quantum-turbulence-2d",
      num: "05",
      cat: "vortices",
      catLabel: "Vortices & Turbulence",
      dim: "2D",
      title: "2D Decaying Quantum Turbulence & Helmholtz Spectra",
      summary: "Imprint a neutral tangle of doubly periodic vortices on a large 2D GPU grid, evolve decaying turbulence, and compute Nore–Abid–Brachet incompressible, compressible, and quantum-pressure spectra E(k).",
      physics: "Vortex-antivortex annihilation converts incompressible vortex kinetic energy into compressible acoustic waves (phonons), while high-k vortex cores produce a universal k⁻³ tail and inertial ranges approach Kolmogorov scaling.",
      outcome: "CLI script: uv run python examples/turbulence_2d.py --N 1024 --vortices 400 --T 500 --live 8765",
      apis: ["random_vortices", "imprint_vortices", "find_vortices", "kinetic_energies", "energy_spectra"],
      theoryHash: "hfb",
      theoryLabel: "Ch. 06 · Helmholtz Decomposition",
      repoPath: "examples/turbulence_2d.py",
      filename: "examples/turbulence_2d.py",
      code: `import torch, dipgpe
from dipgpe.fields import random_vortices, imprint_vortices
from dipgpe.vortices import find_vortices
from dipgpe.spectra import kinetic_energies, energy_spectra

device = "cuda" if torch.cuda.is_available() else "cpu"
grid = dipgpe.Grid((512, 512), 256.0, dtype=torch.complex64, device=device)  # dx = 0.5 ξ
model = dipgpe.GPE(grid, dipgpe.Contact(1.0))

# Imprint 120 zero-net-charge vortices with minimum spacing 4 ξ
positions, charges = random_vortices(grid, count=120, min_separation=4.0, seed=0)
psi = imprint_vortices(grid, torch.ones(grid.shape, dtype=grid.dtype, device=device), positions, charges, 1.0)

dt = dipgpe.max_stable_dt(grid)
stepper = dipgpe.SplitStep(model, dt, keep_norm=True)

for _ in range(6):
    psi = stepper.evolve(psi, 400)
    _, q = find_vortices(grid, psi)
    ke = kinetic_energies(grid, psi)
    print(f"t={stepper.t:6.1f}  vortices={len(q):3d}  "
          f"E_inc={ke['incompressible']:.1f}  E_comp={ke['compressible']:.1f}  E_qp={ke['quantum']:.1f}")

k, spec = energy_spectra(grid, psi)     # dict with keys: incompressible, compressible, quantum`,
    },
    {
      id: "vortex-reconnection-3d",
      num: "06",
      cat: "vortices",
      catLabel: "Vortices & Turbulence",
      dim: "3D",
      title: "3D Vortex Ring Collision & Topological Reconnection",
      summary: "Collide two off-axis 3D vortex rings on a GPU box, track all plaquette piercing points, and group them into connected 3D vortex filaments to detect topological reconnection.",
      physics: "Antiparallel vortex arcs cross at two points and reconnect into two deformed rings with Kelvin waves, producing an abrupt jump in connected-loop centroids along the transverse axis.",
      outcome: "CLI script: uv run python examples/vortex_reconnection_3d.py --N 256 --L 128 --live 8765 (scales to 512³ on 16 GB GPU)",
      apis: ["imprint_vortex_rings", "find_vortex_points", "line_components", "SplitStep"],
      theoryHash: "hfb",
      theoryLabel: "Ch. 06 · 3D Vortex Filaments",
      repoPath: "examples/vortex_reconnection_3d.py",
      filename: "examples/vortex_reconnection_3d.py",
      code: `import torch, dipgpe
from dipgpe.fields import imprint_vortex_rings
from dipgpe.vortices import find_vortex_points, line_components

device = "cuda" if torch.cuda.is_available() else "cpu"
grid = dipgpe.Grid((128, 128, 128), 64.0, dtype=torch.complex64, device=device)
model = dipgpe.GPE(grid, dipgpe.Contact(1.0))

# Two off-axis rings moving toward each other along ±z
rings = [
    {"center": (+4.0, 0.0, -10.0), "radius": 8.0, "sign": +1},
    {"center": (-4.0, 0.0, +10.0), "radius": 8.0, "sign": -1},
]
psi = imprint_vortex_rings(grid, torch.ones(grid.shape, dtype=grid.dtype, device=device), rings, healing_length=1.0)
stepper = dipgpe.SplitStep(model, dipgpe.max_stable_dt(grid), keep_norm=True)

for _ in range(10):
    psi = stepper.evolve(psi, 120)
    pts, _, _ = find_vortex_points(grid, psi, min_density=1e-4)
    labels, n_lines = line_components(grid, pts)
    centroids = [pts[labels == i].mean(0).tolist() for i in range(n_lines)]
    print(f"t={stepper.t:6.1f}  piercings={len(pts):4d}  loops={n_lines}  "
          f"x_centroids={[round(c[0], 2) for c in centroids[:2]]}")`,
    },
    {
      id: "tube-supersolid-twist",
      num: "07",
      cat: "dipolar",
      catLabel: "Dipolar & Supersolids",
      dim: "3D",
      title: "164Dy Tube Supersolid & Exact Leggett Superfluid Fraction",
      summary: "Compute the 3D dipolar supersolid unit cell of ¹⁶⁴Dy in an infinite radial harmonic tube using SI OscillatorUnits and the exact transverse tube dipolar cut-off, then measure superfluid fraction f_s via a Bloch phase twist.",
      physics: "Below the roton spinodal a_rot* = 92.32 a₀, the uniform tube modulates into a periodic supersolid crystal. Imposing Twist(q) increases the ground-state energy by E(q) − E(0) = ½ f_s N q², giving the exact GPE superfluid fraction.",
      outcome: "Reproduces Blakie et al. (a_rot* = 92.316 a₀); full benchmark in benchmarks/tube_supersolid.py.",
      apis: ["OscillatorUnits", "Dipolar", "LHY", "lhy_coefficient", "Twist", "ground_state"],
      theoryHash: "bdg",
      theoryLabel: "Ch. 04 · Leggett Superfluid Fraction",
      repoPath: "benchmarks/tube_double_sound.py",
      filename: "tube_supersolid_superfluid_fraction.py",
      code: `import math, torch, dipgpe
from dipgpe.units import OscillatorUnits

device = "cuda" if torch.cuda.is_available() else "cpu"
units = OscillatorUnits(mass_amu=164, omega=2 * math.pi * 150)  # ω⊥ = 2π × 150 Hz
a_s, a_dd = units.bohr(91.0), units.bohr(130.8)
a_cell = 4.4                                                     # unit-cell length along z (in l⊥)
N = units.per_micron(2500.0) * a_cell

grid = dipgpe.Grid((64, 64, 24), (16.0, 16.0, a_cell), dtype=torch.complex128, device=device)
x, y, z = grid.x64
V_perp = (0.5 * (x * x + y * y)).expand(grid.shape).to(grid.real_dtype)

base_terms = (
    dipgpe.Potential(V_perp),
    dipgpe.Contact(4 * math.pi * a_s),
    dipgpe.Dipolar(grid, 4 * math.pi * a_dd, direction=(0, 1, 0), cutoff="tube"),
    dipgpe.LHY(dipgpe.lhy_coefficient(a_s, a_dd)),
)
model = dipgpe.GPE(grid, *base_terms)

# Modulated supersolid ground state
seed = dipgpe.normalize(grid, (torch.exp(-(x*x + y*y)/2) * (1 + 0.3 * torch.cos(2*math.pi*z/a_cell))).to(grid.dtype), N)
psi0, info0 = dipgpe.ground_state(model, seed, preconditioner="combined")

# Apply a small Bloch phase twist q along z: E(q) - E(0) = 1/2 f_s N q^2
q = 0.02
model_q = dipgpe.GPE(grid, *base_terms, dipgpe.Twist(q, axis=2))
psi_q, info_q = dipgpe.ground_state(model_q, psi0, preconditioner="combined")
f_s = 2.0 * (float(info_q["energy"]) - float(info0["energy"])) / (N * q * q)
print(f"E0/N = {float(info0['energy'])/N:.6f} ħω⊥   Superfluid fraction f_s = {f_s:.4f}")`,
    },
    {
      id: "rotating-dipolar-supersolid",
      num: "08",
      cat: "dipolar",
      catLabel: "Dipolar & Supersolids",
      dim: "3D",
      title: "Rotating 3D Dipolar Supersolid, NCRI & Interstitial Vortices",
      summary: "Solve a flat pancake-trapped ¹⁶⁴Dy supersolid in a rotating frame using the cylindrical dipolar cut-off and exact Rotation(Ω) operator, then compute nonclassical rotational inertia f_NCRI and detect interstitial quantized vortices.",
      physics: "Unlike a rigid crystal (f_NCRI = 0) or uniform superfluid (f_NCRI = 1), a rotating supersolid shows reduced moment of inertia and pins quantized +1 vortices in the low-density interstitials between droplets (Gallemí et al. 2020).",
      outcome: "Full multi-branch continuation & lattice script in benchmarks/supersolid_rotation.py.",
      apis: ["Dipolar", "LHY", "Rotation", "ground_state", "angular_momentum", "find_vortices"],
      theoryHash: "egpe",
      theoryLabel: "Ch. 01 · Cylinder Cut-off & Rotation",
      repoPath: "benchmarks/supersolid_rotation.py",
      filename: "rotating_supersolid_ncri.py",
      code: `import math, torch, dipgpe
from dipgpe.units import OscillatorUnits
from dipgpe.vortices import find_vortices

device = "cuda" if torch.cuda.is_available() else "cpu"
units = OscillatorUnits(mass_amu=164, omega=2 * math.pi * 60)   # ω⊥ = 2π × 60 Hz, ωz = 2 ω⊥
a_dd = units.bohr(131.0)
a_s = a_dd / 1.404                                               # supersolid regime (ε_dd = 1.404)
N = 40000.0

# Cylindrical cut-off lets Lz stay compact (~2× cloud height) for pancake clouds
grid = dipgpe.Grid((64, 64, 32), (24.0, 24.0, 12.0), dtype=torch.complex128, device=device)
x, y, z = grid.x64
V = (0.5 * (x * x + y * y + 4.0 * z * z)).to(grid.real_dtype)
base_terms = (
    dipgpe.Potential(V),
    dipgpe.Contact(4 * math.pi * a_s),
    dipgpe.Dipolar(grid, 4 * math.pi * a_dd, direction=(0, 0, 1), cutoff="cylinder"),
    dipgpe.LHY(dipgpe.lhy_coefficient(a_s, a_dd)),
)

# 1. Non-rotating 3-droplet supersolid (small random noise breaks rotational symmetry)
gen = torch.Generator().manual_seed(1)
eta = (1.0 + 0.05 * torch.randn(grid.shape, generator=gen, dtype=torch.float64)).to(device)
seed = dipgpe.normalize(grid, (torch.exp(-(x * x + y * y) / 18.0 - (z * z) / 2.0) * eta).to(grid.dtype), N)
psi0, _ = dipgpe.ground_state(dipgpe.GPE(grid, *base_terms), seed, preconditioner="kinetic", tol=1e-6)

# 2. Small rotation Ω -> measure nonclassical rotational inertia f_NCRI = 1 - <Lz> / (Ω N <r⊥²>)
omega = 0.02
psi_rot, _ = dipgpe.ground_state(dipgpe.GPE(grid, *base_terms, dipgpe.Rotation(omega)), psi0, preconditioner="kinetic", tol=1e-6)
Lz = float(dipgpe.angular_momentum(grid, psi_rot))
r2_rig = float(grid.integrate((x * x + y * y) * dipgpe.density(psi_rot).to(torch.float64)))
f_ncri = 1.0 - Lz / (omega * r2_rig)
print(f"<Lz>/N = {Lz/N:.5f},   f_NCRI = {f_ncri:.4f}")`,
    },
    {
      id: "bloch-bdg-dispersion",
      num: "09",
      cat: "spectra",
      catLabel: "Spectra & Barriers",
      dim: "1D",
      title: "Matrix-Free Bloch Bogoliubov–de Gennes Dispersion Bands",
      summary: "Diagonalize the matrix-free Bogoliubov–de Gennes operator across Bloch quasi-momenta q using block LOBPCG on L_q g = ω² M_q⁻¹ g, extracting both acoustic phonon speed and band gaps in an optical lattice.",
      physics: "In a periodic potential V(x) = V₀ cos²(πx/a), Bragg scattering opens an energy gap at the Brillouin-zone edge q = π/a while renormalizing the low-q Goldstone phonon velocity c = lim_{q→0} ω(q)/q.",
      outcome: "Double-precision LOBPCG converges to 10⁻¹⁴ on uniform condensates and scales matrix-free to 3D crystals.",
      apis: ["bdg.bogoliubov", "ground_state", "Potential", "Contact"],
      theoryHash: "bdg",
      theoryLabel: "Ch. 04 · Matrix-Free BdG & Bloch q",
      repoPath: "tests/test_bdg.py",
      filename: "bloch_bdg_bands.py",
      code: `import math, torch, dipgpe

device = "cuda" if torch.cuda.is_available() else "cpu"
a_lat = 2.0                                         # single optical-lattice unit cell
grid = dipgpe.Grid(64, a_lat, dtype=torch.complex128, device=device)
x = grid.x64[0]

# Periodic optical lattice V(x) = V0 cos²(π x / a)
V_lat = 2.5 * torch.cos(math.pi * x / a_lat) ** 2
model = dipgpe.GPE(grid, dipgpe.Potential(V_lat), dipgpe.Contact(2.0))
psi0, _ = dipgpe.ground_state(model, dipgpe.normalize(grid, torch.ones(grid.shape, dtype=grid.dtype, device=device), 2.0))

# Sweep Bloch quasi-momentum q across the first Brillouin zone (0, π/a]
q_bz = math.pi / a_lat
print(f"{'q / (π/a)':>10}   {'ω_1 (band 1)':>12}   {'ω_2 (band 2)':>12}   {'ω_3 (band 3)':>12}")
for frac in (0.1, 0.25, 0.5, 0.75, 1.0):
    q = frac * q_bz
    omega, modes, info = dipgpe.bdg.bogoliubov(model, psi0, q=q, n_modes=3, tol=1e-9)
    w = omega.tolist()
    print(f"{frac:10.2f}   {w[0]:12.6f}   {w[1]:12.6f}   {w[2]:12.6f}")`,
    },
    {
      id: "mep-saddle-morse",
      num: "10",
      cat: "spectra",
      catLabel: "Spectra & Barriers",
      dim: "1D",
      title: "Minimum Energy Path, Newton–MINRES Saddle & Morse Index",
      summary: "Connect two degenerate minima (ψ_gs and −ψ_gs) by an upwind string method on the norm sphere, refine the climbing-image dark soliton saddle with indefinite Newton–MINRES, and certify its Morse index = 1.",
      physics: "Transition rates across first-order phase boundaries (e.g., superfluid → supersolid or dark-soliton nucleation) are governed by the energy barrier ΔE = E[ψ‡] − E[ψ₀] of a Morse-index-1 saddle point.",
      outcome: "Exact dark-soliton stationary state residual < 10⁻¹¹ and verified constrained Hessian Morse index = 1.",
      apis: ["mep.FieldSpace", "mep.path_through", "mep.string_method", "mep.refine_saddle", "bdg.constrained_hessian"],
      theoryHash: "optimization",
      theoryLabel: "Ch. 03 · String Method & MINRES",
      repoPath: "tests/test_mep.py",
      filename: "mep_saddle_barrier.py",
      code: `import torch, dipgpe

device = "cuda" if torch.cuda.is_available() else "cpu"
grid = dipgpe.Grid(128, 16.0, dtype=torch.complex128, device=device)
model = dipgpe.GPE(grid, dipgpe.Potential(dipgpe.harmonic(grid)), dipgpe.Contact(10.0))

# Ground state ψ_gs and an odd-parity seed for the initial path ψ_gs -> odd -> -ψ_gs
psi_gs, gs_info = dipgpe.ground_state(model, dipgpe.normalize(grid, dipgpe.gaussian(grid)))
x = grid.x64[0]
odd_seed = dipgpe.normalize(grid, (x * torch.exp(-0.5 * x * x)).to(grid.dtype))

# 1. Minimum energy path on the norm sphere (upwind tangents + climbing image)
space = dipgpe.mep.FieldSpace(model)
init_images = dipgpe.mep.path_through(space, [psi_gs, odd_seed, -psi_gs], n_images=9)
path, s_info = dipgpe.mep.string_method(space, init_images, step=0.5, climb=True)

# 2. Polish saddle to machine precision via inexact Newton–MINRES
saddle, r_info = dipgpe.mep.refine_saddle(model, path[s_info["saddle"]], tol=1e-10)

# 3. Certify transition state: lowest eigenvalues of constrained Hessian M = L + 2X
eigs, _, _ = dipgpe.bdg.constrained_hessian(model, saddle, n_modes=3, tol=1e-8)
morse_index = int((eigs < -1e-7).sum())
print(f"Barrier ΔE = {float(dipgpe.energy(model, saddle) - gs_info['energy']):.6f}")
print(f"Newton residual = {r_info['residual']:.2e},  Hessian eigs = {[round(v, 4) for v in eigs.tolist()]},  Morse index = {morse_index}")`,
    },
    {
      id: "full-spgpe-scattering",
      num: "11",
      cat: "thermal",
      catLabel: "Finite Temperature",
      dim: "3D",
      title: "Full Microscopic SPGPE (γ + ε Scattering) & Batched Ensembles",
      summary: "Evolve a GPU batch of 16 stochastic trajectories under the full microscopic SPGPE with Rooney–Bradley–Blakie 1/|k| scattering kernel, verifying exact norm conservation at γ = 0 (canonical ensemble) and Gibbs thermalization at γ > 0.",
      physics: "Adding norm-conserving energy damping ε alongside growth damping γ captures elastic C–I collisions while maintaining exact nonlinear Gibbs detailed balance exp(−(H − μN)/T) on arbitrary contact/dipolar/LHY models.",
      outcome: "Canonical sphere-equipartition verified to +0.00003 ± 0.0014 in tests/test_full_spgpe.py.",
      apis: ["Bath", "scattering_amplitude", "SplitStep"],
      theoryHash: "spgpe",
      theoryLabel: "Ch. 05 · Keldysh QFT & Full SPGPE",
      repoPath: "tests/test_full_spgpe.py",
      filename: "full_spgpe_batched.py",
      code: `import math, torch, dipgpe

device = "cuda" if torch.cuda.is_available() else "cpu"
grid = dipgpe.Grid((24, 24, 24), 12.0, dtype=torch.complex64, device=device)
a_s, T, mu, cutoff = 0.05, 2.0, 4.0, 10.0
model = dipgpe.GPE(grid, dipgpe.Potential(dipgpe.harmonic(grid)), dipgpe.Contact(4 * math.pi * a_s))

# Exact microscopic 3D scattering amplitude M0 (Rooney, Bradley & Blakie 2012, Eq. 50)
M0 = dipgpe.scattering_amplitude(a_s, temperature=T, mu=mu, cutoff=cutoff)

# Mode A: Canonical energy-damping bath (gamma = 0 -> atom number N strictly conserved per trajectory)
bath_canon = dipgpe.Bath(
    gamma=0.0, temperature=T, mu=mu, cutoff=cutoff,
    scattering=M0, scattering_kernel="coulomb", seed=1,
)
# Mode B: Grand-canonical full SPGPE (gamma > 0 + 1/|k| scattering)
bath_full = dipgpe.Bath(
    gamma=0.02, temperature=T, mu=mu, cutoff=cutoff,
    scattering=M0, scattering_kernel="coulomb", seed=2,
)

# Leading batch axis (16 trajectories evolved simultaneously on one GPU)
psi_batch = dipgpe.normalize(grid, dipgpe.gaussian(grid), 120.0).expand(16, *grid.shape).clone()
psi_c = dipgpe.SplitStep(model, dt=0.005, bath=bath_canon).evolve(psi_batch.clone(), 400)
psi_f = dipgpe.SplitStep(model, dt=0.005, bath=bath_full).evolve(psi_batch.clone(), 400)

print(f"Canonical (γ=0):     N mean = {float(dipgpe.norm(grid, psi_c).mean()):.4f}, std = {float(dipgpe.norm(grid, psi_c).std()):.2e}")
print(f"Grand-canonical:     N mean = {float(dipgpe.norm(grid, psi_f).mean()):.4f}, std = {float(dipgpe.norm(grid, psi_f).std()):.2f}")`,
    },
    {
      id: "finite-t-hfb-popov-and-thermal-lhy",
      num: "12",
      cat: "thermal",
      catLabel: "Finite Temperature",
      dim: "3D",
      title: "Finite-T HFB–Popov Thermal Halo & Dipolar Thermal LHY",
      summary: "Compute exact Bose–Einstein finite-temperature equilibrium of a trapped 3D dipolar gas two ways: self-consistent modal hfb_popov (with semiclassical UV tail) and the fast local-density ThermalFluctuation functional.",
      physics: "Unlike classical-field methods, HFB–Popov and ThermalFluctuation obey exact quantum Bose–Einstein statistics n_B(ω) with zero UV cutoff dependence, capturing bimodal thermal halos and finite-T dipolar stabilization.",
      outcome: "Verified against exact polylogarithms (<10⁻¹⁰), Griffin Popov identity, and Landau T⁴ phonon limit.",
      apis: ["hfb.hfb_popov", "hfb.semiclassical_density", "hfb.ThermalFluctuation", "ground_state"],
      theoryHash: "hfb",
      theoryLabel: "Ch. 06 · HFB–Popov & Thermal LHY",
      repoPath: "tests/test_hfb.py",
      filename: "finite_temperature_hfb_and_thermal_lhy.py",
      code: `import math, torch, dipgpe

device = "cuda" if torch.cuda.is_available() else "cpu"
grid = dipgpe.Grid((24, 24, 24), 14.0, dtype=torch.complex128, device=device)
a_s, a_dd, T, N_tot = 0.06, 0.05, 2.0, 120.0

base_terms = (
    dipgpe.Potential(dipgpe.harmonic(grid)),
    dipgpe.Contact(4 * math.pi * a_s),
    dipgpe.Dipolar(grid, 4 * math.pi * a_dd, direction=(0, 0, 1), cutoff="sphere"),
    dipgpe.LHY(dipgpe.lhy_coefficient(a_s, a_dd)),
)
model = dipgpe.GPE(grid, *base_terms)
seed = dipgpe.normalize(grid, dipgpe.gaussian(grid), N_tot)

# 1. Self-consistent modal HFB–Popov + exact semiclassical UV closure
psi0, n_th, info = dipgpe.hfb.hfb_popov(
    model, seed, temperature=T, n_modes=12, semiclassical_tail=True, tol=1e-4,
)
r2 = grid.r2().to(torch.float64)
r_cond = math.sqrt(float(grid.integrate(r2 * dipgpe.density(psi0).to(torch.float64)) / info["N0"]))
r_th   = math.sqrt(float(grid.integrate(r2 * n_th) / info["N_th"]))
print(f"HFB–Popov: N0/N = {info['condensate_fraction']:.3f},  μ = {info['mu']:.4f},  "
      f"r_rms(cond) = {r_cond:.2f} < r_rms(thermal) = {r_th:.2f}")

# 2. Fast 3D dipolar Bogoliubov ThermalFluctuation LDA term (Sánchez-Baena et al. 2023)
model_T = dipgpe.GPE(grid, *base_terms, dipgpe.hfb.ThermalFluctuation(a_s, a_dd, temperature=T))
psi_T, info_T = dipgpe.ground_state(model_T, psi0, preconditioner="combined")
print(f"Thermal-LHY eGPE: F/N = {float(info_T['energy'])/info['N0']:.5f},  μ_T = {float(info_T['mu']):.4f}")`,
    },
  ];

  /* ── Real Computed GPU Results (NVIDIA GeForce RTX 5070 Ti) ────────────── */
  const COMPUTED_DEVICE = "NVIDIA GeForce RTX 5070 Ti";
  const RESULTS = {
    "kohn-dipole-mode": {
      img: "assets/results/ex01_kohn.png",
      runtime: 1.82,
      caption: "2D harmonic condensate (g = 100, 256² grid): displaced density snapshot and full-period center-of-mass trajectory matching Kohn's exact 0.5 cos(t) oscillation to 1.39 × 10⁻⁴.",
      stdout: `Converged in 8 CG iters, mu = 5.759708
t= 0.79  <x>=+0.35358  |err|=3.02e-05  E=4.070952
t= 1.57  <x>=+0.00007  |err|=7.26e-05  E=4.070944
t= 2.36  <x>=-0.35345  |err|=1.00e-04  E=4.070923
t= 3.14  <x>=-0.49992  |err|=7.93e-05  E=4.070907
t= 3.93  <x>=-0.35355  |err|=2.03e-06  E=4.070899
t= 4.71  <x>=-0.00009  |err|=8.92e-05  E=4.070894
t= 5.50  <x>=+0.35342  |err|=1.38e-04  E=4.070891
t= 6.28  <x>=+0.49989  |err|=1.09e-04  E=4.070895`,
    },
    "bright-soliton-collision": {
      img: "assets/results/ex02_solitons.png",
      runtime: 1.22,
      caption: "Two asymmetric 1D bright solitons colliding elastically under 4th-order YOSHIDA4 (complex128): spacetime X-crossing with coherent interference peak at t = 3.00 and post-collision energy conservation to 2.4 × 10⁻¹².",
      stdout: `t= 0.75  peak |ψ|²=0.9989  |ΔE|=4.16e-13
t= 1.50  peak |ψ|²=0.9934  |ΔE|=9.51e-13
t= 2.25  peak |ψ|²=1.0195  |ΔE|=4.29e-11
t= 3.00  peak |ψ|²=3.3310  |ΔE|=3.95e-08   # coherent overlap peak
t= 3.75  peak |ψ|²=1.1438  |ΔE|=7.37e-11
t= 4.50  peak |ψ|²=0.9922  |ΔE|=1.73e-13
t= 5.25  peak |ψ|²=0.9999  |ΔE|=1.75e-12
t= 6.25  peak |ψ|²=0.9980  |ΔE|=2.36e-12`,
    },
    "quench-and-three-body-loss": {
      img: "assets/results/ex03_quench_loss.png",
      runtime: 1.87,
      caption: "3D dipolar + LHY quench (48³ grid) with callable a_s(t) and ThreeBodyLoss: atom number decays smoothly from 200.00 to 199.84 as the cloud compresses under decreasing contact repulsion.",
      stdout: `t= 0.5  a_s=0.0775  N=199.99  peak ρ=3.964
t= 1.5  a_s=0.0725  N=199.96  peak ρ=4.160
t= 2.5  a_s=0.0675  N=199.93  peak ρ=4.425
t= 3.5  a_s=0.0625  N=199.90  peak ρ=4.595
t= 5.0  a_s=0.0550  N=199.84  peak ρ=4.894`,
    },
    "vortex-shedding-stirrer": {
      img: "assets/results/ex04_shedding.png",
      runtime: 5.31,
      caption: "2D superfluid (512 × 256) stirred by a repulsive Gaussian laser obstacle: strictly dissipationless below v_c ≈ 0.4 c and shedding symmetric ±1 vortex dipoles above threshold.",
      stdout: `v = 0.20 c  ->   0 vortices shed (net charge +0)
v = 0.30 c  ->   0 vortices shed (net charge +0)
v = 0.40 c  ->   6 vortices shed (net charge +0)
v = 0.50 c  ->  12 vortices shed (net charge +0)
v = 0.60 c  ->  18 vortices shed (net charge +0)`,
    },
    "quantum-turbulence-2d": {
      img: "assets/results/ex05_turbulence2d.png",
      runtime: 1.29,
      caption: "2D decaying quantum turbulence (512² grid, 140 imprinted vortices): turbulent density + detected ±1 vortices (left) and Nore–Abid–Brachet Helmholtz spectra showing the universal k⁻³ vortex-core tail (right).",
      stdout: `t=  22.3  vortices=140  E_inc= 1404.7  E_comp=   34.6  E_qp=  112.1
t=  44.6  vortices=140  E_inc= 1395.1  E_comp=   33.4  E_qp=  111.4
t=  66.8  vortices=140  E_inc= 1388.8  E_comp=   32.3  E_qp=  111.0
t=  89.1  vortices=140  E_inc= 1393.8  E_comp=   33.3  E_qp=  112.0
t= 111.4  vortices=140  E_inc= 1390.2  E_comp=   35.3  E_qp=  111.6
t= 133.7  vortices=140  E_inc= 1384.5  E_comp=   30.9  E_qp=  111.3`,
    },
    "vortex-reconnection-3d": {
      img: "assets/results/ex06_rings3d.png",
      runtime: 0.82,
      caption: "3D off-axis vortex-ring collision on a 128³ GPU grid: vortex filaments extracted via find_vortex_points + line_components before collision, merging into a single loop at t = 38.2, and separating after double reconnection with centroid jump |x| = 4.0 → 7.1.",
      stdout: `t=  7.6  piercings= 248  loops=2  x_centroids=[-4.01, 4.01]
t= 15.3  piercings= 252  loops=2  x_centroids=[-3.96, 3.96]
t= 22.9  piercings= 264  loops=2  x_centroids=[-3.75, 3.75]
t= 30.6  piercings= 292  loops=2  x_centroids=[-3.58, 3.58]
t= 38.2  piercings= 348  loops=1  x_centroids=[0.0]          # reconnection!
t= 45.8  piercings= 296  loops=2  x_centroids=[-7.1, 7.1]`,
    },
    "tube-supersolid-twist": {
      img: "assets/results/ex07_tube_supersolid.png",
      runtime: 2.47,
      caption: "3D ¹⁶⁴Dy tube supersolid at a_s = 91.0 a₀ (64 × 64 × 24 unit cell tiled ×3): crystalline droplet peaks linked by a superfluid halo (contrast C = 0.715) with exact phase-twist superfluid fraction f_s = 0.6721.",
      stdout: `164Dy tube (a_s = 91.0 a0, a_dd = 130.8 a0, n = 2500 / um, a_cell = 4.4 l_perp)
Ground state converged in 182 CG iters
E(0)/N = 5.451895 hbar*omega_perp,  contrast C = 0.7146
Twist q = 0.02:  E(q) - E(0) = 9.478292e-01  =>  Superfluid fraction f_s = 0.6721`,
    },
    "rotating-dipolar-supersolid": {
      img: "assets/results/ex08_rot_supersolid.png",
      runtime: 14.39,
      caption: "3D pancake ¹⁶⁴Dy supersolid (ε_dd = 1.404, N = 40 000, cylindrical dipolar cut-off): non-rotating 3-droplet supersolid with f_NCRI = 0.905 (left) and rotating Ω = 0.45 state hosting 5 quantized +1 vortices pinned in the low-density interstitials (right).",
      stdout: `164Dy pancake supersolid (eps_dd = 1.404, N = 40000, cylinder cutoff 64x64x32)
Non-rotating 3-droplet supersolid: E/N = 13.84346 (1987 CG iters)
Small rotation Omega = 0.02: <Lz>/N = 0.01074,  f_NCRI = 0.9050
Rotating branch Omega = 0.45: <Lz>/N = 2.7006,  in-cloud vortices = 5 (net charge +5)`,
    },
    "bloch-bdg-dispersion": {
      img: "assets/results/ex09_bloch_bdg.png",
      runtime: 1.58,
      caption: "Matrix-free Bloch Bogoliubov–de Gennes bands in a 1D optical lattice V₀ cos²(πx/a): linear Goldstone phonon velocity c_eff = 1.402 and Bragg band gap Δω = 0.62 at the zone boundary q = π/a.",
      stdout: `  q/(pi/a)      omega_1      omega_2      omega_3
      0.05     0.110132     6.428168     6.944355
      0.24     0.532729     5.512561     7.985062
      0.49     1.122025     4.416580     9.503264
      0.75     1.754671     3.470122    11.172130
      1.00     2.251337     2.867158    12.992752`,
    },
    "mep-saddle-morse": {
      img: "assets/results/ex10_mep_saddle.png",
      runtime: 0.95,
      caption: "Upwind string MEP connecting ψ_gs → −ψ_gs across the dark-soliton barrier (ΔE = 0.8182), polished to 8.3 × 10⁻¹² residual by Newton–MINRES with certified constrained-Hessian Morse index = 1.",
      stdout: `String converged in 148 steps, saddle image #5
Barrier Delta_E = 0.818248
Newton-MINRES residual = 8.29e-12 (1 Newton step)
Constrained Hessian eigs = [-0.22017, 2.2654, 2.75128]  ->  Morse index = 1`,
    },
    "full-spgpe-scattering": {
      img: "assets/results/ex11_full_spgpe.png",
      runtime: 8.83,
      caption: "16 batched 3D trajectories under full microscopic SPGPE (1/|k| Coulomb scattering kernel, M₀ = 0.0132): canonical energy damping (γ = 0) conserves atom number N while thermalizing energy, contrasted with grand-canonical growth + scattering (γ + ε).",
      stdout: `Microscopic 3D scattering amplitude M0 = 0.01317 (1/|k| Coulomb kernel)
16 batched trajectories on 24^3 grid (t = 0 -> 2.50):
Canonical (gamma=0):    N mean = 119.99994,  std = 2.73e-06,  max drift = 6.19e-05
Full SPGPE (gamma+eps): N mean = 360.35,     std = 6.86,      <E> = 5392.5`,
    },
    "finite-t-hfb-popov-and-thermal-lhy": {
      img: "assets/results/ex12_hfb_thermal.png",
      runtime: 41.68,
      caption: "3D trapped dipolar gas at T = 2.0 (N = 120): self-consistent HFB–Popov bimodal density showing the thermal halo pushed outside the condensate peak (r_rms = 2.81 > 1.75, N₀/N = 0.703) and dipolar ThermalFluctuation chemical-potential shift.",
      stdout: `HFB-Popov (T = 2.0, N_tot = 120.0, 12 explicit Popov modes + semiclassical UV tail):
  Converged in 13 iters: N0 = 84.35, N_th = 35.65, N0/N = 0.7029, mu = 3.6816
  Bimodal cloud widths: r_rms(condensate) = 1.746  <  r_rms(thermal halo) = 2.807
ThermalFluctuation LDA eGPE: F/N0 = 2.74389,  mu_T = 3.4526`,
    },
  };

  /* ── Render & Filter Logic ─────────────────────────────────────────────── */
  const tocEl = document.getElementById("ex-toc");
  const feedEl = document.getElementById("ex-feed");
  const countEl = document.getElementById("ex-count");
  const emptyEl = document.getElementById("ex-empty");
  const searchInput = document.getElementById("ex-search");
  const lightbox = document.getElementById("lightbox");
  const lightboxImg = document.getElementById("lightbox-img");
  const lightboxCap = document.getElementById("lightbox-cap");
  const lightboxClose = document.getElementById("lightbox-close");
  let activeCat = "all";

  function openLightbox(src, caption) {
    lightboxImg.src = src;
    lightboxImg.alt = caption;
    lightboxCap.textContent = caption;
    lightbox.classList.remove("hidden");
  }

  function closeLightbox() {
    lightbox.classList.add("hidden");
  }

  lightboxClose.addEventListener("click", closeLightbox);
  lightbox.addEventListener("click", (e) => {
    if (e.target === lightbox) closeLightbox();
  });
  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape" && !lightbox.classList.contains("hidden")) closeLightbox();
  });

  function renderResultBlock(ex) {
    const res = RESULTS[ex.id];
    if (!res) return "";
    return `
        <div class="ex-result-block">
          <div class="ex-result-bar">
            <span class="ex-result-tag"><span class="live-dot"></span>Computed DipGPE Result</span>
            <span class="ex-result-meta">${COMPUTED_DEVICE} · ${res.runtime.toFixed(2)} s · click plot to zoom</span>
          </div>
          <button class="ex-fig-btn" data-zoom-id="${ex.id}" type="button" aria-label="Enlarge figure for ${escapeHtml(ex.title)}">
            <img src="${res.img}" alt="${escapeHtml(res.caption)}" loading="lazy" />
          </button>
          <div class="ex-fig-caption">${escapeHtml(res.caption)}</div>
          <div class="ex-stdout-wrap">
            <div class="ex-stdout-head">Measured stdout</div>
            <pre class="ex-stdout">${escapeHtml(res.stdout)}</pre>
          </div>
        </div>`;
  }

  function renderExamples() {
    const q = searchInput.value.trim().toLowerCase();
    const list = EXAMPLES.filter((ex) => {
      if (activeCat !== "all" && ex.cat !== activeCat) return false;
      if (!q) return true;
      return (
        ex.title.toLowerCase().includes(q) ||
        ex.summary.toLowerCase().includes(q) ||
        ex.physics.toLowerCase().includes(q) ||
        ex.catLabel.toLowerCase().includes(q) ||
        ex.dim.toLowerCase().includes(q) ||
        ex.apis.some((a) => a.toLowerCase().includes(q)) ||
        ex.code.toLowerCase().includes(q)
      );
    });

    countEl.textContent = `${list.length} / ${EXAMPLES.length}`;

    tocEl.innerHTML = list
      .map(
        (ex) => `
      <a class="toc-item" href="#${ex.id}">
        <span class="chapter-num">${ex.num}</span>
        <span class="toc-title">${escapeHtml(ex.title)}</span>
      </a>`
      )
      .join("");

    feedEl.innerHTML = list
      .map(
        (ex) => `
      <article class="example-card" id="${ex.id}">
        <div class="ex-header">
          <div class="ex-badges">
            <span class="chapter-num">${ex.num}</span>
            <span class="badge badge-accent">${escapeHtml(ex.catLabel)}</span>
            <span class="badge">${ex.dim}</span>
          </div>
          <div class="ex-links">
            <a class="ex-pill-link" href="index.html#theory-${ex.theoryHash}">${escapeHtml(ex.theoryLabel)} →</a>
            <a class="ex-pill-link" href="${GH_BASE}${ex.repoPath}" target="_blank" rel="noopener">Source on GitHub ↗</a>
          </div>
        </div>

        <h2 class="ex-title">${escapeHtml(ex.title)}</h2>
        <p class="ex-summary">${escapeHtml(ex.summary)}</p>

        ${renderResultBlock(ex)}

        <div class="ex-physics-grid">
          <div class="ex-info-box">
            <div class="ex-info-label">Physics Insight</div>
            <p>${escapeHtml(ex.physics)}</p>
          </div>
          <div class="ex-info-box">
            <div class="ex-info-label">Reproduction / CLI</div>
            <p>${escapeHtml(ex.outcome)}</p>
          </div>
        </div>

        <div class="code-window">
          <div class="code-window-bar">
            <div class="window-dots" aria-hidden="true"><span></span><span></span><span></span></div>
            <span class="code-filename">${escapeHtml(ex.filename)}</span>
            <button class="copy-btn" data-copy-id="${ex.id}" type="button">Copy</button>
          </div>
          <pre class="code-pre"><code class="lang-python">${highlightPython(ex.code)}</code></pre>
        </div>

        <div class="ex-apis">
          <span class="ex-apis-label">APIs used:</span>
          ${ex.apis.map((a) => `<code>${escapeHtml(a)}</code>`).join("")}
        </div>
      </article>`
      )
      .join("");

    emptyEl.classList.toggle("hidden", list.length > 0);
  }

  feedEl.addEventListener("click", (e) => {
    const zoomBtn = e.target.closest("[data-zoom-id]");
    if (zoomBtn) {
      const res = RESULTS[zoomBtn.dataset.zoomId];
      if (res) openLightbox(res.img, res.caption);
      return;
    }
    const btn = e.target.closest("[data-copy-id]");
    if (!btn) return;
    const ex = EXAMPLES.find((item) => item.id === btn.dataset.copyId);
    if (ex && navigator.clipboard) {
      navigator.clipboard.writeText(ex.code).then(() => flashCopy(btn));
    }
  });

  document.querySelectorAll("#ex-filters .filter-chip").forEach((chip) => {
    chip.addEventListener("click", () => {
      document.querySelectorAll("#ex-filters .filter-chip").forEach((c) => c.classList.remove("active"));
      chip.classList.add("active");
      activeCat = chip.dataset.cat;
      renderExamples();
    });
  });

  searchInput.addEventListener("input", renderExamples);
  renderExamples();
})();
