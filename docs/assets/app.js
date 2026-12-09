(() => {
  "use strict";

  /* ── Theme Toggle ──────────────────────────────────────────────────────── */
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

  /* ── Copy Buttons & Install Tabs ───────────────────────────────────────── */
  function flashCopy(btn) {
    const orig = btn.textContent;
    btn.textContent = "Copied!";
    btn.classList.add("copied");
    setTimeout(() => {
      btn.textContent = orig;
      btn.classList.remove("copied");
    }, 1500);
  }

  document.querySelectorAll(".install-tab").forEach((tab) => {
    tab.addEventListener("click", () => {
      document.querySelectorAll(".install-tab").forEach((t) => {
        t.classList.remove("active");
        t.setAttribute("aria-selected", "false");
      });
      tab.classList.add("active");
      tab.setAttribute("aria-selected", "true");
      document.getElementById("install-cmd").textContent = tab.dataset.cmd;
    });
  });

  document.querySelectorAll("[data-copy-target]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const target = document.getElementById(btn.dataset.copyTarget);
      if (target && navigator.clipboard) {
        navigator.clipboard.writeText(target.textContent.trim()).then(() => flashCopy(btn));
      }
    });
  });

  /* ── Interactive 2D Supersolid + Vortex Canvas ───────────────────────────── */
  const canvas = document.getElementById("field-canvas");
  const ctx = canvas.getContext("2d");
  const slider = document.getElementById("contrast-slider");
  const readout = document.getElementById("canvas-readout");
  const legendText = document.getElementById("canvas-legend").firstElementChild;
  const animBtn = document.getElementById("anim-toggle");

  let viewMode = "density";
  let running = true;
  let simTime = 0;

  // Triangular droplet lattice (12 droplets inside an oblate trap) + interstitial +1 vortices
  const aLat = 0.36;
  const droplets = [];
  const vortices = [];
  for (let i = -2; i <= 2; i++) {
    for (let j = -2; j <= 2; j++) {
      const x = aLat * (i + 0.5 * j);
      const y = aLat * (Math.sqrt(3) / 2) * j;
      if (x * x + y * y < 0.58) {
        droplets.push([x, y]);
      }
    }
  }
  // Interstitial centroids between adjacent triangles of droplets
  const vRing = [
    [0.18, 0.105], [-0.18, 0.105], [0.0, -0.21],
    [0.0, 0.21], [0.18, -0.105], [-0.18, -0.105],
    [0.36, 0.21], [-0.36, 0.21], [0.36, -0.21], [-0.36, -0.21],
  ];
  vRing.forEach((p) => vortices.push(p));

  const W = 160;
  const H = 116;
  const off = document.createElement("canvas");
  off.width = W;
  off.height = H;
  const octx = off.getContext("2d");
  const img = octx.createImageData(W, H);

  function colormapInferno(v) {
    // Smooth dark-navy -> cobalt -> cyan -> warm amber-white scientific colormap
    const t = Math.max(0, Math.min(1, v));
    let r, g, b;
    if (t < 0.35) {
      const s = t / 0.35;
      r = 7 + s * 22;
      g = 13 + s * 62;
      b = 26 + s * 138;
    } else if (t < 0.72) {
      const s = (t - 0.35) / 0.37;
      r = 29 + s * 30;
      g = 75 + s * 135;
      b = 164 + s * 68;
    } else {
      const s = (t - 0.72) / 0.28;
      r = 59 + s * 196;
      g = 210 + s * 42;
      b = 232 + s * 20;
    }
    return [r | 0, g | 0, b | 0];
  }

  function colormapPhase(angle) {
    // Cyclic twilight/HSV-like phase wheel
    const h = ((angle / (2 * Math.PI)) % 1 + 1) % 1;
    const i = Math.floor(h * 6);
    const f = h * 6 - i;
    const q = 1 - f;
    let r = 0, g = 0, b = 0;
    switch (i % 6) {
      case 0: r = 1; g = f; b = 0.25; break;
      case 1: r = q; g = 1; b = 0.25; break;
      case 2: r = 0.2; g = 1; b = 0.25 + 0.75 * f; break;
      case 3: r = 0.2; g = q; b = 1; break;
      case 4: r = 0.2 + 0.8 * f; g = 0.25; b = 1; break;
      case 5: r = 1; g = 0.25; b = q; break;
    }
    return [(r * 235) | 0, (g * 235) | 0, (b * 245) | 0];
  }

  function renderField() {
    const contrast = Number(slider.value) / 100;
    const cosT = Math.cos(simTime * 0.22);
    const sinT = Math.sin(simTime * 0.22);
    const data = img.data;
    const aspect = W / H;

    for (let py = 0; py < H; py++) {
      const yn = (py / (H - 1) - 0.5) * 2.05;
      for (let px = 0; px < W; px++) {
        const xn = (px / (W - 1) - 0.5) * 2.05 * aspect;
        // Rotate coordinates smoothly in the rotating frame
        const x = cosT * xn + sinT * yn;
        const y = -sinT * xn + cosT * yn;
        const r2 = x * x + y * y;
        const env = Math.exp(-r2 * 1.85);

        // Background superfluid + triangular droplet peaks
        let drops = 0;
        for (let k = 0; k < droplets.length; k++) {
          const dx = x - droplets[k][0];
          const dy = y - droplets[k][1];
          drops += Math.exp(-(dx * dx + dy * dy) / 0.0115);
        }

        // Phase winding + vortex core suppression
        let phase = 0;
        let coreFactor = 1.0;
        for (let k = 0; k < vortices.length; k++) {
          const dx = x - vortices[k][0];
          const dy = y - vortices[k][1];
          const d2 = dx * dx + dy * dy;
          phase += Math.atan2(dy, dx);
          coreFactor *= d2 / (d2 + 0.0022);
        }

        const bg = (1 - 0.72 * contrast) * env;
        const mod = contrast * 1.05 * drops * Math.exp(-r2 * 0.45);
        const rho = (bg + mod) * (0.35 + 0.65 * coreFactor);

        let rgb;
        if (viewMode === "phase") {
          const c = colormapPhase(phase + 0.6 * simTime);
          const mask = Math.min(1, env * 2.4 + 0.12);
          rgb = [(c[0] * mask + 7 * (1 - mask)) | 0, (c[1] * mask + 13 * (1 - mask)) | 0, (c[2] * mask + 25 * (1 - mask)) | 0];
        } else {
          rgb = colormapInferno(Math.pow(Math.min(1, rho * 0.92), 0.75));
        }

        const idx = (py * W + px) * 4;
        data[idx] = rgb[0];
        data[idx + 1] = rgb[1];
        data[idx + 2] = rgb[2];
        data[idx + 3] = 255;
      }
    }

    octx.putImageData(img, 0, 0);
    ctx.imageSmoothingEnabled = true;
    ctx.drawImage(off, 0, 0, canvas.width, canvas.height);

    // Overlay detected interstitial vortex markers in "vortices" mode
    if (viewMode === "vortices") {
      ctx.save();
      for (let k = 0; k < vortices.length; k++) {
        const vx = cosT * vortices[k][0] - sinT * vortices[k][1];
        const vy = sinT * vortices[k][0] + cosT * vortices[k][1];
        const sx = (vx / (2.05 * aspect) + 0.5) * canvas.width;
        const sy = (vy / 2.05 + 0.5) * canvas.height;
        ctx.beginPath();
        ctx.arc(sx, sy, 6, 0, Math.PI * 2);
        ctx.strokeStyle = "#fde047";
        ctx.lineWidth = 1.8;
        ctx.stroke();
        ctx.beginPath();
        ctx.moveTo(sx - 3, sy);
        ctx.lineTo(sx + 3, sy);
        ctx.moveTo(sx, sy - 3);
        ctx.lineTo(sx, sy + 3);
        ctx.strokeStyle = "#ffffff";
        ctx.lineWidth = 1.3;
        ctx.stroke();
      }
      ctx.restore();
    }

    readout.textContent = `C = ${contrast.toFixed(2)} · Ω = 0.67 ω⊥`;
  }

  function tick() {
    if (running) {
      simTime += 0.032;
      renderField();
    }
    requestAnimationFrame(tick);
  }

  document.querySelectorAll(".mode-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".mode-btn").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      viewMode = btn.dataset.view;
      if (viewMode === "density") {
        legendText.textContent = "Triangular droplet lattice · |ψ(x, y)|²";
      } else if (viewMode === "phase") {
        legendText.textContent = "Coherent superfluid phase · arg ψ ∈ (−π, π]";
      } else {
        legendText.textContent = "Detected +1 vortices pinned in low-density interstitials";
      }
      renderField();
    });
  });

  slider.addEventListener("input", renderField);
  animBtn.addEventListener("click", () => {
    running = !running;
    animBtn.textContent = running ? "Pause" : "Play";
  });
  renderField();
  requestAnimationFrame(tick);

  /* ── Interactive Equation Explorer ─────────────────────────────────────── */
  const TERMS = {
    kinetic: {
      cls: "Implicit kinetic operator (Grid + SplitStep)",
      tag: "Exact in k-space",
      desc: "Applied spectrally in Fourier space as exp(−i b τ k² / 2) using float64 wavenumbers, with zero spatial discretization error for band-limited fields.",
      code: 'grid = dipgpe.Grid((256, 256), 16.0, dtype=torch.complex64, device="cuda")',
    },
    potential: {
      cls: "dipgpe.Potential(V)",
      tag: "Static or time-dependent",
      desc: "External trapping or stirring potential. Accepts a tensor V(x) or a callable t -> V(x, t) evaluated at exact substep times (second-order Strang, fourth-order Yoshida4).",
      code: "trap = dipgpe.Potential(dipgpe.harmonic(grid, omega=(1.0, 1.0, 2.0)))",
    },
    contact: {
      cls: "dipgpe.Contact(g)",
      tag: "Fused CUDA power=1",
      desc: "Short-range s-wave interaction g|ψ|² with g = 4π a_s / l. Supports callable g(t) for scattering-length ramps across phase transitions.",
      code: "contact = dipgpe.Contact(lambda t: 4 * math.pi * a_s(t))",
    },
    dipolar: {
      cls: "dipgpe.Dipolar(grid, g_dd, direction, cutoff)",
      tag: "3D FFT convolution",
      desc: "Long-range anisotropic dipole–dipole interaction U_dd(k) = g_dd (3 (k·e)²/k² − 1) with 'sphere', 'tube', 'cylinder', or periodic (None) cut-offs to eliminate image interactions.",
      code: 'dd = dipgpe.Dipolar(grid, 4 * math.pi * a_dd, direction=(0, 1, 0), cutoff="tube")',
    },
    lhy: {
      cls: "dipgpe.LHY(gamma)",
      tag: "Fused CUDA power=3/2",
      desc: "Lee–Huang–Yang beyond-mean-field quantum stabilization term γ_QF|ψ|³ (energy 2/5 γ n^(5/2)), preventing dipolar collapse and stabilizing quantum droplets and supersolids.",
      code: "lhy = dipgpe.LHY(dipgpe.lhy_coefficient(a_s, a_dd))",
    },
    rotation: {
      cls: "dipgpe.Rotation(omega)",
      tag: "Exact ADI split step",
      desc: "Rotating frame −Ω L_z split via ½(p_x + Ω y)² + ½(p_y − Ω x)² − ½Ω²(x² + y²), keeping every kinetic piece non-negative and stable in both real and imaginary time.",
      code: "rot = dipgpe.Rotation(omega=0.67)",
    },
    loss: {
      cls: "dipgpe.ThreeBodyLoss(L3)",
      tag: "Exact local decay",
      desc: "Non-Hermitian three-body recombination −i(L_3/2)|ψ|⁴ (dρ/dt = −L_3 ρ³). Applied via exact analytic midpoint decay in SplitStep and ignored by ground states and BdG.",
      code: "loss = dipgpe.ThreeBodyLoss(L3=1.2e-4)",
    },
    projector: {
      cls: "Bath(..., cutoff=ε_cut)",
      tag: "k-space projector 𝒫",
      desc: "Projects onto plane waves with k²/2 < cutoff. Includes the second-order projection-loss correction +(s²/2) U (1 − 𝒫) U ψ and projects output fields at the end of evolve().",
      code: "bath = dipgpe.Bath(gamma=0.05, temperature=T, mu=mu, cutoff=20.0)",
    },
    growth: {
      cls: "Bath(gamma, temperature, mu, profile=...)",
      tag: "Number damping γ",
      desc: "Particle exchange between the coherent region and thermal reservoir (simple-growth SPGPE), with optional k-dependent mobility profile p(k²/2) integrated via exact k-space + ETD2.",
      code: "bath = dipgpe.Bath(gamma=0.05, temperature=2.0, mu=5.0, cutoff=20.0)",
    },
    scattering: {
      cls: "Bath(..., scattering=M0, scattering_kernel='coulomb')",
      tag: "Energy damping ε",
      desc: "Number-conserving energy-damping/scattering term V_ε = −ℳ ∗ [−2 Im(ψ* 𝒫[Lψ])] with local or 3D microscopic Rooney–Bradley–Blakie 1/|k| kernel, conserving norm N on every trajectory.",
      code: "M0 = dipgpe.scattering_amplitude(a_s, T, mu, cutoff)\nbath = dipgpe.Bath(0.02, T, mu, cutoff=cutoff, scattering=M0, scattering_kernel='coulomb')",
    },
    noise: {
      cls: "White Gibbs / Stratonovich / Bose coloured noise",
      tag: "Strict detailed balance",
      desc: "Additive growth noise dW_γ and unitary Stratonovich scattering noise ψ ∘ dU_ε satisfy exact nonlinear Gibbs detailed balance exp(−(H − μN)/T); optional spectrum='bose' uses 16-OU coloured noise.",
      code: 'stepper = dipgpe.SplitStep(model, dt, bath=bath)',
    },
    popov_mf: {
      cls: "dipgpe.hfb.hfb_popov(model, psi0, temperature)",
      tag: "Gapless Popov GPE",
      desc: "Self-consistent condensate GPE with Hartree–Fock thermal mean-field potential V_th = 2g ñ + Φ_dd[ñ], keeping the Goldstone gauge mode strictly gapless (Hugenholtz–Pines).",
      code: "psi0, n_th, info = dipgpe.hfb.hfb_popov(model, seed, temperature=2.0, n_modes=16)",
    },
    popov_modes: {
      cls: "dipgpe.hfb.semiclassical_density & ThermalFluctuation",
      tag: "Exact Bose statistics",
      desc: "Populates matrix-free Popov Bogoliubov modes with n_B(ω) = 1/(e^(ω/T) − 1) and closes high energies with the exact local semiclassical Hartree–Fock integral (plus 3D dipolar ThermalFluctuation LDA).",
      code: "th = dipgpe.hfb.ThermalFluctuation(a_s, a_dd, temperature=T)",
    },
  };

  const TERM_CHAPTER = {
    kinetic: "splitstep",
    potential: "egpe",
    contact: "egpe",
    dipolar: "egpe",
    lhy: "egpe",
    rotation: "egpe",
    loss: "egpe",
    projector: "spgpe",
    growth: "spgpe",
    scattering: "spgpe",
    noise: "spgpe",
    popov_mf: "hfb",
    popov_modes: "hfb",
  };

  function showTerm(key) {
    const t = TERMS[key];
    if (!t) return;
    document.querySelectorAll(".eq-token").forEach((b) => b.classList.toggle("active", b.dataset.term === key));
    document.getElementById("insp-class").textContent = t.cls;
    document.getElementById("insp-tag").textContent = t.tag;
    document.getElementById("insp-desc").textContent = t.desc;
    document.getElementById("insp-code").innerHTML = highlightPython(t.code);
    const link = document.getElementById("insp-theory-link");
    if (link) {
      const ch = TERM_CHAPTER[key] || "egpe";
      link.dataset.chapter = ch;
      link.setAttribute("href", `#theory-${ch}`);
    }
  }

  document.querySelectorAll(".eq-tab").forEach((tab) => {
    tab.addEventListener("click", () => {
      document.querySelectorAll(".eq-tab").forEach((t) => t.classList.remove("active"));
      document.querySelectorAll(".eq-panel").forEach((p) => p.classList.remove("active"));
      tab.classList.add("active");
      const panel = document.getElementById(`eq-${tab.dataset.eq}`);
      panel.classList.add("active");
      const firstToken = panel.querySelector(".eq-token");
      if (firstToken) showTerm(firstToken.dataset.term);
    });
  });

  document.querySelectorAll(".eq-token").forEach((tok) => {
    tok.addEventListener("click", () => showTerm(tok.dataset.term));
  });

  /* ── Python Syntax Highlighter & Tabbed Examples ───────────────────────── */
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

  const EXAMPLES = {
    kohn: {
      file: "examples/kohn_mode.py",
      code: `import torch, dipgpe

# 2D trapped condensate on GPU (complex64 default; complex128 for validation)
grid = dipgpe.Grid((256, 256), 16.0, dtype=torch.complex64, device="cuda")
model = dipgpe.GPE(grid, dipgpe.Potential(dipgpe.harmonic(grid)), dipgpe.Contact(100.0))

# Riemannian preconditioned nonlinear CG ground state on the norm sphere
psi0 = dipgpe.normalize(grid, dipgpe.gaussian(grid, 0.0, 1.5))
psi, info = dipgpe.ground_state(model, psi0, preconditioner="combined")

# Exact k-space displacement excites the Kohn dipole mode at ω = 1
psi = dipgpe.translate(grid, psi, (0.5, 0.0))
dt = dipgpe.max_stable_dt(grid)
stepper = dipgpe.SplitStep(model, dt, dipgpe.STRANG, keep_norm=True)

for _ in range(10):
    psi = stepper.evolve(psi, 100)
    print(f"t={stepper.t:5.2f}  <x>={float(dipgpe.center_of_mass(grid, psi)[0]):+.4f}  "
          f"E={float(dipgpe.energy(model, psi)):.6f}")`,
    },
    supersolid: {
      file: "examples/tube_supersolid_164dy.py",
      code: `import math, torch, dipgpe
from dipgpe.units import OscillatorUnits

# 164Dy in an infinite radial trap (ω⊥ = 2π × 150 Hz), dipoles along y
units = OscillatorUnits(mass_amu=164, omega=2 * math.pi * 150)
a_s, a_dd = units.bohr(91.0), units.bohr(130.8)
N = units.per_micron(2500.0) * 4.4

grid = dipgpe.Grid((64, 64, 24), (16.0, 16.0, 4.4), dtype=torch.complex128, device="cuda")
x, y, z = grid.x64
V_perp = (0.5 * (x * x + y * y)).expand(grid.shape).to(grid.real_dtype)

model = dipgpe.GPE(
    grid,
    dipgpe.Potential(V_perp),
    dipgpe.Contact(4 * math.pi * a_s),
    dipgpe.Dipolar(grid, 4 * math.pi * a_dd, direction=(0, 1, 0), cutoff="tube"),
    dipgpe.LHY(dipgpe.lhy_coefficient(a_s, a_dd)),
)

# Modulated supersolid seed below the roton spinodal a_rot* = 92.32 a0
seed = dipgpe.normalize(grid, (torch.exp(-(x*x + y*y)/2) * (1 + 0.3 * torch.cos(2*math.pi*z/4.4))).to(grid.dtype), N)
psi, info = dipgpe.ground_state(model, seed, preconditioner="combined")
print(f"E/N = {float(info['energy'])/N:.6f} ħω⊥  ({info['iterations']} CG iterations)")`,
    },
    spgpe: {
      file: "examples/full_spgpe_detailed_balance.py",
      code: `import math, torch, dipgpe

# Full microscopic SPGPE: growth damping γ + number-conserving scattering ε (1/|k| kernel)
grid = dipgpe.Grid((32, 32, 32), 16.0, dtype=torch.complex64, device="cuda")
a_s, T, mu, cutoff = 0.05, 2.0, 4.0, 10.0
model = dipgpe.GPE(grid, dipgpe.Potential(dipgpe.harmonic(grid)), dipgpe.Contact(4 * math.pi * a_s))

# Exact Rooney–Bradley–Blakie (2012) microscopic 3D scattering amplitude M0
M0 = dipgpe.scattering_amplitude(a_s, temperature=T, mu=mu, cutoff=cutoff)

# Set gamma=0.0 for pure canonical energy damping at strictly conserved N,
# or gamma>0 for full grand-canonical SPGPE with exact nonlinear Gibbs detailed balance.
bath = dipgpe.Bath(
    gamma=0.02, temperature=T, mu=mu, cutoff=cutoff,
    scattering=M0, scattering_kernel="coulomb", seed=42,
)

# Evolve a batch of 16 independent stochastic trajectories simultaneously on GPU
psi = dipgpe.normalize(grid, dipgpe.gaussian(grid), 200.0).expand(16, *grid.shape).clone()
stepper = dipgpe.SplitStep(model, dt=0.005, bath=bath)
psi = stepper.evolve(psi, 1000)
print("Mean atom number:", float(dipgpe.norm(grid, psi).mean()))`,
    },
    hfb: {
      file: "examples/finite_temperature_hfb.py",
      code: `import math, torch, dipgpe

# 1. Self-consistent modal HFB–Popov with exact semiclassical UV tail
grid = dipgpe.Grid((24, 24, 24), 14.0, dtype=torch.complex128, device="cuda")
a_s, a_dd = 0.06, 0.05
model = dipgpe.GPE(
    grid,
    dipgpe.Potential(dipgpe.harmonic(grid)),
    dipgpe.Contact(4 * math.pi * a_s),
    dipgpe.Dipolar(grid, 4 * math.pi * a_dd, direction=(0, 0, 1), cutoff="sphere"),
    dipgpe.LHY(dipgpe.lhy_coefficient(a_s, a_dd)),
)

seed = dipgpe.normalize(grid, dipgpe.gaussian(grid), 100.0)
psi0, n_th, info = dipgpe.hfb.hfb_popov(model, seed, temperature=2.0, n_modes=12, semiclassical_tail=True)
print(f"Condensate fraction N0/N = {info['condensate_fraction']:.4f},  μ = {info['mu']:.4f}")

# 2. 3D dipolar Bogoliubov thermal-fluctuation LDA term (Sánchez-Baena et al. 2023)
model_T = dipgpe.GPE(
    grid, dipgpe.Potential(dipgpe.harmonic(grid)), dipgpe.Contact(4 * math.pi * a_s),
    dipgpe.Dipolar(grid, 4 * math.pi * a_dd, cutoff="sphere"),
    dipgpe.LHY(dipgpe.lhy_coefficient(a_s, a_dd)),
    dipgpe.hfb.ThermalFluctuation(a_s, a_dd, temperature=2.0),
)
psi_T, info_T = dipgpe.ground_state(model_T, psi0, preconditioner="combined")`,
    },
    bdg: {
      file: "examples/bdg_and_saddle_barrier.py",
      code: `import torch, dipgpe

# 1. Matrix-free Bogoliubov–de Gennes excitations with Bloch quasi-momentum q
grid = dipgpe.Grid(128, 16.0, dtype=torch.complex128, device="cuda")
model = dipgpe.GPE(grid, dipgpe.Potential(dipgpe.harmonic(grid)), dipgpe.Contact(5.0))
psi_gs, _ = dipgpe.ground_state(model, dipgpe.normalize(grid, dipgpe.gaussian(grid)))

omega, modes, info = dipgpe.bdg.bogoliubov(model, psi_gs, q=0.0, n_modes=6, tol=1e-8)
print("Lowest BdG frequencies:", [round(w, 6) for w in omega.tolist()])

# 2. Minimum energy path (string method) + Newton saddle refinement & Morse index
x = grid.x64[0]
odd_seed = dipgpe.normalize(grid, (x * torch.exp(-x * x / 2)).to(grid.dtype))
space = dipgpe.mep.FieldSpace(model)
init_path = dipgpe.mep.path_through(space, [psi_gs, odd_seed, -psi_gs], n_images=9)
path, s_info = dipgpe.mep.string_method(space, init_path, step=0.5)

saddle, r_info = dipgpe.mep.refine_saddle(model, path[s_info["saddle"]])
lam, _, _ = dipgpe.bdg.constrained_hessian(model, saddle, n_modes=3)
print(f"Barrier ΔE = {s_info['barrier']:.6f},  Morse index = {int((lam < 0).sum())}")`,
    },
  };

  let currentExampleKey = "kohn";

  function showExample(key) {
    currentExampleKey = key;
    const ex = EXAMPLES[key];
    document.querySelectorAll(".code-tab").forEach((t) => t.classList.toggle("active", t.dataset.example === key));
    document.getElementById("code-filename").textContent = ex.file;
    document.getElementById("example-code").innerHTML = highlightPython(ex.code);
  }

  document.querySelectorAll(".code-tab").forEach((tab) => {
    tab.addEventListener("click", () => showExample(tab.dataset.example));
  });

  document.getElementById("copy-example-btn").addEventListener("click", function () {
    const ex = EXAMPLES[currentExampleKey];
    if (navigator.clipboard) {
      navigator.clipboard.writeText(ex.code).then(() => flashCopy(this));
    }
  });

  showTerm("kinetic");
  showExample("kohn");

  /* ── Searchable API Reference ──────────────────────────────────────────── */
  const API_ITEMS = [
    {
      name: "Grid",
      kind: "class",
      module: "dipgpe.grid",
      cat: "core",
      sig: "dipgpe.Grid(shape, length, *, dtype=torch.complex64, device='cpu')",
      desc: "Uniform periodic box [−L/2, L/2) in 1D, 2D or 3D. Provides float64 coordinates/wavenumbers (x64, k64), FFTs, and double-precision integration.",
    },
    {
      name: "GPE",
      kind: "class",
      module: "dipgpe.model",
      cat: "core",
      sig: "dipgpe.GPE(grid, *terms)",
      desc: "Composes a Grid with any combination of local, nonlocal (Rotation, Twist), and dissipative (ThreeBodyLoss) physics terms.",
    },
    {
      name: "Potential",
      kind: "class",
      module: "dipgpe.terms",
      cat: "core",
      sig: "dipgpe.Potential(V)",
      desc: "Static tensor V(x) or time-dependent callable t -> V(x, t). Pair with helpers dipgpe.harmonic(...) and dipgpe.gaussian_obstacle(...).",
    },
    {
      name: "Contact",
      kind: "class",
      module: "dipgpe.terms",
      cat: "core",
      sig: "dipgpe.Contact(g)",
      desc: "Contact interaction g|ψ|² (energy density ½g|ψ|⁴). g may be a constant or callable t -> g(t) for scattering-length ramps.",
    },
    {
      name: "Dipolar",
      kind: "class",
      module: "dipgpe.terms",
      cat: "core",
      sig: "dipgpe.Dipolar(grid, g_dd, direction=(0, 0, 1), cutoff='sphere', radius=None, height=None)",
      desc: "3D dipole–dipole convolution via real FFTs with 'sphere', 'tube', 'cylinder', or periodic (None) cut-offs and Bloch-shifted linear response.",
    },
    {
      name: "Quasi2DDipolar",
      kind: "class",
      module: "dipgpe.terms",
      cat: "core",
      sig: "dipgpe.Quasi2DDipolar(grid, g_dd, l_z=1.0)",
      desc: "In-plane dipolar kernel of a flattened 2D gas frozen in a harmonic z ground state of width l_z (Linscott & Blakie Eq. 15).",
    },
    {
      name: "LHY",
      kind: "class",
      module: "dipgpe.terms",
      cat: "core",
      sig: "dipgpe.LHY(gamma)",
      desc: "Lee–Huang–Yang quantum-fluctuation term γ|ψ|³ (energy 2/5 γ|ψ|⁵). Use dipgpe.lhy_coefficient(a_s, a_dd) and dipgpe.q5(eps_dd).",
    },
    {
      name: "Rotation & Twist",
      kind: "class",
      module: "dipgpe.terms",
      cat: "core",
      sig: "dipgpe.Rotation(omega)  |  dipgpe.Twist(q, axis=-1)",
      desc: "Rotation applies −Ω L_z exactly inside the split step (2D/3D). Twist imposes Bloch phase twist e^{iqx} for superfluid-fraction ground states.",
    },
    {
      name: "ThreeBodyLoss",
      kind: "class",
      module: "dipgpe.terms",
      cat: "core",
      sig: "dipgpe.ThreeBodyLoss(L3)",
      desc: "Dissipative three-body loss −i(L_3/2)|ψ|⁴ (dρ/dt = −L_3 ρ³). Applied via exact midpoint decay in SplitStep; excluded from Hamiltonian diagnostics.",
    },
    {
      name: "SplitStep",
      kind: "class",
      module: "dipgpe.stepper",
      cat: "dynamics",
      sig: "dipgpe.SplitStep(model, dt, scheme=STRANG, *, imaginary=False, keep_norm=False, t0=0.0, bath=None)",
      desc: "Pseudo-spectral time stepper (STRANG 2nd order, YOSHIDA4 4th order) with fused CUDA kernels, batch support, rotation, three-body loss, and SPGPE baths.",
    },
    {
      name: "max_stable_dt",
      kind: "func",
      module: "dipgpe.stepper",
      cat: "dynamics",
      sig: "dipgpe.max_stable_dt(grid, scheme=STRANG, safety=0.8)",
      desc: "Returns the safe real-time step size avoiding split-step resonance instability (dt < dx²/π on a 2D square grid).",
    },
    {
      name: "Bath",
      kind: "class",
      module: "dipgpe.bath",
      cat: "dynamics",
      sig: "dipgpe.Bath(gamma, temperature, mu, cutoff=None, seed=0, spectrum='classical', profile=None, scattering=0.0, scattering_kernel='local')",
      desc: "Thermal reservoir for simple-growth and full microscopic SPGPE (number damping γ + norm-conserving scattering ε with local or 3D 1/|k| kernel, plus optional Bose coloured noise or k-profile).",
    },
    {
      name: "scattering_amplitude",
      kind: "func",
      module: "dipgpe.bath",
      cat: "dynamics",
      sig: "dipgpe.scattering_amplitude(a_s, temperature, mu, cutoff)",
      desc: "Microscopic 3D Rooney–Bradley–Blakie (2012) scattering prefactor M_0 = 16π a_s² T / (exp((ε_cut − μ)/T) − 1) for scattering_kernel='coulomb'.",
    },
    {
      name: "ground_state",
      kind: "func",
      module: "dipgpe.minimize",
      cat: "states",
      sig: "dipgpe.ground_state(model, psi, *, tol=None, max_iter=200000, max_angle=0.05, preconditioner='kinetic', reuse=True, t=0.0, live=None)",
      desc: "Direct energy minimization on the sphere ‖ψ‖² = N by preconditioned Riemannian nonlinear CG ('kinetic' or 'combined' preconditioner; geodesic operator reuse).",
    },
    {
      name: "string_method",
      kind: "func",
      module: "dipgpe.mep",
      cat: "states",
      sig: "dipgpe.mep.string_method(space, images, *, step=0.5, tol=None, climb=True, fixed_ends=True, sector=None)",
      desc: "Computes minimum energy paths and climbing-image saddle points on the norm sphere using upwind tangents and cubic-spline arc-length redistribution.",
    },
    {
      name: "refine_saddle",
      kind: "func",
      module: "dipgpe.mep",
      cat: "states",
      sig: "dipgpe.mep.refine_saddle(model, psi, *, mu=None, tol=None, linear_tol=0.01, max_newton=30, deflate=None, t=0.0, sector=None)",
      desc: "Polishes stationary states of arbitrary Morse index at fixed N or fixed μ using inexact Newton–MINRES on the indefinite Hessian M = L + 2X.",
    },
    {
      name: "bogoliubov",
      kind: "func",
      module: "dipgpe.bdg",
      cat: "spectra",
      sig: "dipgpe.bdg.bogoliubov(model, psi0, q=0.0, n_modes=6, axis=-1, tol=1e-6, deflate=None, x0=None, t=0.0)",
      desc: "Matrix-free Bogoliubov–de Gennes excitation spectrum at Bloch quasi-momentum q by block LOBPCG on L g = ω² M⁻¹ g (double precision).",
    },
    {
      name: "constrained_hessian",
      kind: "func",
      module: "dipgpe.bdg",
      cat: "spectra",
      sig: "dipgpe.bdg.constrained_hessian(model, psi0, n_modes=3, tol=1e-6, deflate=None, sector=None, mu=None, t=0.0)",
      desc: "Lowest eigenvalues of the energy Hessian M = L + 2X on the norm sphere (or grand canonical at fixed μ) to certify the Morse index of a saddle.",
    },
    {
      name: "hfb_popov",
      kind: "func",
      module: "dipgpe.hfb",
      cat: "spectra",
      sig: "dipgpe.hfb.hfb_popov(model, psi0, temperature, *, total_atoms=None, n_modes=16, semiclassical_tail=True, quantum_depletion=False, tol=1e-5)",
      desc: "Self-consistent modal Hartree–Fock–Bogoliubov–Popov solver in 1D/2D/3D with gapless Popov modes, exact Bose occupations, and semiclassical UV closure.",
    },
    {
      name: "ThermalFluctuation",
      kind: "class",
      module: "dipgpe.hfb",
      cat: "spectra",
      sig: "dipgpe.hfb.ThermalFluctuation(a_s, a_dd, temperature, *, angle_points=32)",
      desc: "3D dipolar Bogoliubov thermal free-energy term f_th(n, T) and chemical-potential shift ∂f_th/∂n (Sánchez-Baena et al. 2023); plugs directly into GPE.",
    },
    {
      name: "semiclassical_density",
      kind: "func",
      module: "dipgpe.hfb",
      cat: "spectra",
      sig: "dipgpe.hfb.semiclassical_density(ndim, V_hf, mu, temperature, e_cut=0.0)",
      desc: "Exact local semiclassical Hartree–Fock thermal density integral in 1D, 2D (closed form) or 3D above energy cutoff e_cut.",
    },
    {
      name: "find_vortices & find_vortex_points",
      kind: "func",
      module: "dipgpe.vortices",
      cat: "tools",
      sig: "dipgpe.vortices.find_vortices(grid, psi, *, min_density=0.0, refine=False)  |  find_vortex_points(grid, psi, *, min_density=0.0)",
      desc: "Detects quantized 2D vortices (sub-cell bilinear or spectral Newton positions and charges) and 3D vortex-line plaquette piercings with line_components grouping.",
    },
    {
      name: "energy_spectra",
      kind: "func",
      module: "dipgpe.spectra",
      cat: "tools",
      sig: "dipgpe.spectra.energy_spectra(grid, psi)",
      desc: "Nore–Abid–Brachet Helmholtz decomposition into incompressible, compressible, and quantum-pressure kinetic energies and angle-integrated spectra E(k).",
    },
    {
      name: "wigner_noise & bogoliubov_noise",
      kind: "func",
      module: "dipgpe.noise",
      cat: "tools",
      sig: "dipgpe.noise.wigner_noise(grid, temperature, ...)  |  bogoliubov_noise(grid, modes, temperature, occupation='wigner')",
      desc: "Truncated-Wigner initial fluctuations in free plane-wave × Hermite–Gauss modes or exact tube Bogoliubov modes, with bogoliubov_amplitudes mode thermometer.",
    },
    {
      name: "OscillatorUnits",
      kind: "class",
      module: "dipgpe.units",
      cat: "tools",
      sig: "dipgpe.units.OscillatorUnits(mass_amu, omega)",
      desc: "Converts SI parameters (Bohr radii, atoms/μm, μm, angular frequency rad/s) to and from DipGPE's dimensionless oscillator units (ℏ = m = 1).",
    },
    {
      name: "Run & LiveRun",
      kind: "class",
      module: "dipgpe.runs / dipgpe.live",
      cat: "tools",
      sig: "dipgpe.runs.Run(name, params)  |  dipgpe.live.LiveRun(directory, title, total, port=8765)",
      desc: "Permanent provenance records (parameters, git commit/diff, environment, SHA256 MANIFEST) and live browser dashboard with 2D/3D field playback and HTML/GIF export.",
    },
  ];

  const apiGrid = document.getElementById("api-grid");
  const apiEmpty = document.getElementById("api-empty");
  const apiSearch = document.getElementById("api-search");
  let activeCat = "all";

  function renderApi() {
    const q = apiSearch.value.trim().toLowerCase();
    const filtered = API_ITEMS.filter((item) => {
      if (activeCat !== "all" && item.cat !== activeCat) return false;
      if (!q) return true;
      return (
        item.name.toLowerCase().includes(q) ||
        item.module.toLowerCase().includes(q) ||
        item.sig.toLowerCase().includes(q) ||
        item.desc.toLowerCase().includes(q)
      );
    });

    apiGrid.innerHTML = filtered
      .map(
        (item) => `
      <article class="api-card">
        <div class="api-card-head">
          <span class="api-kind">${item.kind}</span>
          <span class="api-module">${escapeHtml(item.module)}</span>
        </div>
        <pre class="api-sig"><code>${escapeHtml(item.sig)}</code></pre>
        <p class="api-desc">${escapeHtml(item.desc)}</p>
      </article>`
      )
      .join("");

    apiEmpty.classList.toggle("hidden", filtered.length > 0);
  }

  document.querySelectorAll(".filter-chip").forEach((chip) => {
    chip.addEventListener("click", () => {
      document.querySelectorAll(".filter-chip").forEach((c) => c.classList.remove("active"));
      chip.classList.add("active");
      activeCat = chip.dataset.cat;
      renderApi();
    });
  });

  apiSearch.addEventListener("input", renderApi);
  renderApi();

  /* ── Physics & Math Theory Chapters + KaTeX Auto-Render ────────────────── */
  function showTheoryChapter(chapter, scrollToSection = false) {
    const panel = document.getElementById(`theory-${chapter}`);
    if (!panel) return;
    document.querySelectorAll(".theory-tab").forEach((tab) => {
      const on = tab.dataset.chapter === chapter;
      tab.classList.toggle("active", on);
      tab.setAttribute("aria-selected", on ? "true" : "false");
    });
    document.querySelectorAll(".theory-panel").forEach((p) => {
      p.classList.toggle("active", p.id === `theory-${chapter}`);
    });
    if (scrollToSection) {
      const sec = document.getElementById("theory");
      if (sec) sec.scrollIntoView({ behavior: "smooth", block: "start" });
    }
  }

  document.querySelectorAll(".theory-tab").forEach((tab) => {
    tab.addEventListener("click", () => showTheoryChapter(tab.dataset.chapter, false));
  });

  document.querySelectorAll(".pager-btn[data-goto]").forEach((btn) => {
    btn.addEventListener("click", () => showTheoryChapter(btn.dataset.goto, true));
  });

  const inspTheoryLink = document.getElementById("insp-theory-link");
  if (inspTheoryLink) {
    inspTheoryLink.addEventListener("click", (e) => {
      e.preventDefault();
      showTheoryChapter(inspTheoryLink.dataset.chapter || "egpe", true);
    });
  }

  function applyHashChapter() {
    const h = window.location.hash;
    if (h && h.startsWith("#theory-")) {
      showTheoryChapter(h.slice("#theory-".length), false);
    }
  }
  window.addEventListener("hashchange", applyHashChapter);
  applyHashChapter();

  function renderTheoryMath() {
    if (typeof window.renderMathInElement !== "function") return false;
    const theoryRoot = document.getElementById("theory");
    if (!theoryRoot) return true;
    window.renderMathInElement(theoryRoot, {
      delimiters: [
        { left: "\\[", right: "\\]", display: true },
        { left: "\\(", right: "\\)", display: false },
      ],
      throwOnError: false,
      strict: "ignore",
    });
    return true;
  }

  if (!renderTheoryMath()) {
    window.addEventListener("load", () => {
      renderTheoryMath();
    });
  }

  /* ── Multi-Format Citation Widget & File Downloads ─────────────────────── */
  const CITATIONS = {
    bibtex: {
      file: "dipgpe.bib",
      text: `@software{Wong_DipGPE_2026,
  author  = {Wong, Wai Kui},
  title   = {{DipGPE}: a GPU pseudo-spectral solver for extended
             Gross--Pitaevskii equations},
  version = {0.1.0},
  year    = {2026},
  license = {GPL-3.0-or-later},
  url     = {https://github.com/kuchris/dipgpe-py},
  orcid   = {https://orcid.org/0009-0003-4244-809X}
}`,
    },
    aps: {
      file: "APS_citation.txt",
      text: `W. K. Wong, DipGPE: a GPU pseudo-spectral solver for extended Gross–Pitaevskii equations, v0.1.0 (2026), https://github.com/kuchris/dipgpe-py.`,
    },
    apa: {
      file: "APA_citation.txt",
      text: `Wong, W. K. (2026). DipGPE: a GPU pseudo-spectral solver for extended Gross–Pitaevskii equations (Version 0.1.0) [Computer software]. https://github.com/kuchris/dipgpe-py`,
    },
    ris: {
      file: "dipgpe.ris",
      text: `TY  - COMP
AU  - Wong, Wai Kui
TI  - DipGPE: a GPU pseudo-spectral solver for extended Gross-Pitaevskii equations
PY  - 2026
ET  - 0.1.0
UR  - https://github.com/kuchris/dipgpe-py
N1  - License: GPL-3.0-or-later; ORCID: https://orcid.org/0009-0003-4244-809X
ER  -`,
    },
  };

  let activeCite = "bibtex";
  const citeCodeEl = document.getElementById("cite-code");
  const citeFileEl = document.getElementById("cite-filename");
  const copyCiteBtn = document.getElementById("copy-cite-btn");

  function showCitation(key) {
    const c = CITATIONS[key];
    if (!c || !citeCodeEl) return;
    activeCite = key;
    document.querySelectorAll(".cite-tab").forEach((t) => {
      const on = t.dataset.cite === key;
      t.classList.toggle("active", on);
      t.setAttribute("aria-selected", on ? "true" : "false");
    });
    citeFileEl.textContent = c.file;
    citeCodeEl.textContent = c.text;
  }

  function downloadText(filename, content, mime = "text/plain;charset=utf-8") {
    const blob = new Blob([content + "\n"], { type: mime });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = filename;
    document.body.appendChild(a);
    a.click();
    a.remove();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  }

  document.querySelectorAll(".cite-tab").forEach((tab) => {
    tab.addEventListener("click", () => showCitation(tab.dataset.cite));
  });

  if (copyCiteBtn) {
    copyCiteBtn.addEventListener("click", () => {
      const c = CITATIONS[activeCite];
      if (c && navigator.clipboard) {
        navigator.clipboard.writeText(c.text).then(() => flashCopy(copyCiteBtn));
      }
    });
  }

  const dlBibBtn = document.getElementById("dl-bib-btn");
  if (dlBibBtn) {
    dlBibBtn.addEventListener("click", () => downloadText("dipgpe.bib", CITATIONS.bibtex.text, "application/x-bibtex"));
  }
  const dlRisBtn = document.getElementById("dl-ris-btn");
  if (dlRisBtn) {
    dlRisBtn.addEventListener("click", () => downloadText("dipgpe.ris", CITATIONS.ris.text, "application/x-research-info-systems"));
  }

  showCitation("bibtex");
})();
