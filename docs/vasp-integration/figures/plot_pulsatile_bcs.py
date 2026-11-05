"""One cycle of the pulsatile boundary data of VaSP's aneurysm problem, as pulsatile_bcs.py computes them:

    python docs/vasp-integration/figures/plot_pulsatile_bcs.py <VaSP>/src/vasp/simulations <output.png>
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from pulsatile_bcs import WomersleyProfile, cosine_ramp, fourier_series, read_fourier_coefficients  # noqa: E402

source, output = Path(sys.argv[1]), sys.argv[2]
PERIOD, Q_MEAN, P_MEAN, MMHG = 0.951, 1.25e-6, 11200.0, 133.322
RADIUS = 1.7893e-3  # the inlet of final_mesh_100k
BLUE, ORANGE, GREY, INK, MUTED = "#2a78d6", "#eb6834", "#8a8984", "#0b0b0b", "#52514e"

flow = read_fourier_coefficients(source / "FC_MCA_10") * Q_MEAN
pressure = read_fourier_coefficients(source / "FC_Pressure")

plt.rcParams.update({"font.size": 10, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
                     "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": "#e6e5e0", "grid.linewidth": 0.6})
fig, axes = plt.subplots(1, 3, figsize=(13, 3.8), layout="constrained", facecolor="#fcfcfb")
for ax in axes:
    ax.set_facecolor("#fcfcfb")

# 1. The flow rate, with VaSP's cosine ramp over the first 0.25 s
t = np.linspace(0.0, 2 * PERIOD, 2000)
q = fourier_series(flow, PERIOD, t).real * 1e6
ramp = np.array([cosine_ramp(s, 0.25) for s in t])
ax = axes[0]
ax.plot(t, q, color=BLUE, lw=2, label="Q(t)")
ax.plot(t, ramp * q, color=ORANGE, lw=2, ls="--", label="with the 0.25 s ramp")
ax.set(xlabel="t [s]", ylabel="flow rate [mL/s]", title="Inflow, FC_MCA_10 × Q_mean")
ax.legend(frameon=False, loc="lower center")

# 2. The interface pressure: VaSP's modulus of the series, and its real part
t = np.linspace(0.0, PERIOD, 1000)
s = fourier_series(pressure, PERIOD, t)
ax = axes[1]
for level in (70, 110):
    ax.axhline(level, color=GREY, lw=1, ls=":")
ax.text(PERIOD, 110, "70–110 mmHg in VaSP's docs", color=MUTED, ha="right", va="bottom", fontsize=8)
ax.plot(t, P_MEAN * np.abs(s) / MMHG, color=BLUE, lw=2, label="P_mean |s(t)| (VaSP)")
ax.plot(t, P_MEAN * s.real / MMHG, color=ORANGE, lw=2, ls="--", label="P_mean Re s(t)")
ax.set(xlabel="t [s]", ylabel="pressure [mmHg]", title="Interface pressure, FC_Pressure × P_mean")
ax.legend(frameon=False, loc="upper right", bbox_to_anchor=(1.0, 0.93))

# 3. The inlet profile at peak flow and at the fastest deceleration, for VaSP's viscosity mu_f and for the
# kinematic one
t = np.linspace(0.0, PERIOD, 4000)
q = fourier_series(flow, PERIOD, t).real
phases = {"peak flow": t[np.argmax(q)], "fastest deceleration": t[np.argmin(np.gradient(q, t))]}
y = np.linspace(-1.0, 1.0, 201)
points = np.vstack([y * RADIUS, 0 * y, 0 * y])
ax = axes[2]
for nu, color, label in ((3.5e-3, BLUE, "ν = 3.5e-3 (VaSP)"), (3.5e-6, ORANGE, "ν = 3.5e-6")):
    profile = WomersleyProfile(flow, PERIOD, nu, [0, 0, 0], RADIUS, [0, 0, -1])
    modes = profile.modes(points)
    for (phase, s), style in zip(phases.items(), ("-", "--"), strict=True):
        ax.plot(y, profile.axial_velocity(modes, s), color=color, lw=2, ls=style, label=f"{label}, {phase}")
ax.set(xlabel="r / R", ylabel="axial velocity [m/s]", title="Inlet profile, R = 1.79 mm (100k)")
ax.legend(frameon=False, fontsize=8, loc="lower center")

fig.savefig(output, dpi=150, facecolor=fig.get_facecolor())
