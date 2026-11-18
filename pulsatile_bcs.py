# Copyright (C) 2026 Ottar Hellan
#
# SPDX-License-Identifier: MIT

"""The pulsatile boundary data of VaSP's aneurysm problem (VaSP v1.1, ``src/vasp/simulations/aneurysm.py``):
a Womersley inflow of a flow waveform given by Fourier coefficients, and an interface pressure given by
another Fourier series, each ramped up from rest by a cosine ramp. Written from the formulas, with numpy and
scipy only, so that it runs with dolfinx.

**Coefficient files.** VaSP's ``FC_MCA_10`` (flow) and ``FC_Pressure`` (pressure) hold one pair (A_n, B_n)
per line for n = 0, 1, ..., after an optional ``#`` comment line. VaSP combines a pair into the complex
coefficient C_n = A_n - i B_n, so that its series

    s(t) = sum_n C_n exp(i n omega t),    omega = 2 pi / period,

has the real part sum_n (A_n cos(n omega t) + B_n sin(n omega t)). Both files have A_0 = 1 and B_0 = 0, so
the real part has the time mean 1, and VaSP scales it by a mean value:

- **Flow rate:** Q(t) = Q_mean Re s(t), with Q_mean = 1.25e-6 m^3/s in the aneurysm problem.
- **Interface pressure:** P(t) = P_mean |s(t)|, with P_mean = 11200 Pa. VaSP takes the modulus of the
  complex sum, not its real part. With ``FC_Pressure`` the modulus is up to 0.062 P_mean (5.2 mmHg) above
  the real part within a cycle, and has the time mean 1.011 P_mean. This follows VaSP; see
  4778c49:docs/vasp-integration/measurement-caveats.md.

**Ramps.** VaSP multiplies the inflow by 1/2 - cos(pi t / 0.25) / 2 for t < 0.25 s, and the pressure by the
same ramp over [0, 0.2] s. Its pre-deformation (``predeform.py``) has the same ramps over [0, 0.2] s for a steady
inflow and over [0.2, 0.9] s for a steady pressure, the time mean of P(t) over a cycle
(``FourierPressure.cycle_mean``).

**Womersley profile.** Fully developed pulsatile flow in a straight circular pipe of radius R, for a flow
rate Q(t) = Re sum_n Q_n exp(i n omega t), has the axial velocity

    w(r, t) = 2 Q_0 / (pi R^2) (1 - y^2)
              + Re sum_{n >= 1} Q_n / (pi R^2) (1 - J_0(b_n y) / J_0(b_n)) / (1 - 2 J_1(b_n) / (b_n J_0(b_n)))
                    exp(i n omega t),

with y = r / R, b_n = i^{3/2} alpha_n and the Womersley numbers alpha_n = R sqrt(n omega / nu). Each mode
carries the flux Q_n: the integral of 1 - J_0(b y) / J_0(b) over the disc is pi R^2 (1 - 2 J_1(b) / (b J_0(b))).
On an inlet, r is the distance from the inlet centre within the inlet plane, and the velocity is -w times
the outward normal. Like VaSP, the profile is not cut off at r = R: on an inlet that is not a circle, the
points with r > R get the continuation of the profile, which is negative for the steady part.

VaSP passes the dynamic viscosity mu_f = 3.5e-3 Pa s where the profile needs the kinematic one, so its
Womersley numbers are those of a 1000 times more viscous fluid. ``womersley_nu`` defaults to VaSP's value in
aneurismFSI.solve, for the comparison, and that is logged in 4778c49:docs/vasp-integration/measurement-caveats.md
as well.
"""

from pathlib import Path

import numpy as np
from scipy.special import jv


def read_fourier_coefficients(path):
    """The complex coefficients C_n = A_n - i B_n of the VaSP coefficient file at ``path``."""
    pairs = np.loadtxt(Path(path), comments="#", ndmin=2)
    if pairs.shape[1] != 2:
        raise ValueError(f"{path}: expected two columns (A_n, B_n), found {pairs.shape[1]}")
    return pairs[:, 0] - 1j * pairs[:, 1]


def fourier_series(coefficients, period, t):
    """The complex sum of C_n exp(i n omega t) at the time or times ``t``."""
    n = np.arange(len(coefficients))
    phases = np.exp(1j * (2.0 * np.pi / period) * np.multiply.outer(np.asarray(t, dtype=float), n))
    return phases @ np.asarray(coefficients)


def cosine_ramp(t, t_end, t_start=0.0):
    """VaSP's ramp: 0 before ``t_start``, 1/2 - cos(pi (t - t_start) / (t_end - t_start)) / 2 up to ``t_end``,
    and 1 after. With ``t_end=None``, no ramp: 1."""
    if t_end is None or t >= t_end:
        return 1.0
    if t < t_start:
        return 0.0
    return 0.5 - 0.5 * np.cos(np.pi * (t - t_start) / (t_end - t_start))


def linear_ramp(t, t_end, t_start=0.0):
    """The linear ramp of the steady set-up: 0 before ``t_start``, (t - t_start) / (t_end - t_start) up to
    ``t_end``, and 1 after. With ``t_start=0`` it is min(t / t_end, 1) for t >= 0, to the last bit. With
    ``t_end=None``, no ramp: 1."""
    if t_end is None or t >= t_end:
        return 1.0
    if t < t_start:
        return 0.0
    return (t - t_start) / (t_end - t_start)


class FourierPressure:
    """VaSP's interface pressure P(t) = ramp(t) P_mean |sum_n C_n exp(i n omega t)|, with its cosine ramp
    over [0, ``t_ramp``]."""

    def __init__(self, coefficients, period, P_mean, t_ramp):
        self.coefficients = np.asarray(coefficients, dtype=complex)
        self.period, self.P_mean, self.t_ramp = period, P_mean, t_ramp

    def ramp(self, t):
        return cosine_ramp(t, self.t_ramp)

    def __call__(self, t):
        return self.ramp(t) * self.P_mean * float(np.abs(fourier_series(self.coefficients, self.period, t)))

    def cycle_mean(self, num_samples=4096):
        """The time mean over one cycle of P_mean |sum_n C_n exp(i n omega t)|, without the ramp: the steady
        pressure of VaSP's pre-deformation (``P_final`` of ``predeform.py``). The rule of ``num_samples``
        equally spaced points is exact for a trigonometric polynomial of degree below ``num_samples``, and
        converges as fast as the Fourier coefficients of the modulus decay."""
        t = np.arange(num_samples) * (self.period / num_samples)
        return self.P_mean * float(np.abs(fourier_series(self.coefficients, self.period, t)).mean())


class WomersleyProfile:
    """The Womersley inflow of the flow rate Q(t) = Re sum_n Q_n exp(i n omega t), with ``flow_coefficients``
    Q_n in m^3/s, on a planar inlet with centre ``center``, radius ``radius`` and outward unit normal
    ``normal``, for the kinematic viscosity ``nu``.

    ``modes(x)`` evaluates the radial part of every mode at the points ``x`` (shape (3, n)), once, and
    ``velocity(modes, t)`` combines them at the time t, so a time step costs one small matrix product.
    The instance is also a callable for ``Function.interpolate``, at the time set by ``set_time``.
    """

    def __init__(self, flow_coefficients, period, nu, center, radius, normal):
        self.Q = np.asarray(flow_coefficients, dtype=complex)
        self.period, self.nu, self.radius = period, nu, radius
        self.center = np.asarray(center, dtype=float)
        self.normal = np.asarray(normal, dtype=float) / np.linalg.norm(normal)
        n = np.arange(1, len(self.Q))
        self.alpha = radius * np.sqrt(n * (2.0 * np.pi / period) / nu)
        self.b = self.alpha * np.exp(0.75j * np.pi)  # i^{3/2} alpha
        self.j0_b = jv(0, self.b)
        self.flux_factor = 1.0 - 2.0 * jv(1, self.b) / (self.b * self.j0_b)
        self.t = 0.0

    def flow_rate(self, t):
        """Q(t), the flux that the profile carries on a circular inlet."""
        return float(fourier_series(self.Q, self.period, t).real)

    def radial_distance(self, x):
        """The distance r of the points ``x`` (shape (3, n)) from the centre, within the inlet plane."""
        offset = x - self.center[:, None]
        along = self.normal @ offset
        return np.sqrt(np.maximum(np.sum(offset**2, axis=0) - along**2, 0.0))

    def modes(self, x):
        """The radial parts of the modes at the points ``x``: a complex array (number of modes, n) whose row
        n, times exp(i n omega t), summed and taken the real part of, is the axial velocity w."""
        y = self.radial_distance(x) / self.radius
        area = np.pi * self.radius**2
        rows = np.empty((len(self.Q), len(y)), dtype=complex)
        rows[0] = 2.0 * self.Q[0] / area * (1.0 - y**2)
        rows[1:] = (self.Q[1:, None] / area) * (1.0 - jv(0, np.multiply.outer(self.b, y)) / self.j0_b[:, None]) \
            / self.flux_factor[:, None]
        return rows

    def axial_velocity(self, modes, t):
        """The axial velocity w at the points of ``modes`` at the time t."""
        n = np.arange(len(self.Q))
        return (np.exp(1j * (2.0 * np.pi / self.period) * t * n) @ modes).real

    def velocity(self, modes, t):
        """The velocity -w n at the points of ``modes`` at the time t, of shape (n, 3)."""
        return -np.outer(self.axial_velocity(modes, t), self.normal)

    def set_time(self, t):
        self.t = float(t)

    def __call__(self, x):
        return self.velocity(self.modes(x), self.t).T
