# Copyright (C) 2026 Ottar Hellan
#
# SPDX-License-Identifier: MIT

"""Tests of pulsatile_bcs.py: the Womersley profile carries the prescribed flow rate and reduces to Poiseuille
flow, and the Fourier series have the means of their coefficients. The tests with VaSP's own coefficient
files run when a VaSP checkout is at ``VASP_SOURCE`` (default ~/code/VaSP)."""

import os
from pathlib import Path

import numpy as np
import pytest

from pulsatile_bcs import (
    FourierPressure,
    WomersleyProfile,
    cosine_ramp,
    fourier_series,
    linear_ramp,
    read_fourier_coefficients,
)

VASP_SIMULATIONS = Path(os.environ.get("VASP_SOURCE", Path.home() / "code/VaSP")) / "src/vasp/simulations"
needs_vasp = pytest.mark.skipif(not (VASP_SIMULATIONS / "FC_MCA_10").exists(),
                                reason=f"VaSP's coefficient files not found in {VASP_SIMULATIONS}")

PERIOD = 0.951
# A tilted inlet plane, off the origin
CENTER = np.array([0.01, -0.02, 0.03])
NORMAL = np.array([1.0, 2.0, -2.0]) / 3.0
RADIUS = 2e-3
NU = 3.5e-6


def disc_quadrature(radius, center, normal, n_r=40, n_theta=64):
    """Points (3, n) and weights of a quadrature on the disc, Gauss-Legendre in r (exact for the Bessel
    profiles to rounding at this order) and the trapezoidal rule in the angle."""
    r, w_r = np.polynomial.legendre.leggauss(n_r)
    r, w_r = 0.5 * radius * (r + 1.0), 0.5 * radius * w_r
    theta = np.linspace(0.0, 2.0 * np.pi, n_theta, endpoint=False)
    e1 = np.cross(normal, [1.0, 0.0, 0.0] if abs(normal[0]) < 0.9 else [0.0, 1.0, 0.0])
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(normal, e1)
    rr, tt = np.meshgrid(r, theta, indexing="ij")
    points = center[:, None] + np.outer(e1, np.cos(tt) * rr) + np.outer(e2, np.sin(tt) * rr)
    weights = np.outer(w_r * r, np.full(n_theta, 2.0 * np.pi / n_theta)).ravel()
    return points.reshape(3, -1), weights


def synthetic_coefficients(Q_mean=1.25e-6):
    """A waveform with a mean and five harmonics, as complex flow coefficients."""
    rng = np.random.default_rng(1)
    pairs = np.vstack([[1.0, 0.0], 0.2 * rng.standard_normal((5, 2))])
    return (pairs[:, 0] - 1j * pairs[:, 1]) * Q_mean


def test_read_fourier_coefficients(tmp_path):
    path = tmp_path / "FC"
    path.write_text("# period_ms = 951\n1\t0\n-0.5\t0.25\n")
    np.testing.assert_array_equal(read_fourier_coefficients(path), [1.0, -0.5 - 0.25j])


def test_fourier_series_mean():
    """The real part of the series is sum (A_n cos + B_n sin), with the time mean A_0."""
    coefficients = np.array([1.0, 0.3 - 0.2j, -0.1 + 0.05j])
    t = np.linspace(0.0, PERIOD, 2000, endpoint=False)
    s = fourier_series(coefficients, PERIOD, t)
    omega = 2 * np.pi / PERIOD
    expected = 1.0 + 0.3 * np.cos(omega * t) + 0.2 * np.sin(omega * t) - 0.1 * np.cos(2 * omega * t) \
        - 0.05 * np.sin(2 * omega * t)
    np.testing.assert_allclose(s.real, expected, atol=1e-14)
    assert s.real.mean() == pytest.approx(1.0, abs=1e-14)


def test_cosine_ramp():
    assert cosine_ramp(-1.0, 0.25) == 0.0
    assert cosine_ramp(0.0, 0.25) == 0.0
    assert cosine_ramp(0.125, 0.25) == pytest.approx(0.5)
    assert cosine_ramp(0.25, 0.25) == 1.0
    assert cosine_ramp(3.0, None) == 1.0


def test_delayed_ramps():
    """The ramps of VaSP's pre-deformation, over [0.2, 0.9] s, and the linear ramp from 0 of the steady
    set-up, bit for bit as min(t / t_end, 1)."""
    assert cosine_ramp(0.1, 0.9, 0.2) == 0.0
    assert cosine_ramp(0.2, 0.9, 0.2) == 0.0
    assert cosine_ramp(0.55, 0.9, 0.2) == pytest.approx(0.5)
    assert cosine_ramp(0.9, 0.9, 0.2) == 1.0
    assert linear_ramp(0.1, 0.9, 0.2) == 0.0
    assert linear_ramp(0.55, 0.9, 0.2) == pytest.approx(0.5)
    assert linear_ramp(0.95, 0.9, 0.2) == 1.0
    assert linear_ramp(3.0, None) == 1.0
    for t in np.arange(1, 1000) * 1e-4:
        assert linear_ramp(t, 0.05) == min(t / 0.05, 1.0)


def test_fourier_pressure():
    """P_mean times the modulus of the series, after the ramp; the modulus of a series with a real
    positive part is at least that real part, so its mean is at least P_mean."""
    coefficients = np.array([1.0, 0.3 - 0.2j, -0.1 + 0.05j])
    pressure = FourierPressure(coefficients, PERIOD, 11200.0, t_ramp=0.2)
    assert pressure(0.0) == 0.0
    assert pressure(0.1) == pytest.approx(0.5 * 11200.0 * abs(fourier_series(coefficients, PERIOD, 0.1)))
    t = np.linspace(0.0, PERIOD, 2000, endpoint=False) + 1.0
    values = np.array([pressure(s) for s in t])
    real_part = 11200.0 * fourier_series(coefficients, PERIOD, t).real
    assert real_part.mean() == pytest.approx(11200.0, rel=1e-12)
    assert np.all(values >= real_part - 1e-9)


@needs_vasp
def test_vasp_pressure_waveform():
    """With FC_Pressure, the real part of the series has the mean P_mean, and VaSP's modulus 1.011 P_mean."""
    coefficients = read_fourier_coefficients(VASP_SIMULATIONS / "FC_Pressure")
    pressure = FourierPressure(coefficients, PERIOD, 11200.0, t_ramp=0.2)
    t = np.linspace(0.0, PERIOD, 4000, endpoint=False) + 2 * PERIOD
    values = np.array([pressure(s) for s in t])
    assert fourier_series(coefficients, PERIOD, t).real.mean() == pytest.approx(1.0, rel=1e-12)
    assert values.mean() / 11200.0 == pytest.approx(1.0109, abs=1e-4)
    # The steady pressure of the pre-deformation, from the same rule with fewer points
    assert pressure.cycle_mean() == pytest.approx(values.mean(), rel=1e-12)
    assert pressure.cycle_mean(256) == pytest.approx(pressure.cycle_mean(), rel=1e-9)


def test_fourier_pressure_cycle_mean():
    """A series that keeps its sign has the modulus |Re s| = Re s, whose mean is A_0; and the mean does not
    depend on the period or on the ramp."""
    coefficients = np.array([1.0, 0.3 - 0.2j])  # s = 1 + (0.3 - 0.2i) e^{i omega t}: |s| is not Re s
    t = np.linspace(0.0, 1.0, 100000, endpoint=False)
    expected = 11200.0 * np.abs(fourier_series(coefficients, 1.0, t)).mean()
    for period in (1.0, PERIOD):
        assert FourierPressure(coefficients, period, 11200.0, t_ramp=0.2).cycle_mean() == pytest.approx(
            expected, rel=1e-12
        )
    assert FourierPressure(np.array([1.0, 0.0]), PERIOD, 11200.0, 0.2).cycle_mean() == pytest.approx(11200.0)


@pytest.mark.parametrize("nu", [NU, 3.5e-3])
def test_womersley_flux(nu):
    """The flux of the profile through the disc is the prescribed flow rate, at every time."""
    profile = WomersleyProfile(synthetic_coefficients(), PERIOD, nu, CENTER, RADIUS, NORMAL)
    points, weights = disc_quadrature(RADIUS, CENTER, NORMAL)
    modes = profile.modes(points)
    for t in np.linspace(0.0, PERIOD, 7):
        velocity = profile.velocity(modes, t)
        flux = -weights @ (velocity @ NORMAL)  # inflow: against the outward normal
        assert flux == pytest.approx(profile.flow_rate(t), rel=1e-10)
        # The velocity is along the normal
        np.testing.assert_allclose(velocity - np.outer(velocity @ NORMAL, NORMAL), 0.0, atol=1e-14)


@needs_vasp
def test_womersley_flux_vasp_waveform():
    Q = read_fourier_coefficients(VASP_SIMULATIONS / "FC_MCA_10") * 1.25e-6
    profile = WomersleyProfile(Q, PERIOD, NU, CENTER, RADIUS, NORMAL)
    points, weights = disc_quadrature(RADIUS, CENTER, NORMAL)
    modes = profile.modes(points)
    for t in np.linspace(0.0, PERIOD, 11):
        flux = -weights @ (profile.velocity(modes, t) @ NORMAL)
        assert flux == pytest.approx(profile.flow_rate(t), rel=1e-9)


def test_womersley_poiseuille():
    """A single steady mode is Poiseuille flow, 2 Q / (pi R^2) (1 - (r / R)^2), in the inlet plane and off it."""
    Q = 2e-6
    profile = WomersleyProfile([Q], PERIOD, NU, CENTER, RADIUS, NORMAL)
    e1 = np.cross(NORMAL, [1.0, 0.0, 0.0])
    e1 /= np.linalg.norm(e1)
    y = np.array([0.0, 0.3, 0.7, 1.0])
    points = CENTER[:, None] + np.outer(e1, y * RADIUS) + np.outer(NORMAL, [0.0, 1e-4, -1e-4, 0.0])
    expected = 2 * Q / (np.pi * RADIUS**2) * (1 - y**2)
    profile.set_time(0.3)
    np.testing.assert_allclose(profile(points), -np.outer(NORMAL, expected), rtol=1e-12, atol=1e-15)


def test_womersley_quasi_steady_limit():
    """For small Womersley numbers every mode is quasi-steady: the profile is Poiseuille flow of Q(t)."""
    profile = WomersleyProfile(synthetic_coefficients(), PERIOD, 1e3, CENTER, RADIUS, NORMAL)
    assert profile.alpha.max() < 1e-3
    points, _ = disc_quadrature(RADIUS, CENTER, NORMAL, n_r=5, n_theta=4)
    y = profile.radial_distance(points) / RADIUS
    modes = profile.modes(points)
    for t in (0.1, 0.5):
        expected = 2 * profile.flow_rate(t) / (np.pi * RADIUS**2) * (1 - y**2)
        np.testing.assert_allclose(profile.axial_velocity(modes, t), expected, rtol=1e-6)
