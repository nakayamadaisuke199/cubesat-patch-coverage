"""Model 1, four-slot fields and full-sphere coverage. Requires NumPy."""

import argparse
import csv
import math
import sys

import numpy as np

C0 = 299_792_458.0


def broadside_directivity(n, m=1.0):
    """Linear broadside directivity of the symmetric opposing pair."""
    if not (math.isfinite(n) and math.isfinite(m) and n >= 0 and m > 0):
        raise ValueError("Require finite n >= 0 and m > 0")
    return 2 / (1 / (n + 1) + 1 / (n + 2 * m + 1))


def model1(u, n=0.78, m=1.0, eta=1.0):
    """Return linear RHCP and LHCP gains for u = abs(cos(theta))."""
    u = np.asarray(u, dtype=float)
    if not np.all((0 <= u) & (u <= 1)) or not 0 < eta <= 1:
        raise ValueError("Require 0 <= u <= 1 and 0 < eta <= 1")
    envelope = eta * broadside_directivity(n, m) * u**n
    return envelope * ((1 + u**m) / 2)**2, envelope * ((1 - u**m) / 2)**2


def coverage_gain(coverage, n=0.78, m=1.0, eta=1.0):
    """Linear full-sphere RHCP gain met or exceeded at coverage fraction."""
    return model1(1 - np.asarray(coverage, dtype=float), n, m, eta)[0]


def axial_ratio(right, left):
    """Linear AR from CP powers, with NaN at field nulls."""
    major = np.sqrt(np.maximum(right, left))
    minor = np.sqrt(np.minimum(right, left))
    ratio = np.full_like(major, np.inf, dtype=float)
    np.divide(major + minor, major - minor, out=ratio, where=major > minor)
    return np.where(major > 0, ratio, np.nan)


def db(power):
    with np.errstate(divide="ignore"):
        return 10 * np.log10(power)


def slot_fields(theta, phi, length_x_lambda, length_y_lambda, mode=-1j):
    """Relative complex broadside-normalized Etheta/Ephi, e^(+jwt)."""
    for length in (length_x_lambda, length_y_lambda):
        if not math.isfinite(length) or length < 0:
            raise ValueError("Slot dimensions must be finite and nonnegative")
    sine, cosine = np.sin(theta), np.cos(theta)
    cos_phi, sin_phi = np.cos(phi), np.sin(phi)
    phase_x = length_x_lambda * sine * cos_phi
    phase_y = length_y_lambda * sine * sin_phi
    along_y = np.cos(np.pi * phase_x) * np.sinc(phase_y)
    along_x = np.sinc(phase_x) * np.cos(np.pi * phase_y)
    return (
        along_y * cos_phi + mode * along_x * sin_phi,
        cosine * (-along_y * sin_phi + mode * along_x * cos_phi),
    )


def circular_fields(e_theta, e_phi):
    """RHCP/LHCP along the outgoing wave in the stated phasor convention."""
    return (e_theta + 1j * e_phi) / np.sqrt(2), (e_theta - 1j * e_phi) / np.sqrt(2)


def normalized_pair(front, rear, phase, weights=None):
    """Combine front and rear CP fields on a symmetric theta/phi grid.

    The reversed indices and minus sign implement the rear-face rotation
    about the local X axis, including the rotation of both spherical bases.
    Phase contains the translation and any relative feed phase.
    """
    right, left = (
        abs(field - phase * opposite[::-1, ::-1])**2 / 2
        for field, opposite in zip(front, rear)
    )
    mean = np.average(right+left, weights=weights)
    return right/mean, left/mean


def embedded_gain(right_a, left_a, right_b, left_b, coefficient_a, coefficient_b):
    """CP realized gain from calibrated embedded fields in sqrt(linear gain).

    Fields share a phase origin and have unit incident-power normalization.
    Coefficients refer to sqrt(power) relative to the system reference input.
    """
    return (
        abs(coefficient_a * right_a + coefficient_b * right_b)**2,
        abs(coefficient_a * left_a + coefficient_b * left_b)**2,
    )


def equal_area_grid(n_mu, n_phi):
    if n_mu < 2 or n_mu % 2 or n_phi < 4:
        raise ValueError("Require even n_mu >= 2 and n_phi >= 4")
    mu = -1 + (np.arange(n_mu) + 0.5) * (2 / n_mu)
    phi = (np.arange(n_phi) + 0.5) * (2 * np.pi / n_phi)
    return mu[:, None], phi[None, :]


def opposing_slots(mu, phi, length_x_lambda, length_y_lambda, eta=1.0):
    """Equal area grid only. Identical ideal outward-facing patches."""
    u = abs(mu)
    local_phi = np.where(mu >= 0, phi, -phi)
    fields = slot_fields(np.arccos(u), local_phi, length_x_lambda, length_y_lambda)
    right, left = (abs(field)**2 for field in circular_fields(*fields))
    scale = eta / np.mean(right + left)
    return scale * right, scale * left


def empirical_coverage_gain(gain, coverage, weights=None):
    """Inverse exceedance of sampled powers, with positive solid-angle weights."""
    gain = np.asarray(gain, dtype=float).ravel()
    coverage = np.asarray(coverage, dtype=float)
    weights = np.ones_like(gain) if weights is None else np.asarray(weights, dtype=float).ravel()
    if (
        not gain.size or gain.size != weights.size
        or not np.all(np.isfinite(gain) & (gain >= 0))
        or not np.all(np.isfinite(weights) & (weights > 0))
        or not np.all((0 <= coverage) & (coverage <= 1))
    ):
        raise ValueError("Require finite nonnegative powers, positive weights and 0 <= coverage <= 1")
    order = np.argsort(-gain)
    cumulative = np.cumsum(weights[order])
    indices = np.searchsorted(cumulative / cumulative[-1], coverage)
    return gain[order[indices]]


def self_check():
    mu, phi = equal_area_grid(4000, 4)
    right, left = model1(abs(mu))
    np.testing.assert_allclose(np.mean(right + left), 1.0, atol=3e-7)
    coverage = np.array([0.8, 0.9, 0.95])
    np.testing.assert_allclose(
        db(empirical_coverage_gain(right, coverage)), db(coverage_gain(coverage)), atol=0.02
    )
    theta = np.radians(np.arange(0, 90))
    length = 0.45
    e_theta, e_phi = slot_fields(theta, 0, length, length)
    argument = length * np.sin(theta)
    np.testing.assert_allclose(e_theta, np.cos(np.pi * argument))
    np.testing.assert_allclose(e_phi, -1j * np.cos(theta) * np.sinc(argument))
    np.testing.assert_allclose(circular_fields(1, -1j), (np.sqrt(2), 0))
    np.testing.assert_allclose(circular_fields(1, 1j), (0, np.sqrt(2)))
    right, left = (abs(field)**2 for field in circular_fields(*slot_fields(theta, 0, 0, 0)))
    ideal_right, ideal_left = model1(np.cos(theta), n=0)
    np.testing.assert_allclose(right, 2 * ideal_right / broadside_directivity(0))
    np.testing.assert_allclose(left, 2 * ideal_left / broadside_directivity(0))
    np.testing.assert_allclose(axial_ratio(right, left), 1 / np.cos(theta))
    assert np.isnan(axial_ratio(0.0, 0.0))
    np.testing.assert_allclose(embedded_gain(1, 0, 1, 0, 1, -1), (0, 0))
    np.testing.assert_allclose(empirical_coverage_gain([3, 2, 1], [0, 0.5, 1], [1, 2, 1]), [3, 2, 1])
    right, left = opposing_slots(mu, phi, length, length)
    np.testing.assert_allclose(np.mean(right + left), 1.0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n", type=float, default=0.78)
    parser.add_argument("--m", type=float, default=1.0)
    parser.add_argument("--eta", type=float, default=1.0)
    parser.add_argument("--frequency-ghz", type=float, default=2.285)
    parser.add_argument("--slot-mm", type=float, nargs=2, metavar=("LX", "LY"))
    parser.add_argument("--grid", type=int, nargs=2, default=(720, 360))
    parser.add_argument("--self-check", action="store_true")
    args = parser.parse_args()
    if args.self_check:
        self_check()
        print("Numerical checks passed", file=sys.stderr)
    if not math.isfinite(args.frequency_ghz) or args.frequency_ghz <= 0:
        parser.error("frequency must be finite and positive")
    wavelength_mm = C0 / (args.frequency_ghz * 1e6)
    coverage = np.linspace(0, 1, 101)
    curve = db(coverage_gain(coverage, args.n, args.m, args.eta))
    writer = csv.writer(sys.stdout)
    if args.slot_mm is None:
        writer.writerow(["coverage_fraction", "model1_rhcp_dbic"])
        writer.writerows(zip(coverage, curve))
        return
    lengths = np.array(args.slot_mm) / wavelength_mm
    right, left = opposing_slots(*equal_area_grid(*args.grid), *lengths, args.eta)
    writer.writerow(["coverage_fraction", "model1_rhcp_dbic", "four_slot_rhcp_dbic", "four_slot_total_dbi"])
    writer.writerows(zip(
        coverage, curve, db(empirical_coverage_gain(right, coverage)),
        db(empirical_coverage_gain(right + left, coverage)),
    ))


if __name__ == "__main__":
    main()
