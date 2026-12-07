"""Finite-ground prediction for centered circularly polarized patches on ±Z."""

import argparse
import csv
import math
from pathlib import Path
from time import perf_counter

import matplotlib.pyplot as plt
import numpy as np

from CP_Patch_Model import C0, circular_fields, db, empirical_coverage_gain, normalized_pair
from Finite_Ground_Model import FiniteGround


COVERAGE = np.linspace(0, 1, 1001)
DEFAULT_DIMENSIONS_MM = (100, 226.3, 366)
DEFAULT_SUBSTRATE_HEIGHT_MM = 1.575
DEFAULT_EPSILON_R = 2.2


def half_wave_patch_mm(frequency_ghz, epsilon_r):
    """Estimate the side of a square patch using Stutzman and Thiele, Eq. (5-72)."""
    return 0.49 * (C0 / 1e6 / frequency_ghz) / math.sqrt(epsilon_r)


def solid_angle_weights(theta_deg, n_phi):
    edges = np.radians(np.r_[0, (theta_deg[1:] + theta_deg[:-1])/2, 180])
    area = -np.diff(np.cos(edges))/(2*n_phi)
    return np.broadcast_to(area[:, None], (theta_deg.size, n_phi))


def predict_separation(depth, face, theta_deg, phi_deg, *,
                       frequency_ghz, height_mm, patch_mm):
    """Return RHCP and LHCP linear partial directivity and normalized cell areas."""
    theta = np.radians(theta_deg[:, None])
    azimuth_count = phi_deg.size // 2
    phi_half = np.radians(phi_deg[None, :azimuth_count])
    plate = FiniteGround(frequency_ghz, (patch_mm, patch_mm), face, height_mm, panel_order=12)

    # A 180° rotation about the face normal reverses the centered slot moments.
    # At the rotated angles each spherical component therefore changes sign.
    half_fields = plate.fields(theta, phi_half)
    fields = circular_fields(*(
        np.concatenate((field, -field), axis=1) for field in half_fields
    ))

    phase = np.exp(-1j * plate.wavenumber * depth * np.cos(theta))
    weights = solid_angle_weights(theta_deg, phi_deg.size)
    right, left = normalized_pair(fields, fields, phase, weights)
    return right, left, weights


def coverage_db(power, coverage, weights):
    return db(empirical_coverage_gain(power, coverage, weights))


def draw_patterns(axes, depth, face, theta_deg, phi_deg, right, left):
    levels = (np.maximum(db(right), -100), np.maximum(db(left), -100))
    for axis, level, label in zip(axes[:2], levels, ("RHCP", "LHCP")):
        image = axis.pcolormesh(
            phi_deg, theta_deg, level, cmap="viridis", shading="nearest",
            vmin=-22, vmax=6, rasterized=True,
        )
        axis.set(title=label, xlim=(0, 360), ylim=(180, 0),
                 xticks=np.arange(0, 361, 90), yticks=np.arange(0, 181, 45))
        axis.set_aspect("auto")

    axes[0].set_ylabel(f"d = {depth:g} mm\nPolar angle θ (°)")
    axes[1].tick_params(labelleft=False)
    spread = axes[2]
    for level, label, color in zip(levels, ("RHCP", "LHCP"), ("#176685", "#b44c25")):
        low, median, high = np.quantile(level, (.1, .5, .9), axis=1)
        spread.fill_between(theta_deg, low, high, color=color, alpha=.15)
        spread.plot(theta_deg, median, color=color, lw=1.6, label=label)
    width, height = face
    spread.set(title=f"{width:g} × {height:g} mm ground plane", xlim=(0, 180),
               ylim=(-27, 6), xticks=np.arange(0, 181, 30))
    spread.axvline(90, linewidth=.8, ls=":", color="#8b8b8b")
    spread.grid(alpha=.2)
    return image


def save_pattern_plot(destination, x, y, z, theta, phi, right, left, frequency_ghz):
    figure, axes = plt.subplots(1, 3, figsize=(12.3, 3.55), layout="constrained")
    image = draw_patterns(axes, z, (x, y), theta, phi, right, left)
    for axis in axes[:2]:
        axis.set_xlabel("Azimuth φ (°)")
    axes[2].set(xlabel="Polar angle θ (°)", ylabel="Partial directivity (dBic)")
    axes[2].legend(title="Median and P10–P90", fontsize=8, title_fontsize=8, loc="lower left")
    figure.colorbar(image, ax=axes[:2], label="dBic", extend="both")
    figure.suptitle(f"{x:g} × {y:g} × {z:g} mm cuboid · centered patches at {frequency_ghz:g} GHz")
    figure.savefig(destination / "Radiation_Patterns.png", dpi=160)
    plt.close(figure)


def save_coverage_plot(destination, right_curve, left_curve):
    figure, axes = plt.subplots(1, 2, figsize=(10.5, 4), layout="constrained")
    for axis in axes:
        axis.plot(100 * COVERAGE, right_curve, color="#176685", label="RHCP")
        axis.plot(100 * COVERAGE, left_curve, color="#b44c25", label="LHCP")
        axis.axvline(90, color="#888888", linestyle=":", linewidth=0.9)
        axis.set(xlabel="Spherical coverage (%)", ylabel="Partial directivity (dBic)")
        axis.grid(alpha=.22)
        axis.legend()
    axes[0].set(title="Full coverage range", xlim=(0, 100))
    zoom_values = np.concatenate((right_curve[500:901], left_curve[500:901]))
    finite = zoom_values[np.isfinite(zoom_values)]
    axes[1].set(title="50–90% coverage", xlim=(50, 90))
    if finite.size:
        axes[1].set_ylim(finite.min() - .5, finite.max() + .5)
    figure.savefig(destination / "CRCA.png", dpi=170)
    plt.close(figure)


def positive_number(text):
    try:
        value = float(text)
    except ValueError as error:
        raise argparse.ArgumentTypeError("expected a number") from error
    if not math.isfinite(value) or value <= 0:
        raise argparse.ArgumentTypeError("expected a positive, finite number")
    return value


def main():
    plt.switch_backend("Agg")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("x", type=positive_number, nargs="?", default=DEFAULT_DIMENSIONS_MM[0],
                        help="ground-plane X dimension in mm (default: %(default)s)")
    parser.add_argument("y", type=positive_number, nargs="?", default=DEFAULT_DIMENSIONS_MM[1],
                        help="ground-plane Y dimension in mm (default: %(default)s)")
    parser.add_argument("z", type=positive_number, nargs="?", default=DEFAULT_DIMENSIONS_MM[2],
                        help="separation of the ±Z ground planes in mm (default: %(default)s)")
    parser.add_argument("f", type=positive_number, nargs="?", help="frequency in GHz")
    parser.add_argument("t", type=positive_number, nargs="?", default=DEFAULT_SUBSTRATE_HEIGHT_MM,
                        help="substrate height in mm (default: %(default)s)")
    parser.add_argument("epsilon_r", type=positive_number, nargs="?", default=DEFAULT_EPSILON_R,
                        help="substrate relative permittivity (default: %(default)s)")
    parser.add_argument("--freq", "--frequency", type=positive_number,
                        help="frequency in GHz, without filling the preceding positional arguments")
    parser.add_argument("--patch-mm", type=positive_number,
                        help="measured square patch side in mm, overriding the estimate")
    parser.add_argument("--step", type=float, choices=(.25, .5, 1.), default=1.0,
                        help="angular step in degrees (default: %(default)s)")
    parser.add_argument("--output-dir", type=Path, help="directory for figures and data")
    args = parser.parse_args()
    x, y, z = args.x, args.y, args.z
    if args.f is not None and args.freq is not None:
        parser.error("specify the frequency either as f or with --freq")
    frequency_ghz = args.f if args.f is not None else args.freq
    if frequency_ghz is None:
        parser.error("frequency is required as f or --freq (GHz)")
    patch_mm = args.patch_mm
    if patch_mm is None:
        patch_mm = half_wave_patch_mm(frequency_ghz, args.epsilon_r)
    if min(x, y) <= patch_mm:
        parser.error(f"x and y must each exceed the patch side of {patch_mm:.3f} mm")

    theta = np.linspace(0, 180, round(180 / args.step) + 1)
    phi = (np.arange(round(360 / args.step)) + .5) * args.step
    start = perf_counter()
    right, left, weights = predict_separation(
        z, (x, y), theta, phi, frequency_ghz=frequency_ghz, height_mm=args.t, patch_mm=patch_mm,
    )
    pattern_complete = perf_counter()
    right_curve = coverage_db(right, COVERAGE, weights)
    left_curve = coverage_db(left, COVERAGE, weights)
    coverage_complete = perf_counter()

    destination = args.output_dir or Path(f"Cuboid_{x:g}x{y:g}x{z:g}_mm")
    destination.mkdir(parents=True, exist_ok=True)
    with (destination / "CRCA.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("coverage_percent", "rhcp_dbic", "lhcp_dbic"))
        writer.writerows(zip(100 * COVERAGE, right_curve, left_curve))
    np.savez_compressed(destination / "Radiation_Patterns.npz", theta_deg=theta,
                        phi_deg=phi, rhcp_dbic=db(right), lhcp_dbic=db(left),
                        solid_angle_fraction=weights[:, 0], dimensions_mm=(x, y, z),
                        frequency_ghz=frequency_ghz, substrate_height_mm=args.t, patch_side_mm=patch_mm,
                        epsilon_r=args.epsilon_r, patch_size_estimated=args.patch_mm is None)
    save_pattern_plot(destination, x, y, z, theta, phi, right, left, frequency_ghz)
    save_coverage_plot(destination, right_curve, left_curve)
    export_complete = perf_counter()

    print(f"Ground plane: {x:g} × {y:g} mm, separation: {z:g} mm")
    print(f"Frequency: {frequency_ghz:g} GHz, substrate height: {args.t:g} mm")
    if args.patch_mm is None:
        print(f"Patch side: {patch_mm:.3f} mm (estimated with relative permittivity {args.epsilon_r:g})")
    else:
        print(f"Patch side: {patch_mm:.3f} mm (specified)")
    print("Coverage    RHCP (dBic)    LHCP (dBic)")
    for index in (0, 500, 800, 900, 950):
        label = "Peak" if index == 0 else f"{index/10:g}%"
        print(f"{label:>8}{right_curve[index]:>15.2f}{left_curve[index]:>15.2f}")
    print(f"Outputs: {destination.resolve()}")
    print("Elapsed time (s)")
    print(f"  Radiation pattern: {pattern_complete - start:.3f}")
    print(f"  CRCA:              {coverage_complete - pattern_complete:.3f}")
    print(f"  Export:            {export_complete - coverage_complete:.3f}")
    print(f"  Total:             {export_complete - start:.3f}")


if __name__ == "__main__":
    main()
