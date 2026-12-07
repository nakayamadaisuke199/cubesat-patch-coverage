"""Finite rectangular PEC plate using truncated infinite-plane image currents."""

import argparse
import csv
from dataclasses import dataclass
import sys

import numpy as np
from numpy.polynomial.legendre import leggauss

from CP_Patch_Model import C0, circular_fields, db, empirical_coverage_gain, equal_area_grid, slot_fields


def panel_quadrature(length, panel_mm, order):
    panel_count = max(1, int(np.ceil(length / panel_mm)))
    nodes, weights = leggauss(order)
    edges = np.linspace(-length/2, length/2, panel_count + 1)
    half_step = length/(2*panel_count)
    return ((edges[:-1, None] + half_step*(nodes + 1)).ravel(),
            np.tile(half_step*weights, panel_count))


@dataclass(frozen=True)
class DoubleEdgePath:
    side: str
    front_point_mm: np.ndarray
    rear_point_mm: np.ndarray
    excess_path_mm: np.ndarray
    valid: np.ndarray


def double_edge_paths(face_mm, depth_mm, source_mm, direction):
    """Find stationary paths via parallel edges on each side of a cuboid.

    The front is at z=0, the rear at z=-depth, and the source is at z>=0.
    Excess lengths are relative to a far-field phase origin at (0, 0, 0).
    Edge-end and corner contributions are outside this ray geometry.
    """
    face = np.asarray(face_mm, dtype=float)
    source = np.asarray(source_mm, dtype=float)
    ray = np.asarray(direction, dtype=float)
    if (face.shape != (2,) or source.shape != (3,) or ray.shape[-1:] != (3,)
        or not np.all(np.isfinite(face)) or not np.all(np.isfinite(source))
        or not np.isfinite(depth_mm) or depth_mm <= 0 or np.any(face <= 0)
        or source[2] < 0 or np.any(abs(source[:2]) >= face/2)
        or not np.allclose(np.linalg.norm(ray, axis=-1), 1)):
        raise ValueError("Require positive dimensions, a source above the front face, and unit directions")
    paths = []
    for normal_axis, name in enumerate(("X", "Y")):
        tangent_axis = 1-normal_axis
        tangent = ray[..., tangent_axis]
        transverse = np.sqrt(np.maximum(0, 1-tangent**2))
        skew = np.divide(tangent, transverse, out=np.zeros_like(tangent), where=transverse > 0)
        for sign, prefix in ((1, "+"), (-1, "-")):
            side = sign*face[normal_axis]/2
            source_offset = np.hypot(side-source[normal_axis], source[2])
            first_tangent = source[tangent_axis]+source_offset*skew
            last_tangent = first_tangent+depth_mm*skew
            valid = ((ray[..., 2] < 0) & (transverse > 0)
                     & (abs(first_tangent) < face[tangent_axis]/2)
                     & (abs(last_tangent) < face[tangent_axis]/2))
            front = np.zeros_like(ray)
            front[..., normal_axis] = side
            front[..., tangent_axis] = first_tangent
            rear = front.copy()
            rear[..., tangent_axis] = last_tangent
            rear[..., 2] = -depth_mm
            excess = ((source_offset+depth_mm)*transverse - side*ray[..., normal_axis]
                      - source[tangent_axis]*tangent+depth_mm*ray[..., 2])
            paths.append(DoubleEdgePath(prefix+name, np.where(valid[..., None], front, np.nan),
                                        np.where(valid[..., None], rear, np.nan),
                                        np.where(valid, excess, np.nan), valid))
    return tuple(paths)


@dataclass(frozen=True)
class FiniteGround:
    frequency_ghz: float
    patch_mm: tuple
    ground_mm: tuple
    height_mm: float
    panel_order: int = 20
    slot_order: int = 18
    mode: complex = -1j
    offset_mm: tuple = (0., 0.)

    def __post_init__(self):
        lengths = (self.frequency_ghz, *self.patch_mm, *self.ground_mm, self.height_mm)
        if not all(np.isfinite(lengths)) or min(lengths) <= 0:
            raise ValueError("Frequency and lengths must be finite and positive")
        offset = np.asarray(self.offset_mm, dtype=float)
        if offset.shape != (2,) or not np.all(np.isfinite(offset)):
            raise ValueError("Require two finite patch offsets")
        if np.any(np.asarray(self.patch_mm) + 2*abs(offset) >= self.ground_mm):
            raise ValueError("The patch must fit strictly inside the ground plane")
        if self.panel_order < 2 or self.slot_order < 2:
            raise ValueError("Quadrature orders must be at least two")

    @property
    def wavenumber(self):
        return 2*np.pi*self.frequency_ghz*1e6/C0

    def sources(self):
        nodes, weights = leggauss(self.slot_order)
        positions = []
        moments = []
        for normal_axis, moment_direction in ((0, -1), (1, self.mode)):
            parallel_axis = 1-normal_axis
            for side in (-1, 1):
                position = np.zeros((self.slot_order, 3))
                position[:, 2] = self.height_mm
                position[:, normal_axis] = side*self.patch_mm[normal_axis]/2
                position[:, parallel_axis] = nodes*self.patch_mm[parallel_axis]/2
                moment = np.zeros(position.shape, dtype=complex)
                moment[:, parallel_axis] = weights*moment_direction/4
                positions.append(position)
                moments.append(moment)
        positions = np.concatenate(positions)
        positions[:, :2] += self.offset_mm
        return positions, np.concatenate(moments)

    def plate_current(self, positions, moments):
        panel_mm = min(5.0, 6*self.height_mm)
        xx, wx = panel_quadrature(self.ground_mm[0], panel_mm, self.panel_order)
        yy, wy = panel_quadrature(self.ground_mm[1], panel_mm, self.panel_order)
        k = self.wavenumber
        hx = np.zeros((xx.size, yy.size), dtype=complex)
        hy = np.zeros_like(hx)
        for position, moment in zip(positions, moments):
            dx = xx[:, None]-position[0]
            dy = yy[None, :]-position[1]
            radius = np.sqrt(dx**2 + dy**2 + self.height_mm**2)
            inverse_kr = 1/(k*radius)
            scalar = -1j*k*np.exp(-1j*k*radius)/(4*np.pi*radius)
            transverse = scalar*(1-1j*inverse_kr-inverse_kr**2)
            longitudinal = scalar*(-1+3j*inverse_kr+3*inverse_kr**2)
            projection = (dx*moment[0] + dy*moment[1])/radius**2
            hx += transverse*moment[0] + longitudinal*dx*projection
            hy += transverse*moment[1] + longitudinal*dy*projection
        current = 2*np.stack((-hy, hx), axis=-1)*wx[:, None, None]*wy[None, :, None]
        return xx, yy, current

    def fields(self, theta, phi, chunk_size=256):
        """Return complex Etheta and Ephi in relative electric field units."""
        theta, phi = np.broadcast_arrays(theta, phi)
        cosine, sine = np.cos(theta.ravel()), np.sin(theta.ravel())
        cos_phi, sin_phi = np.cos(phi.ravel()), np.sin(phi.ravel())
        direction = np.column_stack((sine*cos_phi, sine*sin_phi, cosine))
        basis_theta = np.column_stack((cosine*cos_phi, cosine*sin_phi, -sine))
        basis_phi = np.column_stack((-sin_phi, cos_phi, np.zeros_like(sine)))
        positions, moments = self.sources()
        xx, yy, current = self.plate_current(positions, moments)
        k = self.wavenumber
        result = np.empty((direction.shape[0], 2), dtype=complex)
        for start in range(0, direction.shape[0], chunk_size):
            block = slice(start, start+chunk_size)
            ray = direction[block]
            direct = np.cross(ray, np.exp(1j*k*(ray@positions.T)) @ moments)
            phase_x = np.exp(1j*k*ray[:, 0, None]*xx)
            phase_y = np.exp(1j*k*ray[:, 1, None]*yy)
            transformed = np.column_stack([
                np.sum((phase_x @ current[:, :, axis]) * phase_y, axis=1)
                for axis in (0, 1)
            ])
            for index, basis in enumerate((basis_theta[block], basis_phi[block])):
                result[block, index] = np.sum(direct*basis, axis=1) - np.sum(
                    transformed*basis[:, :2], axis=1
                )
        return tuple(result[:, index].reshape(theta.shape) for index in (0, 1))


def plot_cuts(plate, output):
    import matplotlib.pyplot as plt

    degrees = np.arange(181)
    theta = np.radians(degrees)
    phi = np.radians(np.array([0, 90]))
    finite = circular_fields(*plate.fields(theta[:, None], phi))
    lengths = np.array(plate.patch_mm)*plate.wavenumber/(2*np.pi)
    front = theta < np.pi/2
    ideal = circular_fields(*slot_fields(theta[front, None], phi, *lengths))
    figure, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained", sharey=True)
    for index, (axis, azimuth) in enumerate(zip(axes, (0, 90))):
        axis.plot(degrees, db(abs(finite[0][:, index]/finite[0][0, index])**2),
                  color="#203b57", label="Finite plate · RHCP", lw=2)
        axis.plot(degrees, db(abs(finite[1][:, index]/finite[0][0, index])**2),
                  color="#935798", label="Finite plate · LHCP", lw=1.7)
        axis.plot(degrees[front], db(abs(ideal[0][:, index]/ideal[0][0, index])**2),
                  "--", color="#14796b", label="Infinite ground · RHCP", lw=1.8)
        axis.axvline(90, color="#999999", ls=":", lw=1)
        axis.set(title=f"φ = {azimuth}°", xlabel="Polar angle θ (°)", xlim=(0, 180),
                 ylim=(-45, 1), xticks=np.arange(0, 181, 30))
        axis.grid(alpha=.23)
    axes[0].set_ylabel("Power relative to RHCP at +Z (dB)")
    axes[0].legend(loc="lower left", fontsize=8)
    figure.suptitle(f"Finite PEC plate · {plate.ground_mm[0]:g} × {plate.ground_mm[1]:g} mm · "
                    f"{plate.frequency_ghz:g} GHz")
    figure.savefig(output, dpi=180)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frequency-ghz", type=float, required=True)
    parser.add_argument("--patch-mm", type=float, nargs=2, required=True)
    parser.add_argument("--ground-mm", type=float, nargs=2, required=True)
    parser.add_argument("--height-mm", type=float, required=True)
    parser.add_argument("--offset-mm", type=float, nargs=2, default=(0., 0.), metavar=("DX", "DY"))
    parser.add_argument("--panel-order", type=int, default=20)
    parser.add_argument("--grid", type=int, nargs=2, default=(60, 120))
    parser.add_argument("--figure")
    args = parser.parse_args()
    plate = FiniteGround(args.frequency_ghz, tuple(args.patch_mm), tuple(args.ground_mm),
                         args.height_mm, args.panel_order, offset_mm=tuple(args.offset_mm))
    mu, phi = equal_area_grid(*args.grid)
    right, left = (abs(field)**2 for field in circular_fields(*plate.fields(np.arccos(mu), phi)))
    total_mean = np.mean(right + left)
    fractions = np.linspace(0, 1, 101)
    writer = csv.writer(sys.stdout)
    writer.writerow(["coverage_fraction", "rhcp_directivity_dbic", "lhcp_directivity_dbic"])
    writer.writerows(zip(fractions,
                         db(empirical_coverage_gain(right/total_mean, fractions)),
                         db(empirical_coverage_gain(left/total_mean, fractions))))
    if args.figure:
        plot_cuts(plate, args.figure)


if __name__ == "__main__":
    main()
