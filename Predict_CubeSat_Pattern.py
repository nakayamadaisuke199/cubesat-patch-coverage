"""Predict 3D circular-polarization patterns and CRCA for one or two CubeSat patches."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.colors import Normalize, to_hex
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import numpy as np
from scipy.spatial import ConvexHull, cKDTree

from CP_Patch_Model import circular_fields, db, empirical_coverage_gain
from Finite_Ground_Model import FiniteGround
from Predict_Cuboid_Coverage import half_wave_patch_mm
from CubeSat_Geometry import EPSILON_R, FACE_NAMES, FRAMES, HEIGHT_MM, sphere


BANDS = {"S": (2.285, 70), "X": (8.483, 24)}
POLARIZATIONS = ("RHCP", "LHCP")
COVERAGE = np.linspace(0, 1, 101)


def patch_position(value):
    try:
        face, offset_u, offset_v = value.split(",")
        face = FACE_NAMES.index(face.strip().upper())
        offset = float(offset_u), float(offset_v)
        if not np.all(np.isfinite(offset)):
            raise ValueError
    except ValueError as error:
        raise argparse.ArgumentTypeError("use FACE,U,V with offsets in mm, e.g. +Y,-135,20") from error
    return face, offset


def verify_placements(dimensions, board, clearance, faces, offsets):
    for face, offset in zip(faces, offsets):
        width, length, _ = abs(FRAMES[face]).T @ dimensions
        if np.any(abs(offset) + board / 2 + clearance > np.array([width, length]) / 2 + 1e-9):
            raise ValueError(f"{FACE_NAMES[face]} patch footprint enters the edge clearance")
    if len(faces) == 2 and faces[0] == faces[1] and np.all(abs(offsets[0] - offsets[1]) < board):
        raise ValueError("patch footprints overlap on the same face")


def size_pair(values, name):
    if len(values) == 1:
        values = values * 2
    if len(values) != 2 or not np.all(np.isfinite(values)) or min(values) <= 0:
        raise ValueError(f"{name} requires one square side or two positive dimensions in mm")
    return np.array(values)


def mounted_fields(dimensions, frequency, radiator, height, faces, offsets, grid):
    rays, theta, phi, polar, azimuthal, permute = grid
    fields = []
    for face, offset in zip(faces, offsets):
        frame = FRAMES[face]
        width, length, depth = abs(frame).T @ dimensions
        plate = FiniteGround(frequency, tuple(radiator), (width, length),
                             height, panel_order=12, offset_mm=tuple(offset))
        local = np.stack(circular_fields(*plate.fields(theta, phi)))
        local /= np.sqrt(np.mean(np.sum(abs(local)**2, axis=0)))
        indices = permute(frame.T)
        rotated_polar = polar[indices] @ frame.T
        gauge = np.sum(rotated_polar * (polar + 1j * azimuthal), axis=1)
        translation = np.exp(1j * plate.wavenumber * depth / 2 * (rays @ frame[:, 2]))
        fields.append(local[:, indices] * np.stack((gauge, gauge.conj())) * translation)
    return np.asarray(fields, dtype=np.complex64)


def save_pattern_map(output, rays, power, scale, colormap):
    phi_deg = np.arange(361)
    theta_deg = np.arange(181)
    theta, phi = np.meshgrid(np.radians(theta_deg), np.radians(phi_deg), indexing="ij")
    directions = np.stack((np.sin(theta) * np.cos(phi), np.sin(theta) * np.sin(phi),
                           np.cos(theta)), axis=-1)
    distances, indices = cKDTree(rays).query(directions, k=4)
    weights = 1 / np.maximum(distances, 1e-12)**2
    weights /= weights.sum(axis=-1, keepdims=True)
    levels = db(np.sum(power[:, indices] * weights, axis=-1))
    levels[:, :, -1] = levels[:, :, 0]
    levels[:, 0, :] = levels[:, 0, :1]
    levels[:, -1, :] = levels[:, -1, :1]

    figure, axes = plt.subplots(1, 2, figsize=(10.4, 3.7), sharex=True, sharey=True,
                               layout="constrained")
    for axis, label, pattern in zip(axes, POLARIZATIONS, levels):
        mesh = axis.pcolormesh(phi_deg, theta_deg, pattern, norm=scale, cmap=colormap,
                               shading="nearest", rasterized=True)
        axis.set(title=label, xlabel="Azimuth φ (°)", xlim=(0, 360), ylim=(180, 0),
                 xticks=np.arange(0, 361, 90), yticks=np.arange(0, 181, 45))
    axes[0].set_ylabel("Polar angle θ (°)")
    figure.colorbar(mesh, ax=axes, label="Partial directivity (dBic)")
    figure.suptitle("Global radiation pattern · common scale · 1° display grid")
    figure.savefig(output / "Radiation_Map.png", dpi=180)
    plt.close(figure)


def save_plots(output, rays, power, levels, curves, structure):
    figure, axis = plt.subplots(figsize=(6.4, 4), layout="constrained")
    colors = ("#176685", "#b55320")
    for label, curve, color in zip(POLARIZATIONS, curves, colors):
        axis.plot(100 * COVERAGE, curve, label=label, color=color, lw=2)
        axis.plot(90, curve[90], "o", color=color, ms=4)
    axis.set(xlim=(0, 100), xlabel="Spherical coverage (%)", ylabel="Partial directivity (dBic)")
    axis.axvline(90, color=".6", lw=.8)
    axis.grid(alpha=.2)
    axis.legend()
    figure.savefig(output / "CRCA.png", dpi=180)
    plt.close(figure)

    triangles = ConvexHull(rays).simplices
    peak = float(np.max(levels))
    floor = peak - 35
    scale = Normalize(floor, peak)
    colormap = plt.get_cmap("viridis")
    figure, axes = plt.subplots(1, 2, figsize=(9, 4.8), subplot_kw={"projection": "3d"},
                                layout="constrained")
    for axis, label, pattern in zip(axes, POLARIZATIONS, levels):
        visible = np.maximum(pattern, floor)
        radius = .05 + .95 * scale(visible)
        vertices = (rays * radius[:, None])[triangles]
        colors = colormap(scale(visible[triangles].mean(axis=1)))
        axis.add_collection3d(Poly3DCollection(vertices, facecolors=colors, linewidths=0))
        axis.set(title=label, xlabel="X", ylabel="Y", zlabel="Z", xlim=(-1, 1), ylim=(-1, 1),
                 zlim=(-1, 1), xticks=[], yticks=[], zticks=[])
        axis.set_box_aspect((1, 1, 1))
    figure.colorbar(plt.cm.ScalarMappable(norm=scale, cmap=colormap), ax=axes, shrink=.72,
                    label="Partial directivity (dBic)")
    figure.suptitle("3D radiation pattern · common scale · 35 dB display range")
    figure.savefig(output / "Radiation_3D.png", dpi=180)
    plt.close(figure)
    save_pattern_map(output, rays, power, scale, colormap)
    vertices = rays[triangles]
    cross = np.cross(vertices[:, 1] - vertices[:, 0], vertices[:, 2] - vertices[:, 0])
    reverse = np.sum(cross * vertices[:, 0], axis=1) < 0
    triangles[reverse] = triangles[reverse][:, [0, 2, 1]]
    save_view(output / "Radiation_3D.html", dict(
        **structure,
        radiation=dict(rays=np.round(rays, 6).tolist(), triangles=triangles.tolist(),
                       polarizations=POLARIZATIONS,
                       levels_dbic=np.round(np.maximum(levels, floor), 2).tolist(),
                       g90_dbic=[float(curve[90]) if np.isfinite(curve[90]) else None for curve in curves],
                       floor=floor, peak=peak, palette=[to_hex(colormap(index)) for index in range(256)]),
    ))


def save_view(path, model):
    template = Path(__file__).with_name("CubeSat_Layout_Template.html").read_text(encoding="utf-8")
    path.write_text(template.replace("__CUBESAT_MODEL__", json.dumps(model, separators=(",", ":"))),
                    encoding="utf-8")


def structure_model(dimensions, faces, offsets, board, radiator, height):
    corners = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]])
    panels = []
    for frame in FRAMES:
        width, length, depth = abs(frame).T @ dimensions
        panel = np.column_stack((corners * [width / 2, length / 2], np.full(4, depth / 2)))
        panels.append(dict(normal=frame[:, 2].tolist(), vertices=(panel @ frame.T).tolist()))
    antennas = []
    for index, (face, offset) in enumerate(zip(faces, offsets), start=1):
        frame = FRAMES[face]
        depth = (abs(frame).T @ dimensions)[2]
        center = frame @ [*offset, depth / 2]
        surface = center + height * frame[:, 2]
        antennas.append(dict(
            label=f"P{index}", face=FACE_NAMES[face], uv_mm=offset.tolist(),
            center_mm=center.tolist(), normal=frame[:, 2].tolist(),
            board=(surface + (corners * board / 2) @ frame[:, :2].T).tolist(),
            radiator=(surface + (corners * radiator / 2) @ frame[:, :2].T).tolist(),
        ))
    return dict(dimensions_mm=dimensions.tolist(), board_size_mm=board.tolist(),
                radiator_size_mm=radiator.tolist(), substrate_height_mm=height,
                panels=panels, antennas=antennas)


def main():
    plt.switch_backend("Agg")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dimensions-mm", nargs=3, type=float, required=True, metavar=("X", "Y", "Z"))
    parser.add_argument("--patch", action="append", type=patch_position, required=True,
                        metavar="FACE,U,V", help="repeat for a second patch; use --patch=-Y,0,0")
    parser.add_argument("--phase-deg", type=float, default=0)
    parser.add_argument("--band", choices=BANDS, default="S")
    parser.add_argument("--frequency-ghz", type=float)
    parser.add_argument("--board-mm", type=float, nargs="+", metavar="SIDE_OR_U_V")
    parser.add_argument("--patch-size-mm", "--radiator-mm", type=float, nargs="+",
                        metavar="SIDE_OR_U_V", help="radiating patch size; default: frequency-based square")
    parser.add_argument("--epsilon-r", type=float, default=EPSILON_R,
                        help="relative permittivity used only to estimate a missing radiator size")
    parser.add_argument("--substrate-height-mm", type=float, default=HEIGHT_MM,
                        help="height of the radiating slots above the ground plane")
    parser.add_argument("--clearance-mm", type=float, default=8.5)
    parser.add_argument("--seeds", type=int, default=241, help="sphere directions are 24 times this")
    parser.add_argument("--output", type=Path, default=Path("prediction"))
    args = parser.parse_args()
    frequency, default_board = BANDS[args.band]
    frequency = frequency if args.frequency_ghz is None else args.frequency_ghz
    dimensions = np.array(args.dimensions_mm)
    height = args.substrate_height_mm
    inputs = (*dimensions, frequency, height, args.epsilon_r, args.clearance_mm, args.phase_deg)
    if (not np.all(np.isfinite(inputs)) or min(*dimensions, frequency, height) <= 0
        or args.epsilon_r < 1
        or args.clearance_mm < 0 or args.seeds < 1 or not 1 <= len(args.patch) <= 2):
        parser.error("require positive dimensions, frequency and height; epsilon-r ≥ 1; "
                     "nonnegative clearance; one or two patches")
    if len(args.patch) == 1 and args.phase_deg % 360:
        parser.error("relative phase requires two patches")
    face_ids, positions = zip(*args.patch)
    faces, offsets = np.array(face_ids), np.array(positions)
    try:
        board = size_pair(args.board_mm or [default_board], "--board-mm")
        radiator = size_pair(args.patch_size_mm or [half_wave_patch_mm(frequency, args.epsilon_r)],
                             "--patch-size-mm")
        if np.any(radiator >= board):
            raise ValueError("the radiating patch must fit strictly inside the substrate on both axes")
        verify_placements(dimensions, board, args.clearance_mm, faces, offsets)
    except ValueError as error:
        parser.error(str(error))

    grid = sphere(args.seeds)
    fields = mounted_fields(dimensions, frequency, radiator, height, faces, offsets, grid)
    field = fields[0] if len(faces) == 1 else (
        fields[0] + np.exp(1j * np.radians(args.phase_deg % 360)) * fields[1]) / np.sqrt(2)
    power = abs(field)**2
    power /= power.sum(axis=0).mean()
    rays, theta, phi, *_ = grid
    levels = db(power)
    curves = np.array([db(empirical_coverage_gain(pattern, COVERAGE)) for pattern in power])

    args.output.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output / "Radiation_3D.npz", directions_xyz=rays,
                        theta_deg=np.degrees(theta), phi_deg=np.degrees(phi) % 360,
                        rhcp_dbic=levels[0], lhcp_dbic=levels[1])
    with (args.output / "CRCA.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("coverage_percent", "rhcp_dbic", "lhcp_dbic"))
        writer.writerows(zip(range(101), *curves))
    report = dict(
        dimensions_mm=dimensions.tolist(), frequency_ghz=frequency, board_size_mm=board.tolist(),
        radiator_size_mm=radiator.tolist(), radiator_size_estimated=args.patch_size_mm is None,
        substrate_height_mm=height, epsilon_r=args.epsilon_r,
        edge_clearance_mm=args.clearance_mm, directions=len(rays),
        placements=[dict(face=FACE_NAMES[face], uv_mm=offset.tolist()) for face, offset in zip(faces, offsets)],
        phase_deg=None if len(faces) == 1 else args.phase_deg % 360,
        polarization={label: dict(g90_dbic=float(curve[90]), coverages_percent={
            str(threshold): float(100 * np.mean(pattern >= 10**(threshold / 10)))
            for threshold in (-10, -13)}) for label, curve, pattern in zip(POLARIZATIONS, curves, power)},
    )
    (args.output / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    structure = structure_model(dimensions, faces, offsets, board, radiator, height)
    save_plots(args.output, rays, power, levels, curves, structure)
    save_view(args.output / "Structure_3D.html", structure)
    for label, curve in zip(POLARIZATIONS, curves):
        print(f"{label} G90: {curve[90]:.2f} dBic")


if __name__ == "__main__":
    main()
