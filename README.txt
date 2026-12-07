cubesat-patch-coverage
======================
CubeSat patch radiation and spherical coverage predictor

Supplementary software for readers (v1.0.0). All input dimensions are in mm.
The program evaluates one or two circularly polarized patches on
an axis-aligned cuboid centered at the origin.

Quick start: reproduce the representative S-band cases
------------------------------------------------------
Unzip the archive, open a terminal in the extracted folder and install
the dependencies once:

  python -m pip install -r requirements.txt

All six commands use 2.285 GHz, 70 mm square substrates, 8.5 mm edge
clearance and 5,784 directions. Dimensions, offsets and phases are in
the prediction model's coordinates. The expected levels below are
model-predicted RHCP partial directivity at 90% spherical coverage (G90).

1. 3U, opposite face centers, 0° (G90 ≈ -8.24 dBic)

  python Predict_CubeSat_Pattern.py --band S --dimensions-mm 100 100 340.5 --patch=+X,0,0 --patch=-X,0,0 --phase-deg 0 --output results/3u_opposite_center

2. 3U, adjacent face centers, 270° (G90 ≈ -13.29 dBic)

  python Predict_CubeSat_Pattern.py --band S --dimensions-mm 100 100 340.5 --patch=+X,0,0 --patch=+Y,0,0 --phase-deg 270 --output results/3u_adjacent_center

3. 6U, opposite broad-face centers, 0° (G90 ≈ -8.25 dBic)

  python Predict_CubeSat_Pattern.py --band S --dimensions-mm 226.3 100 366 --patch=+Y,0,0 --patch=-Y,0,0 --phase-deg 0 --output results/6u_opposite_center

4. 6U, adjacent face centers, 270° (G90 ≈ -13.01 dBic)

  python Predict_CubeSat_Pattern.py --band S --dimensions-mm 226.3 100 366 --patch=+X,0,0 --patch=+Y,0,0 --phase-deg 270 --output results/6u_adjacent_center

5. 6U, model-selected opposite offsets at 270° (G90 ≈ -6.53 dBic)

  python Predict_CubeSat_Pattern.py --band S --dimensions-mm 226.3 100 366 --patch=+Y,-135,20 --patch=-Y,-85,-65 --phase-deg 270 --output results/6u_opposite_optimum

6. 6U, same offsets at 0° as a phase control (G90 ≈ -8.48 dBic)

  python Predict_CubeSat_Pattern.py --band S --dimensions-mm 226.3 100 366 --patch=+Y,-135,20 --patch=-Y,-85,-65 --phase-deg 0 --output results/6u_opposite_offset_in_phase

Open Radiation_3D.html in each result folder to rotate the spacecraft
and the radiation pattern together. CRCA.png shows the coverage curves.
The six output directories are distinct, so the runs can be compared.

Commands 1-4 reproduce the fast-model values of the centered layouts in
the paper's Table II. In the adjacent cases (2 and 4), 270° corresponds
to the FEM feed arrangement, in which both feed points are displaced in
the same direction along the shared edge. With --phase-deg 0, the same
adjacent layouts give about -12.46 dBic (3U) and -13.26 dBic (6U).

Platform
--------
Requires Python, NumPy, SciPy and Matplotlib. Verified on macOS with
Python 3.14.2, NumPy 2.4.2, SciPy 1.17.1 and Matplotlib 3.10.8.

Inputs and conventions
----------------------
Use --patch=FACE,U,V once for one patch, or twice for two patches.
U and V are offsets from the mounting-face center in the following
right-handed local directions:

    Face   U    V
    +X     +Y   +Z
    -X     +Y   -Z
    +Y     +Z   +X
    -Y     +Z   -X
    +Z     +X   +Y
    -Z     +X   -Y

The second patch is excited at --phase-deg relative to the first. Both
patches have equal excitation after normalization by individual radiated
power.

Installation orientation: rotating the second square patch by m
quarter-turns (m = 0, 1, 2, 3) about its outward normal, counterclockwise
when viewed from outside the spacecraft, is equivalent to
--phase-deg 90*m with in-phase feeds (0, 90, 180 or 270). For example,
command 5 represents a 270° installation turn of the second patch. This
equivalence is exact for the ideal model; a physical patch with a finite
axial ratio can differ slightly, as discussed in the paper.

The default S-band preset is 2.285 GHz with a 70 mm substrate.
The optional X-band preset is 8.483 GHz with a 24 mm substrate.
Override either value with --frequency-ghz or --board-mm. Both
--board-mm and --patch-size-mm accept one square side or two dimensions
along the local U and V axes. For example, --board-mm 70 60
--patch-size-mm 43 38 specifies a 70 × 60 mm footprint and a centered
43 × 38 mm radiator. If two antennas are used, they share these sizes.
The board size controls mounting clearance, and the radiator size
controls the field model. If --patch-size-mm is omitted, the program
estimates a square radiator from frequency and --epsilon-r (default 2.20).
With explicit patch dimensions, changing epsilon-r does not change the
calculated pattern. Set --substrate-height-mm to change the radiating-slot
height above the ground plane (default 1.575 mm). For example, add
--epsilon-r 10.5 --substrate-height-mm 1.27 to study an estimated high-
permittivity patch of that thickness. The default
8.5 mm edge exclusion may be adjusted with --clearance-mm. The program
checks board overlap and clearance. Offsets may be entered directly,
including those between samples of a placement grid.

Outputs
-------
  Radiation_3D.png: sampled RHCP and LHCP patterns in body coordinates.
    Color is absolute partial directivity. Radius uses the same clipped
    35 dB display scale for both polarizations.
  Radiation_3D.html: linked views of the spacecraft layout and radiation
    pattern. Drag either view to rotate both in the same body coordinates.
    Zoom is linked, with each view fitted to its own units. Switch
    RHCP/LHCP without changing the view or color scale. Runs offline.
  Radiation_Map.png: the same two polarizations on a global azimuth/polar
    angle map with a shared color scale. The 1-degree display grid is
    interpolated from four nearest directions in linear power. CRCA is
    calculated from the original equal-weight directions.
  Structure_3D.html: interactive cuboid and antenna footprint view. Open
    in a browser, drag to rotate, and scroll to zoom. The view lists
    local offsets and body-frame mounting centers. It runs offline.
  Radiation_3D.npz: unit directions, angles in degrees and the
    corresponding absolute RHCP and LHCP levels in dBic.
  CRCA.png and CRCA.csv: both polarization coverage curves from 0 to 100%.
  summary.json: input geometry, assumptions, G90 and coverage at -10 and
    -13 dBic for each polarization.

Scope
-----
The finite-ground approximation is intended for early design comparisons.
Results are partial directivity normalized by the sum of radiated RHCP
and LHCP power. The model uses a centered rectangular radiator on a
finite conducting face. It does not solve the dielectric layer or
include substrate surface waves, losses, mismatch, radiation efficiency,
mutual coupling, or multi-face scattering and shielding. The default
direction set has equal weights and is closed under cuboid rotations.
Use --seeds to refine it for sensitive cases.

Files
-----
  Predict_CubeSat_Pattern.py    reader entry point (command-line program)
  CP_Patch_Model.py             four-slot circularly polarized patch source
  Finite_Ground_Model.py        finite conducting-face (physical-optics) model
  Predict_Cuboid_Coverage.py    shared patch sizing and plotting helpers
  CubeSat_Geometry.py           face frames, defaults and direction set
  CubeSat_Layout_Template.html  template for the interactive HTML views
  requirements.txt              Python package versions used for verification
  LICENSE                       MIT License
  CITATION.cff                  citation metadata

The prediction script is the reader entry point. The other files are its
supporting model, plotting and display modules. The exhaustive placement
search used in the paper is not included. The archive contains
no FEM inputs or raw outputs.

Contact
-------
Daisuke Nakayama, Kyushu Institute of Technology
nakayama@ele.kyutech.ac.jp

License
-------
MIT License (see LICENSE). Copyright (c) 2026 Daisuke Nakayama.

Version and citation
--------------------
v1.0.0, archived on Zenodo: https://doi.org/10.5281/zenodo.24938482
All versions (resolves to the latest): https://doi.org/10.5281/zenodo.24938481
Source: https://github.com/nakayamadaisuke199/cubesat-patch-coverage

If you use this software, please cite the accompanying paper:
D. Nakayama, "Coverage-Driven Placement and Orientation of S-Band TT&C
Patch Antennas on CubeSats," IEEE Journal on Miniaturization for Air and
Space Systems (submitted).
