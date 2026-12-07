"""Cuboid face frames, default substrate values and the equal-weight direction set."""

import itertools

import numpy as np


HEIGHT_MM = 1.575
EPSILON_R = 2.20
FACE_NAMES = ("+X", "-X", "+Y", "-Y", "+Z", "-Z")
IDENTITY = np.eye(3, dtype=int)
REAR = np.diag([1, -1, -1])
FRAMES = tuple(frame @ rotation for frame in
               (IDENTITY[:, [1, 2, 0]], IDENTITY[:, [2, 0, 1]], IDENTITY)
               for rotation in (IDENTITY, REAR))


def sphere(seeds):
    rotations = [rotation for order in itertools.permutations(range(3))
                 for signs in itertools.product((1, -1), repeat=3)
                 if round(np.linalg.det(rotation := IDENTITY[:, order] @ np.diag(signs))) == 1]
    index = np.arange(seeds) + .5
    cosine = 2 * index / seeds - 1
    azimuth = 2 * np.pi * index * ((np.sqrt(5) - 1) / 2)
    sine = np.sqrt(1 - cosine**2)
    base = np.column_stack((sine * np.cos(azimuth), sine * np.sin(azimuth), cosine))
    rays = np.concatenate([base @ rotation.T for rotation in rotations])
    lookup = {tuple(rotation.ravel()): index for index, rotation in enumerate(rotations)}

    def permutation(rotation):
        blocks = [lookup[tuple((rotation @ other).ravel())] for other in rotations]
        return (np.array(blocks)[:, None] * seeds + np.arange(seeds)).ravel()

    theta = np.arccos(rays[:, 2])
    phi = np.arctan2(rays[:, 1], rays[:, 0])
    polar = np.column_stack((np.cos(theta) * np.cos(phi), np.cos(theta) * np.sin(phi), -np.sin(theta)))
    azimuthal = np.column_stack((-np.sin(phi), np.cos(phi), np.zeros_like(phi)))
    return rays, theta, phi, polar, azimuthal, permutation
