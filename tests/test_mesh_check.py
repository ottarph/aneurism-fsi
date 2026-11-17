# Copyright (C) 2026 Ottar Hellan
#
# SPDX-License-Identifier: MIT

import numpy as np
import pytest

from mesh_check import point_triangle_distance, surface_distance

A, B, C = np.array([0.0, 0.0, 0.0]), np.array([1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0])


@pytest.mark.parametrize(
    "p, expected",
    [
        ([0.2, 0.2, 0.5], 0.5),  # above the face
        ([0.2, 0.2, -0.3], 0.3),  # below the face
        ([-1.0, -1.0, 0.0], np.sqrt(2.0)),  # vertex region of a
        ([2.0, -1.0, 0.0], np.sqrt(2.0)),  # vertex region of b
        ([0.5, -2.0, 1.0], np.sqrt(5.0)),  # edge region of ab
        ([-3.0, 0.5, 0.0], 3.0),  # edge region of ac
        ([1.0, 1.0, 0.0], np.sqrt(0.5)),  # edge region of bc
        ([0.0, 0.0, 0.0], 0.0),  # on a vertex
    ],
)
def test_point_triangle_distance_regions(p, expected):
    d = point_triangle_distance(np.array([p]), A[None], B[None], C[None])
    assert d[0] == pytest.approx(expected, abs=1e-14)


def brute_force(p, a, b, c, n=400):
    """Distance from p to a fine sample of the triangle: an upper bound, close to the exact distance."""
    s, t = np.meshgrid(np.linspace(0, 1, n), np.linspace(0, 1, n))
    keep = s + t <= 1
    points = a + s[keep, None] * (b - a) + t[keep, None] * (c - a)
    return np.linalg.norm(points - p, axis=1).min()


def test_point_triangle_distance_random():
    rng = np.random.default_rng(0)
    p, a, b, c = (rng.normal(size=(20, 3)) for _ in range(4))
    d = point_triangle_distance(p, a, b, c)
    reference = np.array([brute_force(*args) for args in zip(p, a, b, c, strict=True)])
    assert np.all(d <= reference + 1e-12)
    assert np.allclose(d, reference, atol=1e-2)


def test_surface_distance_matches_all_triangles():
    """A wavy triangulated sheet: the distance from the k nearest centroids equals that over every triangle."""
    n = 12
    s, t = np.meshgrid(np.linspace(0, 1, n), np.linspace(0, 1, n), indexing="ij")
    x = np.column_stack([s.ravel(), t.ravel(), 0.05 * np.sin(4 * s.ravel()) * np.cos(3 * t.ravel())])
    index = np.arange(n * n).reshape(n, n)
    quads = np.column_stack(
        [index[:-1, :-1].ravel(), index[1:, :-1].ravel(), index[1:, 1:].ravel(), index[:-1, 1:].ravel()]
    )
    triangles = np.concatenate([quads[:, [0, 1, 2]], quads[:, [0, 2, 3]]])
    rng = np.random.default_rng(1)
    points = rng.uniform([0.1, 0.1, -0.2], [0.9, 0.9, 0.2], size=(50, 3))
    d = surface_distance(points, x, triangles, k=16)
    every = np.min(
        [
            point_triangle_distance(points, *(np.broadcast_to(x[tri[i]], points.shape) for i in range(3)))
            for tri in triangles
        ],
        axis=0,
    )
    assert np.allclose(d, every, rtol=0, atol=1e-15)
