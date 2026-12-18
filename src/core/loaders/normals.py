"""Vertex normal helpers shared by the loaders.

Loaders resolve normals themselves rather than leaving it to the renderer. Both
formats can unweld a mesh so that every vertex belongs to a single triangle, and
on such a mesh averaging neighbouring faces is a no-op that yields flat shading.
"""

from __future__ import annotations

import numpy as np


def normalize(vectors: np.ndarray) -> np.ndarray:
    """Scale rows to unit length, leaving degenerate zero-length rows untouched."""
    lengths = np.linalg.norm(vectors, axis=1, keepdims=True)
    return vectors / np.where(lengths > 0.0, lengths, 1.0)


def smooth_normals(points: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """Compute area-weighted vertex normals over welded topology.

    Used only for meshes that author none. The cross products are left
    unnormalized so larger triangles contribute proportionally more.

    Args:
        points: Vertex positions of shape ``(N, 3)``.
        faces: Triangle indices of shape ``(M, 3)`` into ``points``. These must be
            the welded indices, otherwise every normal sees only its own triangle.

    Returns:
        Unnormalized per-point normals of shape ``(N, 3)``.
    """
    triangles = points[faces]
    face_normals = np.cross(
        triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0]
    )
    normals = np.zeros(points.shape, dtype=np.float64)
    for corner in range(3):
        np.add.at(normals, faces[:, corner], face_normals)
    return normals


def transform_normals(normals: np.ndarray, linear: np.ndarray) -> np.ndarray:
    """Apply a transform's inverse transpose so normals survive non-uniform scale.

    Falls back to the plain linear part for singular matrices, such as a mesh
    flattened to zero thickness, where the inverse does not exist.

    Args:
        normals: Per-vertex normals of shape ``(N, 3)``.
        linear: The transform's upper-left 3x3 block, in row-vector convention.

    Returns:
        Unit-length normals in the transform's target space.
    """
    try:
        normal_matrix = np.linalg.inv(linear).T
    except np.linalg.LinAlgError:
        normal_matrix = linear
    # Apple's Accelerate BLAS raises spurious FP flags on this matmul.
    with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
        return normalize(normals @ normal_matrix)
