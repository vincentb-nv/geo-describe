"""Measured facts about a scene, normalized to meters.

These come from the loaders, never from the model. They fill the ``measured`` block of
the output record and give the prompt real-world sizes to describe.
"""

from __future__ import annotations

from typing import Any

from geo_describe.core.scene import SceneSummary

_PRECISION = 6


def _in_meters(values: tuple, meters_per_unit: float) -> list[float]:
    return [round(float(v) * meters_per_unit, _PRECISION) for v in values]


def measured_block(summary: SceneSummary) -> dict[str, Any]:
    """Describe the scene's size and complexity, with every length in meters."""
    scale = summary.meters_per_unit
    return {
        "up_axis": summary.up_axis,
        "meters_per_unit": summary.meters_per_unit,
        "size_m": _in_meters(summary.size, scale),
        "bounds_min_m": _in_meters(summary.scene_bounds_min, scale),
        "bounds_max_m": _in_meters(summary.scene_bounds_max, scale),
        "mesh_count": summary.mesh_count,
        "total_vertices": summary.total_vertices,
        "total_faces": summary.total_faces,
        "has_textures": any(m.material and m.material.has_texture for m in summary.meshes),
    }


def part_blocks(summary: SceneSummary, limit: int) -> list[dict[str, Any]]:
    """Describe the first ``limit`` parts: name, size in meters, and material."""
    scale = summary.meters_per_unit
    parts = []
    for mesh in summary.meshes[:limit]:
        extent = tuple(hi - lo for lo, hi in zip(mesh.bounds_min, mesh.bounds_max))
        material = mesh.material
        parts.append(
            {
                "name": mesh.name,
                "size_m": _in_meters(extent, scale),
                "material": material.name if material else None,
                "color": list(material.diffuse_color) if material and material.diffuse_color else None,
            }
        )
    return parts
