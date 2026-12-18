"""The in-memory geometry model every loader produces and every tool consumes.

Loading a file produces a :class:`LoadedScene`, which splits into two halves that
serve different consumers:

* :class:`GeometryPart` carries the heavy numeric arrays, for rendering.
* :class:`SceneSummary` carries the lightweight, JSON-serializable description, for
  printing and for embedding in prompts.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

import numpy as np


@dataclass
class MaterialInfo:
    """Surface appearance resolved from a USD `UsdPreviewSurface` or glTF material.

    Every field is optional because source assets vary widely: some bind a full
    PBR texture set, some only a constant color, and some no material at all.
    """

    name: Optional[str] = None
    diffuse_color: Optional[tuple] = None
    diffuse_texture: Optional[Path] = None
    normal_texture: Optional[Path] = None
    orm_texture: Optional[Path] = None
    roughness: Optional[float] = None
    metallic: Optional[float] = None
    opacity: float = 1.0
    # Textures that live in memory rather than on disk (glTF/GLB embeds them).
    diffuse_image: Optional[np.ndarray] = None

    @property
    def has_texture(self) -> bool:
        """Whether a diffuse texture is available, on disk or in memory."""
        return self.diffuse_texture is not None or self.diffuse_image is not None

    def to_dict(self) -> dict[str, Any]:
        """Summarize as JSON-safe values, reducing textures to their file names."""
        return {
            "name": self.name,
            "diffuse_color": list(self.diffuse_color) if self.diffuse_color else None,
            "diffuse_texture": self.diffuse_texture.name if self.diffuse_texture else None,
            "normal_texture": self.normal_texture.name if self.normal_texture else None,
            "orm_texture": self.orm_texture.name if self.orm_texture else None,
            "roughness": self.roughness,
            "metallic": self.metallic,
            "opacity": self.opacity,
            "textured": self.has_texture,
        }


@dataclass
class GeometryPart:
    """A triangulated, world-space piece of geometry ready to render.

    Node transforms are already baked into ``vertices``, so parts can be drawn
    independently without walking a hierarchy.

    Attributes:
        name: Short display name, typically the USD prim name.
        path: Full source path, e.g. the USD prim path.
        vertices: Float array of shape ``(N, 3)`` in world space.
        faces: Integer array of shape ``(M, 3)`` indexing into ``vertices``.
        uvs: Per-vertex texture coordinates of shape ``(N, 2)``, if the source had
            them. Meshes with faceVarying UVs are unwelded during loading so that
            this stays per-vertex and aligned with ``vertices``.
        normals: Per-vertex unit normals of shape ``(N, 3)``. Loaders always
            populate this, preferring the source's authored normals and computing
            smooth ones otherwise. Unwelding makes each vertex unique to one
            triangle, so the renderer cannot recover smooth shading on its own.
        material: Resolved appearance, or ``None`` when nothing was bound.
    """

    name: str
    path: str
    vertices: np.ndarray
    faces: np.ndarray
    uvs: Optional[np.ndarray] = None
    normals: Optional[np.ndarray] = None
    material: Optional[MaterialInfo] = None


@dataclass
class MeshInfo:
    """Per-mesh statistics for reporting, without the vertex or face arrays.

    This is the metadata twin of :class:`GeometryPart`: same mesh, but cheap to
    serialize into the Cosmos prompt or an ``inspect`` table.
    """

    name: str
    path: str
    prim_type: str
    vertex_count: int
    face_count: int
    bounds_min: tuple
    bounds_max: tuple
    material: Optional[MaterialInfo] = None


@dataclass
class SceneSummary:
    """Whole-file description: stage settings, totals, and per-mesh metadata.

    ``up_axis`` and ``meters_per_unit`` come from the USD stage and matter
    downstream: the renderer orients its cameras by the up axis, and the units let
    Cosmos reason about real-world scale.
    """

    source_path: Path
    format: str
    default_prim: Optional[str]
    up_axis: str
    meters_per_unit: float
    mesh_count: int
    total_vertices: int
    total_faces: int
    scene_bounds_min: tuple
    scene_bounds_max: tuple
    meshes: list = field(default_factory=list)
    hierarchy: list = field(default_factory=list)

    @property
    def size(self) -> tuple:
        """Bounding-box extent per axis, in stage units."""
        return tuple(
            float(hi - lo) for lo, hi in zip(self.scene_bounds_min, self.scene_bounds_max)
        )

    def to_dict(self) -> dict[str, Any]:
        """Render as the JSON block embedded in the Cosmos prompt."""
        return {
            "source": str(self.source_path),
            "format": self.format,
            "default_prim": self.default_prim,
            "up_axis": self.up_axis,
            "meters_per_unit": self.meters_per_unit,
            "mesh_count": self.mesh_count,
            "total_vertices": self.total_vertices,
            "total_faces": self.total_faces,
            "scene_bounds": {
                "min": list(self.scene_bounds_min),
                "max": list(self.scene_bounds_max),
                "size": list(self.size),
            },
            "meshes": [
                {
                    "name": m.name,
                    "path": m.path,
                    "type": m.prim_type,
                    "vertices": m.vertex_count,
                    "faces": m.face_count,
                    "bounds": {"min": list(m.bounds_min), "max": list(m.bounds_max)},
                    "material": m.material.to_dict() if m.material else None,
                }
                for m in self.meshes
            ],
            "hierarchy": self.hierarchy,
        }


@dataclass
class LoadedScene:
    """Everything one source file yields: metadata plus renderable geometry.

    Attributes:
        summary: Metadata for reporting and prompting.
        parts: :class:`GeometryPart` values for the renderer.
    """

    summary: SceneSummary
    parts: list

