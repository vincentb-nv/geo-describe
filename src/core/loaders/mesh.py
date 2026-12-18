"""Read triangle-mesh formats (STL, OBJ, PLY, glTF/GLB) via trimesh.

Produces the same :class:`LoadedScene` shape as the USD loader so the renderer and
prompt builder do not care which format a file came from. Unlike USD, these formats
carry no stage units or up-axis, so those default to meters and Y-up. glTF embeds
textures in the file, so they arrive as in-memory images rather than paths.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np
import trimesh

from geo_describe.core.loaders.normals import transform_normals
from geo_describe.core.scene import (
    GeometryPart,
    LoadedScene,
    MaterialInfo,
    MeshInfo,
    SceneSummary,
)


def _material_from_visual(visual) -> Optional[MaterialInfo]:
    """Adapt a trimesh visual into a :class:`MaterialInfo`.

    trimesh exposes either a PBR material (glTF) or a simple one (OBJ/MTL), and the
    attribute names differ between them, hence the defensive lookups. Base colors
    are normalized to floats in 0-1 since OBJ may report 0-255.
    """
    material = getattr(visual, "material", None)
    if material is None:
        return None

    diffuse_image = None
    texture = getattr(material, "baseColorTexture", None) or getattr(material, "image", None)
    if texture is not None:
        diffuse_image = np.asarray(texture.convert("RGB"))

    diffuse_color = None
    base_color = getattr(material, "baseColorFactor", None) or getattr(material, "diffuse", None)
    if base_color is not None:
        values = np.asarray(base_color, dtype=np.float64).ravel()
        if values.max(initial=0.0) > 1.0:
            values = values / 255.0
        diffuse_color = tuple(values[:3].tolist())

    return MaterialInfo(
        name=getattr(material, "name", None),
        diffuse_color=diffuse_color,
        diffuse_image=diffuse_image,
        roughness=getattr(material, "roughnessFactor", None),
        metallic=getattr(material, "metallicFactor", None),
    )


def _uvs_from_visual(visual, vertex_count: int) -> Optional[np.ndarray]:
    """Extract per-vertex UVs, discarding them if they do not match the vertices.

    A length mismatch means the UVs cannot be applied safely, so returning ``None``
    lets the renderer fall back to a flat color rather than mapping garbage.
    """
    uv = getattr(visual, "uv", None)
    if uv is None:
        return None
    uv = np.asarray(uv, dtype=np.float32)
    return uv if len(uv) == vertex_count else None


def load_mesh(path: Path) -> LoadedScene:
    """Load a triangle-mesh file, along with its materials and metadata.

    Args:
        path: Path to an STL, OBJ, PLY, GLB, or glTF file.

    Returns:
        The file's geometry and metadata.

    Raises:
        ValueError: If the file contains no triangle geometry.
    """
    loaded = trimesh.load(str(path), force="scene", process=False)
    if isinstance(loaded, trimesh.Trimesh):
        scene = trimesh.Scene()
        scene.add_geometry(loaded, geom_name=path.stem)
    elif isinstance(loaded, trimesh.Scene) and loaded.geometry:
        scene = loaded
    else:
        raise ValueError(f"No renderable mesh geometry found in {path}")

    parts: list[GeometryPart] = []
    meshes: list[MeshInfo] = []

    # Bake node transforms so every part is in world space, matching the USD loader.
    for name, geom, transform in _iter_world_geometry(scene):
        if not isinstance(geom, trimesh.Trimesh) or geom.faces.size == 0:
            continue

        vertices = trimesh.transform_points(geom.vertices.astype(np.float64), transform)
        material = _material_from_visual(geom.visual)
        # trimesh returns the file's authored normals when present and smooth
        # averaged ones otherwise, which is exactly the preference we want.
        normals = transform_normals(
            np.asarray(geom.vertex_normals, dtype=np.float64), transform[:3, :3].T
        )
        part = GeometryPart(
            name=str(name),
            path=str(name),
            vertices=vertices,
            faces=np.asarray(geom.faces, dtype=np.int64),
            uvs=_uvs_from_visual(geom.visual, len(vertices)),
            normals=normals,
            material=material,
        )
        parts.append(part)
        meshes.append(
            MeshInfo(
                name=part.name,
                path=part.path,
                prim_type="Mesh",
                vertex_count=int(vertices.shape[0]),
                face_count=int(part.faces.shape[0]),
                bounds_min=tuple(vertices.min(axis=0).tolist()),
                bounds_max=tuple(vertices.max(axis=0).tolist()),
                material=material,
            )
        )

    if not parts:
        raise ValueError(f"No renderable mesh geometry found in {path}")

    stacked = np.vstack([p.vertices for p in parts])
    summary = SceneSummary(
        source_path=path,
        format=path.suffix.lower().lstrip("."),
        default_prim=None,
        up_axis="Y",
        meters_per_unit=1.0,
        mesh_count=len(meshes),
        total_vertices=sum(m.vertex_count for m in meshes),
        total_faces=sum(m.face_count for m in meshes),
        scene_bounds_min=tuple(stacked.min(axis=0).tolist()),
        scene_bounds_max=tuple(stacked.max(axis=0).tolist()),
        meshes=meshes,
        hierarchy=[f"{m.path} (Mesh)" for m in meshes],
    )

    return LoadedScene(summary=summary, parts=parts)


def _iter_world_geometry(scene: trimesh.Scene):
    """Yield ``(name, mesh, transform)`` for each instance in the scene graph.

    Walking the graph rather than ``scene.geometry`` keeps instance placement
    intact, since one mesh may appear at several transforms. Files with a broken or
    absent graph fall back to untransformed geometry.
    """
    try:
        for node in scene.graph.nodes_geometry:
            transform, geometry_name = scene.graph[node]
            yield geometry_name, scene.geometry[geometry_name], transform
    except Exception:
        for name, geom in scene.geometry.items():
            yield name, geom, np.eye(4)
