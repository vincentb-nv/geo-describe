"""Read geometry, materials, and stage metadata from OpenUSD files.

USD stores polygons as a flat ``faceVertexIndices`` array partitioned by
``faceVertexCounts``, and it allows n-gons. Rendering needs plain triangles with
per-vertex UVs, so this module triangulates faces and, when UVs or normals are
faceVarying, unwelds shared points so each face corner gets its own vertex.

Unwelding leaves every vertex owned by exactly one triangle, which makes averaged
vertex normals degenerate into flat ones. Normals are therefore resolved here
rather than left to the renderer.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np
from pxr import Usd, UsdGeom, UsdShade

from geo_describe.core.loaders.normals import (
    smooth_normals,
    transform_normals,
)
from geo_describe.core.scene import (
    GeometryPart,
    LoadedScene,
    MaterialInfo,
    MeshInfo,
    SceneSummary,
)

PREVIEW_SURFACE = "UsdPreviewSurface"
UV_TEXTURE = "UsdUVTexture"
UV_PRIMVAR_NAMES = ("st", "st0", "UVMap", "uv", "map1")
# USD interpolations that give one value per point rather than per face corner.
POINT_INTERPOLATIONS = ("vertex", "varying")


def _fan_triangulate(counts: np.ndarray, indices: np.ndarray) -> np.ndarray:
    """Convert USD face-vertex counts/indices into a triangle array.

    Faces are fanned from their first corner, which is correct for the convex
    polygons that dominate real assets. All-triangle and all-quad meshes take
    vectorized fast paths; mixed n-gon meshes fall back to a per-face loop.

    Args:
        counts: Corner count per face, i.e. USD ``faceVertexCounts``.
        indices: Flat vertex indices for all faces, i.e. ``faceVertexIndices``.

    Returns:
        Integer array of shape ``(M, 3)``, empty if there is nothing to draw.
    """
    counts = np.asarray(counts, dtype=np.int64)
    indices = np.asarray(indices, dtype=np.int64)
    if counts.size == 0:
        return np.zeros((0, 3), dtype=np.int64)

    if (counts == 3).all():
        return indices.reshape(-1, 3)
    if (counts == 4).all():
        quads = indices.reshape(-1, 4)
        return np.vstack([quads[:, [0, 1, 2]], quads[:, [0, 2, 3]]])

    triangles = []
    cursor = 0
    for count in counts:
        count = int(count)
        face = indices[cursor : cursor + count]
        cursor += count
        for i in range(1, count - 1):
            triangles.append((face[0], face[i], face[i + 1]))
    if not triangles:
        return np.zeros((0, 3), dtype=np.int64)
    return np.asarray(triangles, dtype=np.int64)


def _texture_path(asset) -> Optional[Path]:
    """Resolve an `Sdf.AssetPath` to an existing file, or ``None``.

    Prefers USD's resolved path so relative references like
    ``./textures/albedo.png`` work. Returns ``None`` for missing files, which lets
    the renderer fall back to a flat color instead of failing.
    """
    if asset is None:
        return None
    resolved = getattr(asset, "resolvedPath", "") or getattr(asset, "path", "")
    if not resolved:
        return None
    path = Path(resolved)
    return path if path.exists() else None


def _resolve_input(shader_input):
    """Read a shader input as either a constant value or a texture.

    A `UsdPreviewSurface` input is either authored inline (``diffuseColor = (1, 0, 0)``)
    or connected to an upstream shader. Only a direct `UsdUVTexture` connection is
    followed; anything else, such as a procedural node, yields ``(None, None)``.

    Returns:
        Tuple of ``(constant_value, texture_path)`` with at most one set.
    """
    if shader_input is None:
        return None, None
    if shader_input.HasConnectedSource():
        source = shader_input.GetConnectedSource()
        if not source:
            return None, None
        source_shader = UsdShade.Shader(source[0].GetPrim())
        if source_shader and source_shader.GetShaderId() == UV_TEXTURE:
            file_input = source_shader.GetInput("file")
            return None, _texture_path(file_input.Get() if file_input else None)
        return None, None
    return shader_input.Get(), None


def _find_preview_surface(material: UsdShade.Material) -> Optional[UsdShade.Shader]:
    """Find the material's `UsdPreviewSurface` shader, if it has one.

    SimReady assets ship several shaders per material, pairing the portable
    `UsdPreviewSurface` with renderer-specific ones like OmniPBR. Searching by
    shader ID picks the portable one regardless of authoring order.
    """
    for prim in Usd.PrimRange(material.GetPrim()):
        shader = UsdShade.Shader(prim)
        if shader and shader.GetShaderId() == PREVIEW_SURFACE:
            return shader
    return None


def _extract_material(prim: Usd.Prim) -> Optional[MaterialInfo]:
    """Resolve the material bound to a prim, including inherited bindings.

    Returns ``None`` when nothing is bound, or a name-only :class:`MaterialInfo`
    when a material exists but exposes no `UsdPreviewSurface` to read.
    """
    bound = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial()
    material = bound[0] if isinstance(bound, (tuple, list)) else bound
    if not material:
        return None

    name = material.GetPrim().GetName()
    shader = _find_preview_surface(material)
    if shader is None:
        return MaterialInfo(name=name)

    diffuse_color, diffuse_texture = _resolve_input(shader.GetInput("diffuseColor"))
    roughness, orm_texture = _resolve_input(shader.GetInput("roughness"))
    metallic, _ = _resolve_input(shader.GetInput("metallic"))
    opacity, _ = _resolve_input(shader.GetInput("opacity"))
    _, normal_texture = _resolve_input(shader.GetInput("normal"))

    return MaterialInfo(
        name=name,
        diffuse_color=tuple(float(c) for c in diffuse_color) if diffuse_color is not None else None,
        diffuse_texture=diffuse_texture,
        normal_texture=normal_texture,
        orm_texture=orm_texture,
        roughness=float(roughness) if roughness is not None else None,
        metallic=float(metallic) if metallic is not None else None,
        opacity=float(opacity) if opacity is not None else 1.0,
    )


def _read_uvs(prim: Usd.Prim):
    """Read the first available UV primvar, flattening any index table.

    UV sets go by several names across DCC tools, so :data:`UV_PRIMVAR_NAMES` is
    tried in order. Indexed primvars are expanded to one value per element so
    callers only deal with flat arrays.

    Returns:
        Tuple of ``(values, interpolation)``, or ``(None, None)`` if the prim has
        no UVs. ``interpolation`` is a USD token such as ``"faceVarying"`` or
        ``"vertex"`` and determines whether the mesh must be unwelded.
    """
    api = UsdGeom.PrimvarsAPI(prim)
    for name in UV_PRIMVAR_NAMES:
        primvar = api.GetPrimvar(name)
        if not primvar or not primvar.HasValue():
            continue
        values = np.asarray(primvar.Get(), dtype=np.float32)
        if primvar.IsIndexed():
            indices = np.asarray(primvar.GetIndices(), dtype=np.int64)
            values = values[indices]
        return values, primvar.GetInterpolation()
    return None, None


def _read_normals(mesh: UsdGeom.Mesh, time: Usd.TimeCode):
    """Read authored normals from the ``normals`` attribute or a normals primvar.

    Authored normals carry the asset's intended smoothing, including hard edges
    on creased geometry, so they beat anything recomputed from topology.

    Returns:
        Tuple of ``(values, interpolation)``, or ``(None, None)`` if the mesh
        authors no normals.
    """
    primvar = UsdGeom.PrimvarsAPI(mesh.GetPrim()).GetPrimvar("normals")
    if primvar and primvar.HasValue():
        values = np.asarray(primvar.Get(time), dtype=np.float64)
        if primvar.IsIndexed():
            values = values[np.asarray(primvar.GetIndices(time), dtype=np.int64)]
        return values, primvar.GetInterpolation()

    attr = mesh.GetNormalsAttr()
    if attr and attr.HasValue():
        return np.asarray(attr.Get(time), dtype=np.float64), mesh.GetNormalsInterpolation()
    return None, None


def _align_to_vertices(values, interpolation, indices, point_count, unwelded):
    """Map primvar values onto the final vertex array, or drop them if mismatched.

    An unwelded mesh has one vertex per face corner, so faceVarying values line up
    directly and per-point values must be scattered through ``indices``. A welded
    mesh can only carry per-point values.

    Returns:
        Array aligned with the part's vertices, or ``None`` if the values cannot
        be expressed per-vertex.
    """
    if values is None:
        return None
    per_point = interpolation in POINT_INTERPOLATIONS and len(values) == point_count
    if unwelded:
        if interpolation == "faceVarying" and len(values) == len(indices):
            return values
        return values[indices] if per_point else None
    return values if per_point else None


def _build_part(prim: Usd.Prim, time: Usd.TimeCode) -> Optional[GeometryPart]:
    """Turn a single USD mesh prim into a renderable, world-space part.

    Triangulates the faces, unwelds the mesh when UVs are faceVarying, and bakes
    the local-to-world transform into the vertices.

    Args:
        prim: A prim that is a `UsdGeom.Mesh`.
        time: Time code to sample attributes at.

    Returns:
        The part, or ``None`` if the prim has no usable topology.
    """
    mesh = UsdGeom.Mesh(prim)
    points_attr = mesh.GetPointsAttr()
    counts_attr = mesh.GetFaceVertexCountsAttr()
    indices_attr = mesh.GetFaceVertexIndicesAttr()
    if not points_attr or not counts_attr or not indices_attr:
        return None

    points = points_attr.Get(time)
    counts = counts_attr.Get(time)
    indices = indices_attr.Get(time)
    if not points or not counts or not indices:
        return None

    points = np.asarray(points, dtype=np.float64)
    counts = np.asarray(counts, dtype=np.int64)
    indices = np.asarray(indices, dtype=np.int64)

    uvs, uv_interpolation = _read_uvs(prim)
    normals, normal_interpolation = _read_normals(mesh, time)

    # A faceVarying primvar holds one value per face corner, which shared points
    # cannot represent. Splitting points into per-corner vertices is the only way
    # to keep those UVs and normals.
    def is_face_varying(values, interpolation) -> bool:
        return (
            values is not None
            and interpolation == "faceVarying"
            and len(values) == len(indices)
        )

    unwelded = is_face_varying(uvs, uv_interpolation) or is_face_varying(
        normals, normal_interpolation
    )
    welded_faces = _fan_triangulate(counts, indices)
    if unwelded:
        vertices = points[indices]
        faces = _fan_triangulate(counts, np.arange(len(indices), dtype=np.int64))
    else:
        vertices = points
        faces = welded_faces

    if faces.size == 0:
        return None

    uvs = _align_to_vertices(uvs, uv_interpolation, indices, len(points), unwelded)
    normals = _align_to_vertices(
        normals, normal_interpolation, indices, len(points), unwelded
    )
    if normals is None:
        # Averaging must happen on the welded topology; on unwelded vertices each
        # normal would only ever see its own triangle and come out flat.
        point_normals = smooth_normals(points, welded_faces)
        normals = point_normals[indices] if unwelded else point_normals

    # USD uses row-vector matrices, so points multiply on the left.
    matrix = np.asarray(
        UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(time), dtype=np.float64
    ).reshape(4, 4)
    # Apple's Accelerate BLAS raises spurious FP flags on this matmul.
    with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
        vertices = vertices @ matrix[:3, :3] + matrix[3, :3]

    return GeometryPart(
        name=prim.GetName(),
        path=str(prim.GetPath()),
        vertices=vertices,
        faces=faces,
        uvs=uvs,
        normals=transform_normals(normals, matrix[:3, :3]),
        material=_extract_material(prim),
    )


def load_usd(path: Path) -> LoadedScene:
    """Load every mesh on a USD stage, along with its materials and metadata.

    Traverses the composed stage, including inside instanceable prims, so
    references, payloads, instances, and inherited material bindings are all
    resolved. Prims that are not meshes still contribute to the recorded hierarchy.

    Args:
        path: Path to a ``.usd``, ``.usda``, ``.usdc``, or ``.usdz`` file.

    Returns:
        The stage's geometry and metadata.

    Raises:
        ValueError: If the stage cannot be opened or contains no mesh geometry.
    """
    stage = Usd.Stage.Open(str(path))
    if stage is None:
        raise ValueError(f"Failed to open USD stage: {path}")

    time = Usd.TimeCode.Default()
    parts: list[GeometryPart] = []
    meshes: list[MeshInfo] = []
    hierarchy: list[str] = []

    # Instance proxies are needed because SimReady and many Omniverse assets mark
    # their geometry instanceable, and a plain Traverse() stops at the instance.
    for prim in Usd.PrimRange.Stage(stage, Usd.TraverseInstanceProxies()):
        hierarchy.append(f"{prim.GetPath()} ({prim.GetTypeName()})")
        if not prim.IsA(UsdGeom.Mesh):
            continue

        part = _build_part(prim, time)
        if part is None:
            continue

        parts.append(part)
        meshes.append(
            MeshInfo(
                name=part.name,
                path=part.path,
                prim_type=str(prim.GetTypeName()),
                vertex_count=int(part.vertices.shape[0]),
                face_count=int(part.faces.shape[0]),
                bounds_min=tuple(part.vertices.min(axis=0).tolist()),
                bounds_max=tuple(part.vertices.max(axis=0).tolist()),
                material=part.material,
            )
        )

    if not parts:
        raise ValueError(f"No renderable mesh geometry found in {path}")

    stacked = np.vstack([p.vertices for p in parts])
    default_prim = stage.GetDefaultPrim()

    summary = SceneSummary(
        source_path=path,
        format="usd",
        default_prim=str(default_prim.GetPath()) if default_prim else None,
        up_axis=UsdGeom.GetStageUpAxis(stage),
        meters_per_unit=float(UsdGeom.GetStageMetersPerUnit(stage)),
        mesh_count=len(meshes),
        total_vertices=sum(m.vertex_count for m in meshes),
        total_faces=sum(m.face_count for m in meshes),
        scene_bounds_min=tuple(stacked.min(axis=0).tolist()),
        scene_bounds_max=tuple(stacked.max(axis=0).tolist()),
        meshes=meshes,
        hierarchy=hierarchy,
    )

    return LoadedScene(summary=summary, parts=parts)
