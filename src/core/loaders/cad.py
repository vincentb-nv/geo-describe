"""Read CAD formats (STEP, IGES) by tessellating their B-rep geometry.

CAD files describe exact surfaces rather than triangles, so they are meshed here
with OpenCascade (through build123d) and then handed on as the same
:class:`LoadedScene` the USD and mesh loaders produce.

Conventions this loader fixes, since CAD files do not state them:

* Units are millimeters. OpenCascade converts STEP and IGES to mm on import,
  whatever unit the file was authored in.
* The up axis is Z, the usual CAD convention.
* Each solid becomes one part, named after its label in the assembly tree, so a
  multi-part assembly stays a set of named components rather than one blob.
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterator, Optional

import numpy as np

from geo_describe.core.loaders.normals import normalize, smooth_normals
from geo_describe.core.scene import (
    GeometryPart,
    LoadedScene,
    MaterialInfo,
    MeshInfo,
    SceneSummary,
)

STEP_EXTENSIONS = {".step", ".stp"}

# OpenCascade normalizes imported geometry to millimeters.
METERS_PER_UNIT = 0.001

# Mesh deviation limits. The linear one scales with the model so a 5 mm bracket
# and a 5 m cell are both tessellated sensibly; the angular one (radians) bounds
# how coarse a curved surface may look regardless of size.
LINEAR_DEFLECTION_RATIO = 2e-4
MIN_LINEAR_DEFLECTION = 1e-3
ANGULAR_DEFLECTION = 0.1


def _import_shape(path: Path):
    """Read a STEP or IGES file into a build123d shape.

    Raises:
        ValueError: If the file cannot be read or contains no shape.
    """
    suffix = path.suffix.lower()
    try:
        if suffix in STEP_EXTENSIONS:
            from build123d import import_step

            return import_step(str(path))

        from build123d import Shape
        from OCP.IFSelect import IFSelect_RetDone
        from OCP.IGESControl import IGESControl_Reader

        reader = IGESControl_Reader()
        if reader.ReadFile(str(path)) != IFSelect_RetDone:
            raise ValueError("not a readable IGES file")
        reader.TransferRoots()
        return Shape.cast(reader.OneShape())
    except ValueError:
        raise
    except Exception as exc:
        raise ValueError(f"Could not read CAD file {path}: {exc}") from exc


def _leaves(node, trail: tuple = ()) -> Iterator[tuple]:
    """Yield ``(path, shape)`` for each solid, descending the assembly tree.

    A node with children is an assembly, so its own solids are those of its
    children. A leaf holding several solids is split so each stays addressable. A
    leaf with no solids (surface-only IGES, for instance) is yielded as it is.
    """
    label = (getattr(node, "label", "") or "").strip()
    here = trail + ((label,) if label else ())

    if node.children:
        for child in node.children:
            yield from _leaves(child, here)
        return

    solids = list(node.solids())
    if len(solids) <= 1:
        yield here, (solids[0] if solids else node)
        return
    for index, solid in enumerate(solids):
        yield here + (f"solid_{index}",), solid


def _material(shape) -> Optional[MaterialInfo]:
    """Read the color a STEP file attached to a shape, if any."""
    color = getattr(shape, "color", None)
    if color is None:
        return None
    try:
        rgba = tuple(float(c) for c in color.to_tuple())
    except Exception:
        return None
    return MaterialInfo(diffuse_color=rgba[:3], opacity=rgba[3] if len(rgba) > 3 else 1.0)


def _tessellate(shape, linear: float):
    """Triangulate one shape into world-space arrays, or ``None`` if it has none.

    build123d meshes face by face and does not share vertices between faces, which
    is what keeps hard CAD edges sharp: normals can only be averaged within a face.
    """
    vertices, triangles = shape.tessellate(linear, ANGULAR_DEFLECTION)
    if not vertices or not triangles:
        return None
    points = np.array([(v.X, v.Y, v.Z) for v in vertices], dtype=np.float64)
    faces = np.asarray(triangles, dtype=np.int64)
    return points, faces


def load_cad(path: Path) -> LoadedScene:
    """Load a STEP or IGES file as a set of tessellated, named parts.

    Args:
        path: Path to a ``.step``, ``.stp``, ``.iges``, or ``.igs`` file.

    Returns:
        The file's geometry and metadata, in millimeters and Z-up.

    Raises:
        ValueError: If the file cannot be read or holds no geometry.
    """
    root = _import_shape(path)
    if root is None or root.is_empty:
        raise ValueError(f"No geometry found in {path}")

    size = root.bounding_box().diagonal
    linear = max(size * LINEAR_DEFLECTION_RATIO, MIN_LINEAR_DEFLECTION)

    parts: list[GeometryPart] = []
    meshes: list[MeshInfo] = []
    used_paths: dict[str, int] = {}

    for trail, shape in _leaves(root):
        mesh = _tessellate(shape, linear)
        if mesh is None:
            continue
        points, faces = mesh

        part_path = "/" + "/".join(trail or (path.stem,))
        # Assemblies often repeat a label (several instances of one bolt), so
        # suffix repeats to keep every part's path unique.
        count = used_paths.get(part_path, 0)
        used_paths[part_path] = count + 1
        if count:
            part_path = f"{part_path}_{count}"
        name = part_path.rsplit("/", 1)[-1]

        normals = normalize(smooth_normals(points, faces))
        material = _material(shape)
        parts.append(
            GeometryPart(
                name=name,
                path=part_path,
                vertices=points,
                faces=faces,
                normals=normals,
                material=material,
            )
        )
        meshes.append(
            MeshInfo(
                name=name,
                path=part_path,
                prim_type="Solid",
                vertex_count=int(points.shape[0]),
                face_count=int(faces.shape[0]),
                bounds_min=tuple(points.min(axis=0).tolist()),
                bounds_max=tuple(points.max(axis=0).tolist()),
                material=material,
            )
        )

    if not parts:
        raise ValueError(f"No renderable geometry found in {path}")

    stacked = np.vstack([p.vertices for p in parts])
    summary = SceneSummary(
        source_path=path,
        format=path.suffix.lower().lstrip("."),
        default_prim=None,
        up_axis="Z",
        meters_per_unit=METERS_PER_UNIT,
        mesh_count=len(meshes),
        total_vertices=sum(m.vertex_count for m in meshes),
        total_faces=sum(m.face_count for m in meshes),
        scene_bounds_min=tuple(stacked.min(axis=0).tolist()),
        scene_bounds_max=tuple(stacked.max(axis=0).tolist()),
        meshes=meshes,
        hierarchy=[f"{m.path} (Solid)" for m in meshes],
    )
    return LoadedScene(summary=summary, parts=parts)
