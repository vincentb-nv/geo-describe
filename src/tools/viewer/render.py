"""Render geometry from fixed camera angles using offscreen VTK.

Multiple angles matter because the output feeds a vision model: a single view hides
occluded parts, while orthogonal plus isometric views together make the shape
unambiguous. Rendering is headless, so no display or GPU is required.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from geo_describe.core.scene import GeometryPart

# VTK must be told to render without a window before pyvista initializes it.
os.environ.setdefault("PYVISTA_OFF_SCREEN", "true")

# Fallback colors so untextured parts stay distinguishable from each other.
PART_PALETTE = [
    "#7fb3d5",
    "#e8a87c",
    "#a3d9a5",
    "#c39bd3",
    "#f7dc6f",
    "#85c1e9",
    "#f1948a",
    "#a9dfbf",
    "#d7bde2",
    "#f8c471",
]


@dataclass
class RenderView:
    """One rendered camera angle, named after its direction (e.g. ``iso_front_right``).

    The name can be sent alongside the image so a model knows which direction it is
    looking from.
    """

    name: str
    image_path: Path


def default_render_dir(file: Path) -> Path:
    """Pick a renders directory next to the source file, e.g. ``scene_renders/``."""
    return file.parent / f"{file.stem}_renders"


def _view_specs(up_axis: str):
    """Build the camera directions and up vectors for one stage orientation.

    USD stages are authored either Y-up or Z-up, so "top" and "front" mean
    different world directions per file. Deriving the basis from the stage's up
    axis keeps every view name honest.

    Args:
        up_axis: USD up-axis token, ``"Y"`` or ``"Z"``.

    Returns:
        List of ``(name, direction, up)`` tuples, where ``direction`` points from
        the subject toward the camera. Directions need not be normalized.
    """
    if up_axis.upper() == "Z":
        up = np.array([0.0, 0.0, 1.0])
        front = np.array([0.0, -1.0, 0.0])
        right = np.array([1.0, 0.0, 0.0])
    else:
        up = np.array([0.0, 1.0, 0.0])
        front = np.array([0.0, 0.0, 1.0])
        right = np.array([1.0, 0.0, 0.0])

    return [
        ("front", front, up),
        ("back", -front, up),
        ("right", right, up),
        ("left", -right, up),
        # Looking down/up the up-axis, the up vector must not be parallel to the view.
        ("top", up, front),
        ("bottom", -up, -front),
        ("iso_front_right", front + right + 0.8 * up, up),
        ("iso_front_left", front - right + 0.8 * up, up),
    ]


def _to_polydata(part: GeometryPart):
    """Convert a part into VTK PolyData, attaching UVs and normals when usable.

    VTK expects cells as a flat array where each face is prefixed by its vertex
    count, hence the column of 3s.

    The loader's normals are attached as-is. VTK interpolates point normals across
    each triangle, so supplying them is what makes curved surfaces read as smooth;
    recomputing here would discard the asset's authored smoothing.
    """
    import pyvista as pv

    face_count = part.faces.shape[0]
    cells = np.hstack(
        [np.full((face_count, 1), 3, dtype=np.int64), part.faces.astype(np.int64)]
    ).ravel()
    poly = pv.PolyData(part.vertices.astype(np.float64), cells)

    if part.uvs is not None and len(part.uvs) == poly.n_points:
        # USD and VTK both put the texture origin at the bottom left, so UVs pass
        # through unchanged.
        poly.active_texture_coordinates = np.asarray(part.uvs, dtype=np.float32)

    if part.normals is not None and len(part.normals) == poly.n_points:
        poly.point_data["Normals"] = np.asarray(part.normals, dtype=np.float32)
        poly.point_data.active_normals_name = "Normals"
    else:
        poly.compute_normals(cell_normals=False, inplace=True)

    return poly


def _prepare_texture(texture):
    """Enable filtering so high-resolution textures downsample cleanly."""
    # Source textures are 2K-4K; without mipmaps they alias badly once the asset
    # only covers a few hundred pixels of the frame.
    texture.interpolate = True
    texture.mipmap = True
    return texture


def _load_texture(part: GeometryPart, cache: dict):
    """Get the part's diffuse texture, reading it at most once per render.

    Assets commonly share one texture across several meshes, so results are cached
    by file path or image identity. A texture that fails to read is cached as
    ``None`` so it is not retried.

    Args:
        part: Part whose material supplies the texture.
        cache: Mutable per-render cache, keyed by path or image id.

    Returns:
        A PyVista texture, or ``None`` if the part has none or it failed to load.
    """
    import pyvista as pv

    material = part.material
    if material is None:
        return None

    if material.diffuse_image is not None:
        key = id(material.diffuse_image)
        if key not in cache:
            cache[key] = _prepare_texture(pv.Texture(material.diffuse_image))
        return cache[key]

    if material.diffuse_texture is not None:
        key = str(material.diffuse_texture)
        if key not in cache:
            try:
                cache[key] = _prepare_texture(pv.read_texture(key))
            except Exception:
                cache[key] = None
        return cache[key]

    return None


def render_multiview(
    parts: list,
    output_dir: Path,
    *,
    up_axis: str = "Y",
    resolution: tuple = (1024, 1024),
    zoom: float = 0.85,
    show_axes: bool = True,
    use_materials: bool = True,
) -> list:
    """Render the geometry from 8 fixed camera angles and write them as PNGs.

    All parts are added to one scene, then the camera is moved between shots.
    Each view is reframed to fit the geometry, so the subject fills the frame
    regardless of the asset's real size.

    Args:
        parts: :class:`GeometryPart` values to draw, already in world space.
        output_dir: Directory for the PNGs; created if missing. Files are named
            after their view, e.g. ``front.png``.
        up_axis: USD up-axis token, ``"Y"`` or ``"Z"``, used to orient the cameras.
        resolution: Output ``(width, height)`` in pixels.
        zoom: Framing factor applied after fitting; below 1.0 leaves a margin.
        show_axes: Draw an orientation marker, which helps the model read direction.
        use_materials: Use source textures and colors. When false, parts get
            distinct palette colors instead, which is better for telling
            components apart than for realism.

    Returns:
        One :class:`RenderView` per written image.

    Raises:
        RuntimeError: If no views could be rendered.
    """
    import pyvista as pv

    pv.OFF_SCREEN = True
    output_dir.mkdir(parents=True, exist_ok=True)

    plotter = pv.Plotter(off_screen=True, window_size=list(resolution), lighting="three lights")
    plotter.set_background("#3a3f4b", top="#6b7280")
    texture_cache: dict = {}
    views: list = []

    try:
        for index, part in enumerate(parts):
            if part.faces.size == 0:
                continue

            material = part.material
            style = {
                # Shading comes from the normals on the polydata. Passing
                # smooth_shading here would make PyVista recompute them.
                "ambient": 0.15,
                "diffuse": 0.9,
                "specular": 0.25,
                "specular_power": 20,
            }
            if material is not None:
                if material.roughness is not None:
                    style["specular"] = float(np.clip(1.0 - material.roughness, 0.0, 1.0)) * 0.5
                if material.opacity < 1.0:
                    style["opacity"] = material.opacity

            texture = _load_texture(part, texture_cache) if use_materials else None
            poly = _to_polydata(part)

            if texture is not None and poly.active_texture_coordinates is not None:
                actor = plotter.add_mesh(poly, texture=texture, **style)
            elif use_materials and material is not None and material.diffuse_color:
                actor = plotter.add_mesh(poly, color=material.diffuse_color, **style)
            else:
                actor = plotter.add_mesh(
                    poly, color=PART_PALETTE[index % len(PART_PALETTE)], **style
                )

            # PyVista defaults the property to flat shading, which ignores point
            # normals and makes every triangle visible. Phong interpolates them
            # per pixel, so curvature reads correctly at the mesh's real density.
            actor.prop.interpolation = "Phong"

        if show_axes:
            plotter.add_axes(line_width=3, labels_off=False)

        plotter.enable_anti_aliasing("msaa", multi_samples=8)

        for name, direction, up in _view_specs(up_axis):
            direction = direction / np.linalg.norm(direction)
            center = np.asarray(plotter.center)
            plotter.camera_position = [
                tuple(center + direction * max(plotter.length, 1e-6)),
                tuple(center),
                tuple(up / np.linalg.norm(up)),
            ]
            # Keeps the direction and up vector, but reframes to fit the bounds.
            plotter.reset_camera()
            plotter.camera.zoom(zoom)

            image_path = output_dir / f"{name}.png"
            plotter.screenshot(str(image_path))
            views.append(RenderView(name=name, image_path=image_path))
    finally:
        plotter.close()

    if not views:
        raise RuntimeError(f"Rendered no views for scene with {len(parts)} parts.")

    return views
