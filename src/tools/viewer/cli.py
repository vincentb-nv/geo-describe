"""CLI for the viewer tool: look at geometry without leaving the terminal.

``inspect`` prints what a file contains; ``render`` writes images of it.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

import typer
from rich.console import Console
from rich.table import Table

from geo_describe.core.loaders import load
from geo_describe.core.scene import LoadedScene
from geo_describe.tools.viewer.render import default_render_dir, render_multiview

app = typer.Typer(
    help="Inspect and render 3D geometry from USD, CAD, and mesh files.",
    no_args_is_help=True,
)
console = Console()

FileArg = typer.Argument(..., exists=True, dir_okay=False, help="USD, CAD, or mesh file.")


def report(loaded: LoadedScene, out: Console = console) -> None:
    """Print a one-line summary of mesh counts, texturing, size, and orientation."""
    summary = loaded.summary
    textured = sum(1 for p in loaded.parts if p.material and p.material.has_texture)
    size = " x ".join(f"{v:.3f}" for v in summary.size)
    out.print(
        f"[dim]{summary.mesh_count} mesh(es) · {summary.total_faces:,} faces · "
        f"{textured} textured · {size} ({summary.meters_per_unit:g} m/unit, {summary.up_axis}-up)[/dim]"
    )


@app.command("inspect")
def inspect(
    file: Path = FileArg,
    as_json: bool = typer.Option(False, "--json", help="Print full metadata as JSON."),
) -> None:
    """Print geometry and material metadata without rendering.

    Useful for checking that materials and textures resolved before spending time
    on a render. The table lists each mesh with its face count, bound material, and
    diffuse texture; a dash means none was found.
    """
    loaded = load(file)

    if as_json:
        console.print_json(json.dumps(loaded.summary.to_dict(), indent=2))
        return

    report(loaded)
    table = Table(show_header=True, header_style="bold")
    table.add_column("Mesh")
    table.add_column("Faces", justify="right")
    table.add_column("Material")
    table.add_column("Texture")
    for mesh in loaded.summary.meshes:
        material = mesh.material
        table.add_row(
            mesh.name,
            f"{mesh.face_count:,}",
            (material.name if material else "-") or "-",
            (material.diffuse_texture.name if material and material.diffuse_texture else "-"),
        )
    console.print(table)


@app.command("render")
def render(
    file: Path = FileArg,
    output_dir: Optional[Path] = typer.Option(None, "--output-dir", "-o", help="Where to write views."),
    resolution: int = typer.Option(1024, "--resolution", help="Square render resolution in pixels."),
    materials: bool = typer.Option(
        True, "--materials/--no-materials", help="Use USD/glTF textures instead of flat part colors."
    ),
) -> None:
    """Render the asset from multiple camera angles.

    Writes eight PNGs: the six orthogonal views plus two isometric ones, oriented
    to the stage's up axis and named after their direction.
    """
    loaded = load(file)
    report(loaded)

    target = output_dir or default_render_dir(file)
    views = render_multiview(
        loaded.parts,
        target,
        up_axis=loaded.summary.up_axis,
        resolution=(resolution, resolution),
        use_materials=materials,
    )
    console.print(f"[green]✓[/green] {len(views)} views → {target}")
