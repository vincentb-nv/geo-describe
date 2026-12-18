"""Root CLI that registers each tool as a subcommand."""

from __future__ import annotations

import typer
from rich.console import Console

from geo_describe import __version__
from geo_describe.tools.analyze.cli import app as analyze_app
from geo_describe.tools.download.cli import app as download_app
from geo_describe.tools.viewer.cli import app as viewer_app

app = typer.Typer(
    name="geo-describe",
    help="A toolbox for physical AI workflows.",
    add_completion=False,
    no_args_is_help=True,
)
console = Console()

app.add_typer(viewer_app, name="viewer", help="Inspect and render 3D geometry.")
app.add_typer(download_app, name="download", help="Download USD assets.")
app.add_typer(analyze_app, name="analyze", help="Analyze 3D geometry with Cosmos.")


@app.callback()
def main(
    version: bool = typer.Option(False, "--version", help="Show version and exit."),
) -> None:
    """Handle options that apply across every tool."""
    if version:
        console.print(f"geo-describe {__version__}")
        raise typer.Exit()


if __name__ == "__main__":
    app()
