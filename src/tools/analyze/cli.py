"""CLI for the analyze tool: describe a piece of geometry with Cosmos.

``explain`` loads a file, renders it with the viewer, asks Cosmos to describe the
views, and emits a JSON record. Progress goes to stderr so the record can be piped.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Optional

import typer
from rich.console import Console

from geo_describe.core.loaders import load
from geo_describe.models.cosmos_api import DEFAULT_MAX_TOKENS, CosmosClient, CosmosConfig
from geo_describe.tools.analyze.describe import describe_asset
from geo_describe.tools.viewer.cli import FileArg, report
from geo_describe.tools.viewer.render import default_render_dir, render_multiview

app = typer.Typer(
    help="Analyze 3D geometry with NVIDIA Cosmos.",
    no_args_is_help=True,
)
status = Console(stderr=True)


@app.command("explain")
def explain(
    file: Path = FileArg,
    output: Optional[Path] = typer.Option(None, "--output", "-o", help="Write the JSON record to a file."),
    render_dir: Optional[Path] = typer.Option(None, "--render-dir", help="Where to write views."),
    resolution: int = typer.Option(1024, "--resolution", help="Square render resolution in pixels."),
    materials: bool = typer.Option(
        True, "--materials/--no-materials", help="Use USD/glTF textures instead of flat part colors."
    ),
    model: Optional[str] = typer.Option(None, "--model", help="Override NVIDIA_MODEL from .env."),
    base_url: Optional[str] = typer.Option(
        None,
        "--base-url",
        help="Override NVIDIA_BASE_URL from .env.",
    ),
    max_tokens: int = typer.Option(
        DEFAULT_MAX_TOKENS, "--max-tokens", help="Response token budget."
    ),
    local: bool = typer.Option(
        False,
        "--local",
        help="Run Cosmos Reason2 on this machine from Hugging Face weights, not an API.",
    ),
) -> None:
    """Render the asset and describe it with Cosmos as a JSON record.

    The record holds the asset's identity, how it was produced, the measured size and
    complexity, and a plain-text description and summary written by the model. It is
    printed to stdout unless --output is given. Always re-renders; there is no path
    that reuses existing PNGs. Requires NVIDIA_API_KEY and NVIDIA_BASE_URL in .env
    (or --base-url). There is no default endpoint.
    """
    loaded = load(file)
    report(loaded, status)

    target = render_dir or default_render_dir(file)
    views = render_multiview(
        loaded.parts,
        target,
        up_axis=loaded.summary.up_axis,
        resolution=(resolution, resolution),
        use_materials=materials,
    )
    status.print(f"[dim]Rendered {len(views)} views → {target}[/dim]")

    try:
        if local:
            from geo_describe.models.cosmos import LocalCosmosClient

            # Progress goes to stderr so the JSON record on stdout stays pipeable.
            client = LocalCosmosClient(
                max_tokens=max_tokens,
                log=lambda text: print(text, end="", file=sys.stderr, flush=True),
            )
            status.print(f"[dim]Running {client.model} on this machine...[/dim]")
        else:
            config = CosmosConfig.resolve(model=model, base_url=base_url, max_tokens=max_tokens)
            client = CosmosClient(config)
            status.print(f"[dim]Querying {config.model}...[/dim]")
        record = describe_asset(file, loaded.summary, views, client)
    except ValueError as exc:
        status.print(f"[red]{exc}[/red]")
        raise typer.Exit(1) from exc

    text = json.dumps(record, indent=2, ensure_ascii=False)
    if output:
        output.write_text(text + "\n", encoding="utf-8")
        status.print(f"[green]✓[/green] Record → {output}")
    else:
        typer.echo(text)
