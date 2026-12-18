"""CLI for the download tool: get geometry onto disk.

``pack`` fetches a whole Omniverse USD pack (large). ``simready`` fetches one asset
from the SimReady dataset on Hugging Face (small).
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import typer
from rich.console import Console
from rich.table import Table

from geo_describe.tools.download import simready as simready_source
from geo_describe.tools.download.asset_packs import (
    CATALOG_PAGE,
    DEFAULT_DEST,
    PACKS,
    download_pack,
    get_pack,
)

app = typer.Typer(
    help="Download USD assets: whole Omniverse packs, or single SimReady assets.",
    no_args_is_help=True,
)
console = Console()


@app.command("pack")
def pack(
    name: Optional[str] = typer.Argument(
        None, help="Pack name, e.g. industrial. Omit to list the catalog."
    ),
    output_dir: Path = typer.Option(
        DEFAULT_DEST, "--output-dir", "-o", help="Where to extract the pack."
    ),
    keep_zip: bool = typer.Option(False, "--keep-zip", help="Keep the zip after extracting."),
    force: bool = typer.Option(False, "--force", help="Re-download even if the pack is already there."),
) -> None:
    """Download a whole Omniverse USD asset pack, or list the catalog.

    Packs come from the public Omniverse downloadable-packs page and are large
    (1.8 GB to 26 GB). Names are hardcoded; ``pack`` with no argument prints them.
    Extracted files land under ``assets/`` (gitignored) unless ``-o`` says otherwise.
    """
    if name is None:
        table = Table(show_header=True, header_style="bold")
        table.add_column("Name")
        table.add_column("Kind")
        table.add_column("Size", justify="right")
        table.add_column("Contents")
        table.add_column("Needs")
        for item in PACKS:
            table.add_row(
                item.name,
                item.kind,
                item.size,
                item.contents,
                ", ".join(item.depends_on) or "-",
            )
        console.print(table)
        console.print(f"[dim]Source: {CATALOG_PAGE}[/dim]")
        return

    try:
        item = get_pack(name)
    except KeyError as exc:
        console.print(f"[red]{exc}[/red]")
        raise typer.Exit(1) from exc

    extract_dir = output_dir / item.name
    if extract_dir.exists() and any(extract_dir.iterdir()) and not force:
        console.print(f"[dim]Already present → {extract_dir} (pass --force to replace)[/dim]")
        return

    if item.depends_on:
        console.print(f"[yellow]This pack also needs:[/yellow] {', '.join(item.depends_on)}")

    from rich.progress import (
        BarColumn,
        DownloadColumn,
        Progress,
        TimeRemainingColumn,
        TransferSpeedColumn,
    )

    with Progress(
        "{task.description}",
        BarColumn(),
        DownloadColumn(),
        TransferSpeedColumn(),
        TimeRemainingColumn(),
        console=console,
    ) as progress:
        task = progress.add_task(f"Downloading {item.name} ({item.size})", total=None)

        def on_progress(downloaded: int, total) -> None:
            if total and progress.tasks[task].total != total:
                progress.update(task, total=total)
            progress.update(task, completed=downloaded)

        path = download_pack(
            item, output_dir, keep_zip=keep_zip, force=force, progress=on_progress
        )

    console.print(f"[green]✓[/green] {item.title} → {path}")


@app.command("simready")
def simready(
    asset: Optional[str] = typer.Argument(
        None,
        help="Asset name (tool_hammer_a01) or a Hugging Face URL to a file in it. "
        "Omit to list asset names.",
    ),
    output_dir: Path = typer.Option(
        simready_source.DEFAULT_DEST, "--output-dir", "-o", help="Where to put the asset folder."
    ),
    search: Optional[str] = typer.Option(
        None, "--search", "-s", help="When listing, only show names containing these words."
    ),
) -> None:
    """Download one SimReady asset from Hugging Face, or list asset names.

    Fetches only that asset's folder (USD layers and textures), a few tens of MB,
    and prints the USD file to open. ``HF_TOKEN`` in ``.env`` is optional but avoids
    rate limits.
    """
    if asset is None:
        names = simready_source.search_assets(search) if search else simready_source.list_assets()
        console.print("\n".join(names))
        console.print(f"[dim]{len(names)} assets[/dim]")
        return

    try:
        root = simready_source.download_asset(asset, output_dir)
    except ValueError as exc:
        console.print(f"[red]{exc}[/red]")
        raise typer.Exit(1) from exc

    console.print(f"[green]✓[/green] {root}")
