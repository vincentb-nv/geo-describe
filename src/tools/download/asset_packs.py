"""NVIDIA downloadable USD asset packs.

Catalog is hardcoded from
https://docs.omniverse.nvidia.com/usd/latest/usd_content_samples/downloadable_packs.html
The zip URLs are stable CloudFront links published on that page.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional
from urllib.request import Request, urlopen
from zipfile import ZipFile


CATALOG_PAGE = (
    "https://docs.omniverse.nvidia.com/usd/latest/usd_content_samples/downloadable_packs.html"
)
_CDN = "https://d4i3qtqj3r0z5.cloudfront.net"
DEFAULT_DEST = Path("assets")


@dataclass(frozen=True)
class Pack:
    """One zip from the Omniverse downloadable-packs page."""

    name: str
    title: str
    url: str
    size: str
    kind: str
    contents: str
    depends_on: tuple[str, ...] = ()


PACKS: tuple[Pack, ...] = (
    Pack(
        "default-scene-templates",
        "Default Scene Templates",
        f"{_CDN}/Scene_Templates_NVD%4010011.zip",
        "24MB",
        "usd",
        "10 USD template scenes",
    ),
    Pack(
        "commercial",
        "Commercial Assets",
        f"{_CDN}/Commercial_NVD%4010013.zip",
        "5.8GB",
        "usd",
        "82 office furniture assets",
        ("base-materials",),
    ),
    Pack(
        "industrial",
        "Industrial Assets",
        f"{_CDN}/Industrial_NVD%4010012.zip",
        "1.8GB",
        "usd",
        "72 boxes, crates, pallets, shelving",
    ),
    Pack(
        "residential",
        "Residential Assets",
        f"{_CDN}/Residential_NVD%4010012.zip",
        "22.5GB",
        "usd",
        "507 residential interior assets",
    ),
    Pack(
        "warehouse",
        "Warehouse Assets",
        f"{_CDN}/Warehouse_NVD%4010013.zip",
        "18GB",
        "usd",
        "763 warehouse components",
    ),
    Pack(
        "showcase-scenes",
        "Showcase Scenes",
        f"{_CDN}/Showcases_Content_NVD%4010011.zip",
        "2.3GB",
        "usd",
        "2 Omniverse showcase scenes",
        ("sample-scenes",),
    ),
    Pack(
        "simready-warehouse-01",
        "SimReady Warehouse 01",
        f"{_CDN}/SimReady_Warehouse_01_NVD%4010010.zip",
        "13.9GB",
        "usd",
        "139 SimReady stands, racks, pallets",
    ),
    Pack(
        "simready-warehouse-02",
        "SimReady Warehouse 02",
        f"{_CDN}/SimReady_Warehouse_02_NVD%4010010.zip",
        "20.5GB",
        "usd",
        "178 SimReady pallets, racks, ramps",
    ),
    Pack(
        "simready-furniture-misc",
        "SimReady Furniture & Misc",
        f"{_CDN}/SimReady_Furniture_Misc_01_NVD%4010010.zip",
        "9.4GB",
        "usd",
        "202 SimReady furniture, kitchen, food",
    ),
    Pack(
        "simready-containers-01",
        "SimReady Containers & Shipping 01",
        f"{_CDN}/SimReady_Containers_Shipping_01_NVD%4010010.zip",
        "21.4GB",
        "usd",
        "316 SimReady bins, boxes, totes",
    ),
    Pack(
        "simready-containers-02",
        "SimReady Containers & Shipping 02",
        f"{_CDN}/SimReady_Containers_Shipping_02_NVD%4010010.zip",
        "20.6GB",
        "usd",
        "194 SimReady crates, drums, IBC tanks",
    ),
    Pack(
        "sample-scenes",
        "Sample Scenes",
        f"{_CDN}/Sample_Scenes_NVD%4010013.zip",
        "26.0GB",
        "usd",
        "441 assets in themed sample scenes",
    ),
    Pack(
        "rigged-characters",
        "Rigged Characters",
        f"{_CDN}/Characters_NVD%4010012.zip",
        "891MB",
        "usd",
        "7 Reallusion rigged characters",
    ),
    Pack(
        "data-center",
        "Data Center Assets",
        f"{_CDN}/Datacenter_NVD%4010012.zip",
        "9.8GB",
        "usd",
        "33 servers, racks, PDUs, cable trays",
    ),
    Pack(
        "base-materials",
        "Base Materials",
        f"{_CDN}/Base_Materials_NVD%4010013.zip",
        "8.2GB",
        "materials",
        "161 MDL materials",
    ),
    Pack(
        "vmaterials-2",
        "vMaterials 2",
        f"{_CDN}/vMaterials_2_4_0_NVD%40020240.zip",
        "5.5GB",
        "materials",
        "1,854 photoreal MDL materials",
    ),
    Pack(
        "automotive-materials",
        "Automotive Materials",
        f"{_CDN}/Automotive_Materials_NVD%4010011.zip",
        "21GB",
        "materials",
        "158 automotive MDL materials",
    ),
    Pack(
        "environments-skies",
        "Environments Skies",
        f"{_CDN}/Environments_NVD%4010012.zip",
        "8.9GB",
        "environment",
        "32 HDR skydomes",
    ),
    Pack(
        "environment-templates",
        "Environment Templates",
        f"{_CDN}/Environments_Templates_NVD%4010010.zip",
        "16.0GB",
        "environment",
        "10 curated automotive skydomes",
    ),
    Pack(
        "animgraph",
        "AnimGraph Samples",
        f"{_CDN}/AnimGraph_NVD%4010010.zip",
        "1.6GB",
        "workflow",
        "Animation Graph sample scenes",
    ),
    Pack(
        "automotive-configurator",
        "Automotive Configurator",
        f"{_CDN}/Configurator_Content_NVD%4010010.zip",
        "2.0GB",
        "workflow",
        "USD configurator with ActionGraph",
    ),
    Pack(
        "particle-systems",
        "Particle Systems",
        f"{_CDN}/Particles_NVD%4010010.zip",
        "159MB",
        "workflow",
        "Fire, smoke, explosion particle presets",
    ),
    Pack(
        "extensions-samples",
        "Extensions Samples",
        f"{_CDN}/Extensions_Samples_NVD%4010010.zip",
        "900MB",
        "workflow",
        "Paint, Flow, Warp, ActionGraph samples",
    ),
    Pack(
        "physics-demos",
        "Physics Demo Scenes",
        f"{_CDN}/Physics_Scenes_NVD%4010010.zip",
        "5.5GB",
        "workflow",
        "PhysX rigid body and particle demos",
    ),
    Pack(
        "xr-samples",
        "XR Samples",
        f"{_CDN}/XR_Content_NVD%4010010.zip",
        "5.3GB",
        "workflow",
        "82 indoor/outdoor XR environments",
    ),
    Pack(
        "core-demos",
        "Core Demo Samples",
        f"{_CDN}/Core_Demos_NVD%4010010.zip",
        "8.9GB",
        "workflow",
        "Manufacturing and physics showcase scenes",
    ),
    Pack(
        "usd-explorer",
        "USD Explorer Sample",
        f"{_CDN}/USD_Explorer_Sample_NVD%4010011.zip",
        "508MB",
        "workflow",
        "Factory model for CAD aggregation",
    ),
    Pack(
        "defect-detection",
        "Defect Detection Demo",
        f"{_CDN}/DefectDet_DemoPack_NVDA%401.0.1.zip",
        "325MB",
        "workflow",
        "CAD panel, workshop scene, defect textures",
    ),
    Pack(
        "architectural-brownstone",
        "Architectural Brownstone",
        f"{_CDN}/AECDemo_NVD%4010012.zip",
        "2.0GB",
        "workflow",
        "97 models of an NYC brownstone",
    ),
    Pack(
        "city-demo",
        "City Demo",
        f"{_CDN}/AECO_CityDemoPack_NVD%4010011.zip",
        "193MB",
        "workflow",
        "CityEngine city with buildings and streets",
    ),
    Pack(
        "city-massing",
        "City Massing Demo",
        f"{_CDN}/AECO_CityMassingDemoPack_NVD%4010011.zip",
        "193MB",
        "workflow",
        "White-model city massing study",
    ),
    Pack(
        "city-tower",
        "City Tower Demo",
        f"{_CDN}/AECO_CityTowerDemoPack_NVD%4010011.zip",
        "2.8GB",
        "workflow",
        "Tower in city context for exterior views",
    ),
    Pack(
        "restaurant-demo",
        "Restaurant Demo",
        f"{_CDN}/AECO_RestaurantDemoPack_NVD%4010012.zip",
        "3.9GB",
        "workflow",
        "Collaborative restaurant USD assemblies",
    ),
    Pack(
        "tower-demo",
        "Tower Demo",
        f"{_CDN}/AECO_TowerDemoPack_NVD%4010012.zip",
        "8.3GB",
        "workflow",
        "Full-fidelity mixed-DCC tower",
    ),
    Pack(
        "aec-xr",
        "AEC XR",
        f"{_CDN}/AEC_XR_NVD%40100.1.2.zip",
        "13MB",
        "workflow",
        "SketchUp/Rhino source for Modern House XR",
    ),
)

PACKS_BY_NAME = {pack.name: pack for pack in PACKS}


def get_pack(name: str) -> Pack:
    """Look up a pack by its kebab-case name.

    Raises:
        KeyError: If ``name`` is not in the catalog.
    """
    pack = PACKS_BY_NAME.get(name)
    if pack is None:
        known = ", ".join(PACKS_BY_NAME)
        raise KeyError(f"Unknown pack {name!r}. Known packs: {known}")
    return pack


def download_pack(
    pack: Pack,
    dest_dir: Path,
    *,
    keep_zip: bool = False,
    force: bool = False,
    progress=None,
) -> Path:
    """Download ``pack`` into ``dest_dir / pack.name`` and unzip it.

    Args:
        pack: Catalog entry to fetch.
        dest_dir: Parent directory for extracted packs. Created if missing.
        keep_zip: Leave the zip next to the extract folder after unpacking.
        force: Re-download even if the extract folder already exists.
        progress: Optional ``(downloaded_bytes, total_bytes_or_none)`` callback.

    Returns:
        Path to the extracted pack directory.
    """
    extract_dir = dest_dir / pack.name
    if extract_dir.exists() and any(extract_dir.iterdir()) and not force:
        return extract_dir

    dest_dir.mkdir(parents=True, exist_ok=True)
    zip_path = dest_dir / f"{pack.name}.zip"
    if force and extract_dir.exists():
        _rmtree(extract_dir)

    _fetch(pack.url, zip_path, progress=progress)
    extract_dir.mkdir(parents=True, exist_ok=True)
    _unzip(zip_path, extract_dir)
    if not keep_zip:
        zip_path.unlink(missing_ok=True)
    return extract_dir


def _fetch(url: str, dest: Path, progress=None) -> None:
    """Stream ``url`` to ``dest``, reporting byte progress when known."""
    request = Request(url, headers={"User-Agent": "geo-describe"})
    with urlopen(request) as response:
        total: Optional[int] = None
        length = response.headers.get("Content-Length")
        if length and length.isdigit():
            total = int(length)
        downloaded = 0
        with dest.open("wb") as handle:
            while True:
                chunk = response.read(1024 * 1024)
                if not chunk:
                    break
                handle.write(chunk)
                downloaded += len(chunk)
                if progress is not None:
                    progress(downloaded, total)


def _unzip(zip_path: Path, extract_dir: Path) -> None:
    """Extract ``zip_path`` into ``extract_dir``, refusing path-escape entries."""
    root = extract_dir.resolve()
    with ZipFile(zip_path) as archive:
        for info in archive.infolist():
            target = (extract_dir / info.filename).resolve()
            if root != target and root not in target.parents:
                raise ValueError(f"Refusing zip entry that escapes {extract_dir}: {info.filename}")
        archive.extractall(extract_dir)


def _rmtree(path: Path) -> None:
    """Delete a directory tree. Local helper so the downloader stays stdlib-only."""
    if path.is_file() or path.is_symlink():
        path.unlink()
        return
    for child in path.iterdir():
        _rmtree(child)
    path.rmdir()
