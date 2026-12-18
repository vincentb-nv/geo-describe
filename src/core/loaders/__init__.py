"""Format detection and dispatch for the geometry loaders."""

from pathlib import Path

from geo_describe.core.loaders.mesh import load_mesh
from geo_describe.core.loaders.usd import load_usd
from geo_describe.core.scene import LoadedScene

USD_EXTENSIONS = {".usd", ".usda", ".usdc", ".usdz"}
MESH_EXTENSIONS = {".stl", ".obj", ".ply", ".glb", ".gltf", ".off", ".dae"}
CAD_EXTENSIONS = {".step", ".stp", ".iges", ".igs"}

SUPPORTED_EXTENSIONS = USD_EXTENSIONS | MESH_EXTENSIONS | CAD_EXTENSIONS


def detect_format(path: Path) -> str:
    """Classify a file by extension as ``"usd"``, ``"mesh"``, or ``"cad"``.

    Raises:
        ValueError: If the extension is not recognized.
    """
    suffix = path.suffix.lower()
    if suffix in USD_EXTENSIONS:
        return "usd"
    if suffix in MESH_EXTENSIONS:
        return "mesh"
    if suffix in CAD_EXTENSIONS:
        return "cad"
    raise ValueError(
        f"Unsupported file format '{suffix}'. "
        f"Supported: {', '.join(sorted(SUPPORTED_EXTENSIONS))}"
    )


def load(path: Path) -> LoadedScene:
    """Load geometry, materials, and metadata from a USD, mesh, or CAD file.

    Args:
        path: File to load; the format is inferred from its extension.

    Returns:
        The file's geometry and metadata.

    Raises:
        ValueError: If the format is unrecognized, unsupported, or the file holds
            no usable geometry.
    """
    fmt = detect_format(path)
    if fmt == "usd":
        return load_usd(path)
    if fmt == "mesh":
        return load_mesh(path)
    # Imported lazily: OpenCascade is large and only CAD files need it.
    from geo_describe.core.loaders.cad import load_cad

    return load_cad(path)
