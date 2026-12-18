"""Download single assets from the NVIDIA SimReady dataset on Hugging Face.

The dataset (https://huggingface.co/datasets/nvidia/simready-assets) holds thousands
of assets, one folder each::

    <asset>/simready_usd/<root>.usd       entry point, composes everything below
    <asset>/simready_usd/payloads/        geometry, materials, physics layers
    <asset>/simready_usd/Textures/        texture maps the materials point at

A root ``.usd`` is not self-contained, so fetching only that file leaves it with no
geometry or textures. This module fetches the whole asset folder instead, and
nothing else from the repo.

It lists and downloads file by file rather than using ``snapshot_download`` with
patterns: that call walks the whole repository tree first, which is slow on a repo
this size and gets rate limited without a token.
"""

from __future__ import annotations

import difflib
import re
from functools import lru_cache
from pathlib import Path
from typing import Optional

from geo_describe.env import load_dotenv

REPO_ID = "nvidia/simready-assets"
REPO_TYPE = "dataset"
DEFAULT_DEST = Path("assets") / "simready"

USD_SUFFIXES = {".usd", ".usda", ".usdc", ".usdz"}

# Skipped: thumbnails are previews only, and source_assets duplicates Textures/
# next to MDL files that only Omniverse reads.
_SKIPPED_DIRS = {".thumbs", "source_assets"}

# Written into an asset folder once every file has been downloaded.
_DONE_MARKER = ".download_complete"

_URL = re.compile(
    r"^https?://huggingface\.co/datasets/" + re.escape(REPO_ID) + r"/(?:blob|resolve|tree)/"
    r"(?P<revision>[^/]+)/(?P<path>.+)$"
)


def _api():
    """Build an authenticated Hub client, reading ``HF_TOKEN`` from ``.env`` if set."""
    from huggingface_hub import HfApi

    load_dotenv()
    return HfApi()


@lru_cache(maxsize=1)
def list_assets() -> tuple:
    """Return every asset name in the dataset, sorted."""
    entries = _api().list_repo_tree(REPO_ID, repo_type=REPO_TYPE)
    return tuple(sorted(e.path for e in entries if e.path and not _is_file(e)))


def _is_file(entry) -> bool:
    """Whether a Hub tree entry is a file rather than a folder."""
    return type(entry).__name__ == "RepoFile"


def search_assets(query: str) -> list:
    """Return asset names containing every word in ``query``, ignoring case."""
    words = query.lower().split()
    return [name for name in list_assets() if all(w in name.lower() for w in words)]


def parse_reference(ref: str) -> tuple:
    """Split a reference into ``(asset, revision, root_file)``.

    Accepts a bare asset name (``tool_hammer_a01``) or a Hugging Face URL to any file
    or folder of an asset. A URL's revision is kept so the download is pinned to it;
    ``root_file`` is the file the URL pointed at, relative to the asset, or ``None``.

    Raises:
        ValueError: If ``ref`` is a URL for some other repo.
    """
    ref = ref.strip().strip("/")
    if ref.startswith(("http://", "https://")):
        match = _URL.match(ref)
        if not match:
            raise ValueError(
                f"Expected a URL under https://huggingface.co/datasets/{REPO_ID}/, got {ref}"
            )
        asset, _, rest = match["path"].partition("/")
        return asset, match["revision"], rest or None
    return ref, None, None


def _asset_files(asset: str, revision: Optional[str]) -> dict:
    """Map each file of one asset to its size in bytes, or raise if it does not exist."""
    from huggingface_hub.errors import EntryNotFoundError

    try:
        entries = list(
            _api().list_repo_tree(
                REPO_ID, path_in_repo=asset, recursive=True, repo_type=REPO_TYPE, revision=revision
            )
        )
    except EntryNotFoundError:
        entries = []

    files = {
        e.path: e.size
        for e in entries
        if _is_file(e) and not _SKIPPED_DIRS.intersection(Path(e.path).parts)
    }
    if not files:
        close = difflib.get_close_matches(asset, list_assets(), n=5, cutoff=0.5)
        hint = f" Did you mean: {', '.join(close)}?" if close else ""
        raise ValueError(f"No asset named '{asset}' in {REPO_ID}.{hint}")
    return files


def _find_root(asset_dir: Path, requested: Optional[str]) -> Path:
    """Pick the USD file to load: the one asked for, else the asset's entry point."""
    if requested and Path(requested).suffix.lower() in USD_SUFFIXES:
        candidate = asset_dir / requested
        if candidate.is_file():
            return candidate

    # The entry point sits directly in simready_usd/, unlike the layers in payloads/.
    roots = sorted(
        f
        for f in (asset_dir / "simready_usd").glob("*")
        if f.suffix.lower() in USD_SUFFIXES
    )
    if not roots:
        raise ValueError(f"No USD entry point found in {asset_dir}")
    return roots[0]


def _fetch(asset: str, revision: Optional[str], dest_dir: Path) -> None:
    """Download every file of one asset into ``dest_dir``, with one progress bar."""
    from huggingface_hub import hf_hub_download
    from huggingface_hub.utils import disable_progress_bars, enable_progress_bars
    from tqdm.auto import tqdm

    files = _asset_files(asset, revision)

    # One bar for the whole asset instead of huggingface_hub's bar per file.
    disable_progress_bars()
    try:
        with tqdm(total=sum(files.values()), unit="B", unit_scale=True, desc=asset) as bar:
            for filename, size in files.items():
                hf_hub_download(
                    REPO_ID,
                    filename,
                    repo_type=REPO_TYPE,
                    revision=revision,
                    local_dir=str(dest_dir),
                )
                bar.update(size)
    finally:
        enable_progress_bars()


def download_asset(ref: str, dest_dir: Path = DEFAULT_DEST) -> Path:
    """Download one SimReady asset and return the USD file to load.

    Files land at ``dest_dir/<asset>/...``, keeping the dataset's layout so the USD
    layers still find each other. An asset that was already downloaded completely is
    not fetched again, and needs no network. To refetch it, delete its folder.

    Args:
        ref: Asset name or Hugging Face URL, see :func:`parse_reference`.
        dest_dir: Directory to place the asset folder in.

    Returns:
        Path to the asset's root USD: the file the URL named if there was one,
        otherwise the entry point in ``simready_usd/``.

    Raises:
        ValueError: If the asset does not exist.
    """
    asset, revision, requested = parse_reference(ref)
    asset_dir = Path(dest_dir) / asset
    marker = asset_dir / _DONE_MARKER

    # The marker is written last, so its presence means every file arrived. A URL
    # pins a revision, so the marker has to match it; a bare name accepts any.
    done = marker.is_file() and (revision is None or marker.read_text() == revision)
    if not done:
        _fetch(asset, revision, Path(dest_dir))
        marker.write_text(revision or "")

    return _find_root(asset_dir, requested)
