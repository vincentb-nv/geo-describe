"""The output record: a stable JSON envelope around the model's description.

``measured`` is computed from the loaded scene and ``description``/``summary`` come
from the model; the rest identifies the asset and how the record was produced.
"""

from __future__ import annotations

import hashlib
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from geo_describe.core.scene import SceneSummary
from geo_describe.tools.analyze.measurements import measured_block
from geo_describe.tools.analyze.prompts import PROMPT_VERSION
from geo_describe.tools.analyze.reply import Description

SCHEMA_VERSION = "1.0"

_HASH_CHUNK = 1 << 20


def file_sha256(path: Path) -> str:
    """Content hash of a file as ``sha256:<hex>``, so the same file always gets the same id."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(_HASH_CHUNK):
            digest.update(chunk)
    return f"sha256:{digest.hexdigest()}"


def build_record(
    *,
    file: Path,
    summary: SceneSummary,
    description: Description,
    model: str,
    views: list[str],
) -> dict[str, Any]:
    """Assemble the record for one analyzed asset.

    Args:
        file: The source file; only its name is stored, never its directory.
        summary: Metadata for the loaded scene.
        description: The validated model output.
        model: Name of the model that produced the description.
        views: Names of the rendered views the model was shown.
    """
    return {
        "schema_version": SCHEMA_VERSION,
        "asset": {
            "id": file_sha256(file),
            "name": file.stem,
            "source_file": file.name,
            "format": summary.format,
        },
        "provenance": {
            "model": model,
            "prompt_version": PROMPT_VERSION,
            "views_used": views,
            "analyzed_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        },
        "measured": measured_block(summary),
        "description": description.description,
        "summary": description.summary,
    }
