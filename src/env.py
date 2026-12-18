"""Load a local ``.env`` into the process environment."""

from __future__ import annotations

import os
from pathlib import Path


def load_dotenv() -> None:
    """Load the nearest ``.env`` without overwriting variables already set.

    Walks from the current working directory toward the filesystem root, so the
    file is found even when a command or notebook runs from a subdirectory. Only
    the first ``.env`` found is read. A missing file is not an error.
    """
    for directory in (Path.cwd(), *Path.cwd().parents):
        path = directory / ".env"
        if not path.is_file():
            continue
        for raw in path.read_text(encoding="utf-8").splitlines():
            line = raw.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            if line.startswith("export "):
                line = line[len("export ") :].lstrip()
            key, _, value = line.partition("=")
            key = key.strip()
            value = value.strip()
            if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
                value = value[1:-1]
            # An empty value (e.g. an unfilled HF_TOKEN=) must not shadow a real
            # variable set later, and is not worth exporting.
            if key and value and key not in os.environ:
                os.environ[key] = value
        return
