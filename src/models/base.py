"""The interface every model backend implements, so tools do not care which one runs."""

from __future__ import annotations

from typing import Optional, Protocol

DEFAULT_MAX_TOKENS = 4096


class ImageDescriber(Protocol):
    """Something that answers a text prompt about a set of labeled images."""

    model: str

    def describe_images(
        self,
        system_prompt: str,
        prompt: str,
        images: list,
        labels: Optional[list] = None,
    ) -> str:
        """Send labeled images plus a text prompt and return the model's reply."""
        ...
