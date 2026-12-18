"""API client for NVIDIA Cosmos, a vision-language model family for physical AI.

This only calls a Cosmos endpoint that is already running. It does not download
or run the model weights itself.

Cosmos is served over an OpenAI-compatible chat endpoint, either by NVIDIA's hosted
API (``integrate.api.nvidia.com``) or by a local NIM container. Both the API key and
the model IDs are specific to the host, so ``NVIDIA_BASE_URL`` has no default and is
always read from the environment.

This module is deliberately domain-agnostic: callers supply their own prompts, so
any tool in the toolbox can reuse it.
"""

from __future__ import annotations

import base64
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from geo_describe.env import load_dotenv
from geo_describe.models.base import DEFAULT_MAX_TOKENS

DEFAULT_MODEL = "nvidia/cosmos-reason2-8b"


def _is_local(base_url: str) -> bool:
    """Whether a base URL points at a locally running NIM, which needs no API key."""
    return base_url.startswith(("http://127.0.0.1", "http://localhost"))


@dataclass
class CosmosConfig:
    """Connection settings for a Cosmos endpoint."""

    model: str
    base_url: str
    api_key: str
    max_tokens: int = DEFAULT_MAX_TOKENS
    temperature: float = 0.2

    @classmethod
    def resolve(
        cls,
        model: Optional[str] = None,
        base_url: Optional[str] = None,
        api_key: Optional[str] = None,
        max_tokens: int = DEFAULT_MAX_TOKENS,
    ) -> "CosmosConfig":
        """Build a config from explicit arguments, falling back to the environment.

        Precedence is argument, then environment variable. There is no default
        base URL; set ``NVIDIA_BASE_URL`` in ``.env``. Local endpoints get a
        placeholder key, since a self-hosted NIM does not authenticate.

        Args:
            model: Model name; else ``NVIDIA_MODEL``, else ``DEFAULT_MODEL``.
            base_url: API base URL; else ``NVIDIA_BASE_URL``.
            api_key: API key; else ``NVIDIA_API_KEY``.
            max_tokens: Response token budget.

        Raises:
            ValueError: If no base URL is set, or a hosted endpoint has no API key.
        """
        load_dotenv()
        resolved_base_url = (base_url or os.environ.get("NVIDIA_BASE_URL") or "").strip()
        resolved_model = model or os.environ.get("NVIDIA_MODEL") or DEFAULT_MODEL
        resolved_key = api_key or os.environ.get("NVIDIA_API_KEY")

        if not resolved_base_url:
            raise ValueError(
                "NVIDIA_BASE_URL is required (or pass --base-url). "
                "Set it in .env to https://integrate.api.nvidia.com/v1 "
                "(key from build.nvidia.com) "
                "or a local NIM such as http://127.0.0.1:8000/v1."
            )

        if _is_local(resolved_base_url):
            resolved_key = resolved_key or "not-used"
        elif not resolved_key:
            raise ValueError(
                "NVIDIA_API_KEY is required for hosted endpoints. "
                "Get a key at https://build.nvidia.com."
            )

        return cls(
            model=resolved_model,
            base_url=resolved_base_url,
            api_key=resolved_key,
            max_tokens=max_tokens,
        )


def _encode_image(path: Path) -> dict:
    """Read an image into an inline base64 data URI message part.

    Embedding the bytes avoids needing the images to be reachable by URL, which
    matters for a local NIM that cannot see the host filesystem.
    """
    data = base64.b64encode(path.read_bytes()).decode("ascii")
    mime = "jpeg" if path.suffix.lower() in {".jpg", ".jpeg"} else "png"
    return {"type": "image_url", "image_url": {"url": f"data:image/{mime};base64,{data}"}}


class CosmosClient:
    """Thin wrapper over the OpenAI-compatible Cosmos chat endpoint."""

    def __init__(self, config: CosmosConfig) -> None:
        """Open a client against the endpoint described by ``config``."""
        # Imported lazily: openai is slow to import and only `explain` needs it.
        from openai import OpenAI

        self.config = config
        self.model = config.model
        self._client = OpenAI(base_url=config.base_url, api_key=config.api_key)

    def describe_images(
        self,
        system_prompt: str,
        prompt: str,
        images: list,
        labels: Optional[list] = None,
    ) -> str:
        """Send labeled images plus a text prompt and return the model's reply.

        Each label is sent as a text part immediately before its image, so the
        model can tell the images apart instead of seeing an unordered batch.

        Args:
            system_prompt: System message establishing the model's role.
            prompt: User text, sent ahead of the images.
            images: Image file paths, embedded inline as base64.
            labels: Optional label per image, positionally matched to ``images``.

        Returns:
            The model's reply, empty if it returned no content.
        """
        content: list = [{"type": "text", "text": prompt}]
        for index, image_path in enumerate(images):
            if labels:
                content.append({"type": "text", "text": f"View: {labels[index]}"})
            content.append(_encode_image(image_path))

        from openai import AuthenticationError, NotFoundError, PermissionDeniedError

        try:
            response = self._client.chat.completions.create(
                model=self.config.model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": content},
                ],
                max_tokens=self.config.max_tokens,
                temperature=self.config.temperature,
            )
        # Keys and model IDs are both host-specific, so name the host that rejected
        # the call rather than letting a bare 401/403/404 surface.
        except AuthenticationError as exc:
            raise ValueError(
                f"Authentication failed for {self.config.base_url}. NVIDIA_API_KEY "
                "must be a key for that host: a build.nvidia.com key for "
                "integrate.api.nvidia.com."
            ) from exc
        # 404 when the model does not exist, 403 when the key is not entitled to it.
        except (NotFoundError, PermissionDeniedError) as exc:
            raise ValueError(
                f"{self.config.model} is not reachable on {self.config.base_url}. "
                "Model IDs differ per host, and a key may be scoped to a subset. "
                'List what yours can reach with: curl -H "Authorization: Bearer '
                f'$NVIDIA_API_KEY" {self.config.base_url}/models '
                "Or run the model on this machine with --local."
            ) from exc

        if not response.choices:
            raise ValueError(f"{self.config.model} returned no choices.")
        return response.choices[0].message.content or ""
