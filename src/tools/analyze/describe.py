"""Ask Cosmos to describe rendered views and return the finished record."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from geo_describe.core.scene import SceneSummary
from geo_describe.models.base import ImageDescriber
from geo_describe.tools.analyze.prompts import RETRY_NOTE, SYSTEM_PROMPT, build_user_prompt
from geo_describe.tools.analyze.record import build_record
from geo_describe.tools.analyze.reply import Description, ReplyError, parse_reply
from geo_describe.tools.viewer.render import RenderView

MAX_ATTEMPTS = 2


def request_description(
    client: ImageDescriber, summary: SceneSummary, views: list[RenderView]
) -> Description:
    """Query the model until it returns a valid description, up to :data:`MAX_ATTEMPTS`.

    A rejected reply is explained to the model on the next attempt.

    Raises:
        ReplyError: If no attempt produced a usable description.
    """
    prompt = build_user_prompt(summary)
    images = [view.image_path for view in views]
    labels = [view.name for view in views]

    error: ReplyError | None = None
    for _ in range(MAX_ATTEMPTS):
        attempt_prompt = prompt + (RETRY_NOTE.format(error=error) if error else "")
        raw = client.describe_images(
            system_prompt=SYSTEM_PROMPT, prompt=attempt_prompt, images=images, labels=labels
        )
        try:
            return parse_reply(raw)
        except ReplyError as exc:
            error = exc
    raise ReplyError(f"No usable description after {MAX_ATTEMPTS} attempts: {error}") from error


def describe_asset(
    file: Path, summary: SceneSummary, views: list[RenderView], client: ImageDescriber
) -> dict[str, Any]:
    """Describe one rendered asset and return its record."""
    description = request_description(client, summary, views)
    return build_record(
        file=file,
        summary=summary,
        description=description,
        model=client.model,
        views=[view.name for view in views],
    )
