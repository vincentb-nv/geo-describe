"""Cosmos prompts for the geometry tool.

Cosmos never sees the source file. It gets these prompts, the measured metadata as
JSON, and the rendered images, so the metadata grounds its answer in real sizes and
part names rather than appearance alone. It returns only the two text fields of the
output record; everything measurable is filled in by code.
"""

from __future__ import annotations

import json

from geo_describe.core.scene import SceneSummary
from geo_describe.tools.analyze.measurements import measured_block, part_blocks

PROMPT_VERSION = "explain-v1"

# Parts listed in the prompt; large assemblies are cut off to keep it short.
MAX_PROMPT_PARTS = 40

SYSTEM_PROMPT = """You are a 3D geometry analyst for physical AI workflows.
You receive multi-angle renders of a 3D asset together with its measured metadata.
Reply with a single JSON object and nothing else. Its values are plain text: no markdown, \
no headings, no bullets, no numbering, no bold, no backticks, no line breaks."""

USER_PROMPT = """Describe this 3D asset from the camera angles provided.

Measured metadata (all lengths in meters, up axis {up_axis}):
{metadata}

Reply with a JSON object with exactly these two keys:

"description": one paragraph of plain prose, 80 to 200 words. It must make sense on its own, \
so never mention the images, the views, or the metadata. Cover, in this order: what the object \
is and what it is used for; its key parts and how they fit together; its shape and orientation; \
its real-world size stated in words (for example "about 11 cm long"); and anything notable for \
robotics, simulation, or manipulation. If something is ambiguous, say what the views support.

"summary": one plain sentence under 200 characters that names the object, its main material \
or finish, and its size.
"""

RETRY_NOTE = """

Your previous reply was rejected: {error}
Reply again with only the JSON object."""


def build_user_prompt(summary: SceneSummary) -> str:
    """Fill :data:`USER_PROMPT` with the scene's measured metadata."""
    parts = part_blocks(summary, MAX_PROMPT_PARTS)
    metadata = {
        "measured": measured_block(summary),
        "parts": parts,
        "parts_not_listed": summary.mesh_count - len(parts),
    }
    return USER_PROMPT.format(
        up_axis=summary.up_axis,
        metadata=json.dumps(metadata, indent=2),
    )
