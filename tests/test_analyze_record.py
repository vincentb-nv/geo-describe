"""Tests for the analyze record: reply parsing, measurements, and the envelope."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from geo_describe.core.scene import MaterialInfo, MeshInfo, SceneSummary
from geo_describe.tools.analyze.measurements import measured_block
from geo_describe.tools.analyze.record import build_record, file_sha256
from geo_describe.tools.analyze.reply import (
    Description,
    ReplyError,
    parse_reply,
    to_plain_text,
)

PROSE = " ".join(["word"] * 30)


def make_summary(textured: bool = False) -> SceneSummary:
    material = MaterialInfo(name="steel", diffuse_color=(0.5, 0.5, 0.5))
    if textured:
        material.diffuse_texture = Path("steel.png")
    mesh = MeshInfo(
        name="bolt",
        path="/bolt",
        prim_type="Solid",
        vertex_count=10,
        face_count=20,
        bounds_min=(0.0, 0.0, 0.0),
        bounds_max=(42.0, 42.0, 110.0),
        material=material,
    )
    return SceneSummary(
        source_path=Path("/private/dir/bolt.stp"),
        format="stp",
        default_prim=None,
        up_axis="Z",
        meters_per_unit=0.001,
        mesh_count=1,
        total_vertices=10,
        total_faces=20,
        scene_bounds_min=(0.0, 0.0, 0.0),
        scene_bounds_max=(42.0, 42.0, 110.0),
        meshes=[mesh],
    )


def reply(description: str = PROSE, summary: str = "A bolt.") -> str:
    return json.dumps({"description": description, "summary": summary})


class TestToPlainText:
    def test_strips_markdown_and_collapses_lines(self):
        text = "## Overview\n**A bolt** with `threads`.\n- first\n1. second\n[docs](http://x.io)"
        assert to_plain_text(text) == "Overview A bolt with threads. first second docs"

    def test_keeps_identifiers_with_underscores(self):
        assert to_plain_text("see iso_front_left") == "see iso_front_left"


class TestParseReply:
    def test_valid_reply(self):
        assert parse_reply(reply()) == Description(description=PROSE, summary="A bolt.")

    def test_ignores_reasoning_and_code_fences(self):
        raw = f"<think>hmm {{not json}}</think>\n```json\n{reply()}\n```"
        assert parse_reply(raw).summary == "A bolt."

    def test_cleans_markdown_inside_fields(self):
        parsed = parse_reply(reply(description="**" + PROSE + "**\n\n- extra"))
        assert "*" not in parsed.description
        assert "\n" not in parsed.description

    @pytest.mark.parametrize(
        "raw",
        [
            "no json here",
            "{not json}",
            "[1, 2]",
            json.dumps({"summary": "A bolt."}),
            reply(description="too short"),
            reply(description=" ".join(["word"] * 400)),
            reply(summary=""),
            reply(summary="x" * 301),
        ],
    )
    def test_rejects_bad_replies(self, raw):
        with pytest.raises(ReplyError):
            parse_reply(raw)


class TestMeasuredBlock:
    def test_converts_lengths_to_meters(self):
        block = measured_block(make_summary())
        assert block["size_m"] == [0.042, 0.042, 0.11]
        assert block["bounds_max_m"] == [0.042, 0.042, 0.11]
        assert block["meters_per_unit"] == 0.001

    def test_has_textures_follows_materials(self):
        assert measured_block(make_summary(textured=False))["has_textures"] is False
        assert measured_block(make_summary(textured=True))["has_textures"] is True


class TestBuildRecord:
    def test_shape_and_no_local_paths(self, tmp_path):
        source = tmp_path / "bolt.stp"
        source.write_bytes(b"data")

        record = build_record(
            file=source,
            summary=make_summary(),
            description=Description(description=PROSE, summary="A bolt."),
            model="test-model",
            views=["front", "back"],
        )

        assert list(record) == [
            "schema_version",
            "asset",
            "provenance",
            "measured",
            "description",
            "summary",
        ]
        assert record["asset"] == {
            "id": file_sha256(source),
            "name": "bolt",
            "source_file": "bolt.stp",
            "format": "stp",
        }
        assert record["provenance"]["views_used"] == ["front", "back"]
        assert str(tmp_path) not in json.dumps(record)

    def test_same_content_same_id(self, tmp_path):
        first, second = tmp_path / "a.stp", tmp_path / "b.stp"
        first.write_bytes(b"same")
        second.write_bytes(b"same")
        assert file_sha256(first) == file_sha256(second)
