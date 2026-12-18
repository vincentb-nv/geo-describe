"""The local Cosmos download is skipped when the weights are already on disk."""

import json

import pytest

from geo_describe.models import cosmos


def _make_weights(folder, shards):
    folder.mkdir(parents=True)
    (folder / "config.json").write_text("{}")
    weight_map = {f"layer{i}": name for i, name in enumerate(shards)}
    (folder / "model.safetensors.index.json").write_text(json.dumps({"weight_map": weight_map}))


def test_incomplete_folder_is_not_complete(tmp_path):
    folder = tmp_path / "Cosmos-Reason2-8B"
    _make_weights(folder, ["a.safetensors", "b.safetensors"])
    (folder / "a.safetensors").write_bytes(b"x")  # b is missing
    assert not cosmos._is_complete(folder)


def test_missing_folder_is_not_complete(tmp_path):
    assert not cosmos._is_complete(tmp_path / "nothing-here")


def test_complete_folder_is_returned_without_downloading(tmp_path, monkeypatch):
    folder = tmp_path / "Cosmos-Reason2-8B"
    _make_weights(folder, ["a.safetensors", "b.safetensors"])
    for name in ("a.safetensors", "b.safetensors"):
        (folder / name).write_bytes(b"x")

    # Any attempt to reach Hugging Face would raise.
    import huggingface_hub

    def fail(*args, **kwargs):
        raise AssertionError("download() must not call Hugging Face for a complete folder")

    monkeypatch.setattr(huggingface_hub, "snapshot_download", fail)
    assert cosmos.download(dest=tmp_path) == folder


def test_download_error_names_the_fix(tmp_path, monkeypatch):
    import httpx
    import huggingface_hub
    from huggingface_hub.errors import GatedRepoError

    response = httpx.Response(401, request=httpx.Request("GET", "https://huggingface.co"))

    def refuse(*args, **kwargs):
        raise GatedRepoError("401 gated", response=response)

    monkeypatch.setattr(huggingface_hub, "snapshot_download", refuse)
    with pytest.raises(ValueError, match="HF_TOKEN"):
        cosmos.download(dest=tmp_path)
