"""Run NVIDIA Cosmos Reason2 on this machine, with weights from Hugging Face.

The alternative to ``cosmos_api``: nothing is sent over the network except the one-time
weight download. ``LocalCosmosClient`` implements the same ``ImageDescriber``
interface as ``CosmosClient``, so it can be passed to ``describe_asset`` in its place.

The weights are gated. Accept the license at
https://huggingface.co/nvidia/Cosmos-Reason2-8B and put a token in ``.env`` as
``HF_TOKEN``. The 8B model needs about 16 GB of memory in bf16, on an NVIDIA GPU
(CUDA) or Apple silicon (MPS). Install the extra first: ``uv sync --extra local``.

The weights are saved once into ``assets/models/`` at the repo root, next to the SimReady
downloads, and ``assets/`` is git-ignored. Later runs
find them there and do not touch the network. They download automatically on first use,
or call ``download()`` ahead of time.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import time
from typing import Callable, Optional

from geo_describe.env import load_dotenv
from geo_describe.models.base import DEFAULT_MAX_TOKENS

MODEL_ID = "nvidia/Cosmos-Reason2-8B"

# Anchored to the repo root, not the working directory, so a notebook run from
# notebooks/ finds the same copy instead of downloading another 17 GB.
WEIGHTS_DIR = Path(__file__).resolve().parents[2] / "assets" / "models"


def _is_complete(path: Path) -> bool:
    """Whether ``path`` already holds the config and every weight shard."""
    index = path / "model.safetensors.index.json"
    if not (path / "config.json").is_file() or not index.is_file():
        return False
    shards = set(json.loads(index.read_text(encoding="utf-8"))["weight_map"].values())
    return all((path / shard).is_file() for shard in shards)


def download(
    model_id: str = MODEL_ID,
    dest: Path = WEIGHTS_DIR,
    log: Optional[Callable[[str], None]] = None,
) -> Path:
    """Save the model under ``dest`` and return its folder.

    A folder that is already complete is returned as is, without any network call.
    Hugging Face draws its own progress bars during a download; ``log`` receives
    the plain-text status lines around it.

    Raises:
        ValueError: If Hugging Face refuses the request, which for this model means a
            missing or invalid ``HF_TOKEN``, or the license has not been accepted.
    """
    target = Path(dest) / model_id.split("/")[-1]
    if _is_complete(target):
        if log:
            log(f"{model_id} is already downloaded: {target}\n")
        return target

    if log:
        log(f"Downloading {model_id} to {target} (about 17 GB, only needed once)...\n")
    load_dotenv()
    from huggingface_hub import snapshot_download
    from huggingface_hub.errors import GatedRepoError, HfHubHTTPError

    try:
        snapshot_download(
            model_id,
            local_dir=target,
            token=os.environ.get("HF_TOKEN") or None,
            ignore_patterns=["*.png"],  # model-card charts, not needed to run
        )
    except (GatedRepoError, HfHubHTTPError) as exc:
        raise ValueError(
            f"Could not download {model_id}: {exc}\n"
            f"Accept the license at https://huggingface.co/{model_id} and set a valid "
            "HF_TOKEN in .env (https://huggingface.co/settings/tokens)."
        ) from exc
    if log:
        log(f"Download complete: {target}\n")
    return target


def _pick_device() -> str:
    import torch

    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def _log_streamer(tokenizer, log: Callable[[str], None]):
    """A streamer that hands each finished chunk of generated text to ``log``."""
    from transformers import TextStreamer

    class LogStreamer(TextStreamer):
        def on_finalized_text(self, text: str, stream_end: bool = False) -> None:
            log(text)

    return LogStreamer(tokenizer, skip_prompt=True, skip_special_tokens=True)


class LocalCosmosClient:
    """Cosmos Reason2 loaded in this process. The model loads on first use."""

    def __init__(
        self,
        model_id: str = MODEL_ID,
        max_tokens: int = DEFAULT_MAX_TOKENS,
        log: Optional[Callable[[str], None]] = None,
    ) -> None:
        """Set up the client; nothing is loaded until the first call.

        Args:
            model_id: Hugging Face repo to run.
            max_tokens: Budget for the model's reply, reasoning included.
            log: Called with progress text: loading steps, then the reply itself as
                it is generated. Pass ``print`` (with ``end=""``) or a stderr writer;
                without it the client is silent.
        """
        self.model = model_id
        self.max_tokens = max_tokens
        self.temperature = 0.2
        self._log = log
        self._model = None
        self._processor = None
        self._device = ""

    def _load(self) -> None:
        if self._model is not None:
            return
        # Imported lazily: torch and transformers are slow to import and only needed here.
        import torch
        from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

        path = download(self.model, log=self._log)
        self._device = _pick_device()
        started = time.monotonic()
        if self._log:
            self._log(f"Loading the model into memory on {self._device}...\n")
        dtype = torch.float32 if self._device == "cpu" else torch.bfloat16
        self._processor = AutoProcessor.from_pretrained(path)
        self._model = Qwen3VLForConditionalGeneration.from_pretrained(path, dtype=dtype)
        self._model.to(self._device).eval()
        if self._log:
            self._log(f"Model ready in {time.monotonic() - started:.0f}s.\n")

    def describe_images(
        self,
        system_prompt: str,
        prompt: str,
        images: list,
        labels: Optional[list] = None,
    ) -> str:
        """Send labeled images plus a text prompt and return the model's reply.

        See ``ImageDescriber.describe_images``.
        """
        import torch
        from PIL import Image

        self._load()

        content: list = [{"type": "text", "text": prompt}]
        for index, image_path in enumerate(images):
            if labels:
                content.append({"type": "text", "text": f"View: {labels[index]}"})
            content.append({"type": "image", "image": Image.open(image_path).convert("RGB")})

        inputs = self._processor.apply_chat_template(
            [
                {"role": "system", "content": [{"type": "text", "text": system_prompt}]},
                {"role": "user", "content": content},
            ],
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
            return_tensors="pt",
        ).to(self._device)

        streamer = None
        if self._log:
            streamer = _log_streamer(self._processor.tokenizer, self._log)
            self._log(
                f"Thinking over {len(images)} images. The reply streams below as it is "
                "generated; the first words can take a little while...\n\n"
            )

        started = time.monotonic()
        with torch.inference_mode():
            output = self._model.generate(
                **inputs,
                max_new_tokens=self.max_tokens,
                do_sample=True,
                temperature=self.temperature,
                streamer=streamer,
            )
        reply_ids = output[:, inputs["input_ids"].shape[1] :]
        if self._log:
            seconds = time.monotonic() - started
            count = reply_ids.shape[1]
            self._log(f"\n\nDone: {count} tokens in {seconds:.0f}s ({count / seconds:.1f} tokens/s).\n")
            if count >= self.max_tokens:
                self._log(
                    f"Stopped at the {self.max_tokens}-token limit before the model finished, "
                    "so the reply may be cut off. Raise max_tokens if this keeps happening.\n"
                )
        return self._processor.batch_decode(reply_ids, skip_special_tokens=True)[0]
