# geo-describe

Describe and inspect CAD, USD, and mesh geometry with NVIDIA Cosmos. The [notebooks](#notebooks) are the easiest way to set it up and run it.

The Python package is `geo_describe`, and its code lives directly in `src/` (`src/core`, `src/tools`, `src/models`), so you import `geo_describe.core`. The `geo-describe` command runs its CLI.

| Tool | What it does |
|------|--------------|
| `viewer` | Inspect and render geometry from USD, CAD, and mesh files |
| `download` | Get assets: whole Omniverse packs, or one SimReady asset from Hugging Face |
| `analyze` | Have [NVIDIA Cosmos](https://www.nvidia.com/en-us/ai/cosmos/) describe a piece of geometry as a JSON record |

All three work on the same generic geometry model in `core/`, so any supported file format works in every tool.

## Setup

Requires nothing but `bash` and `curl`; the script installs [uv](https://docs.astral.sh/uv/) if it is missing.

```bash
./setup.sh
```

It runs `uv sync --extra local` (which includes `torch` and `transformers` for running Cosmos
on this machine), copies [`.env.example`](.env.example) to `.env` (gitignored), and asks
for tokens. Press Enter to skip any of them:

| Prompt | Needed for | Sets |
|--------|-----------|------|
| build.nvidia.com key | the `analyze explain` CLI against a hosted API (the notebooks do not need it) | `NVIDIA_API_KEY`, `NVIDIA_BASE_URL` (`https://integrate.api.nvidia.com/v1`), and `NVIDIA_MODEL` (`nvidia/cosmos-reason2-8b`) |
| Hugging Face token | downloading the Cosmos model (required: the weights are gated) and faster SimReady downloads | `HF_TOKEN` |

Get a key at [build.nvidia.com](https://build.nvidia.com). A key may only be entitled to some
models, so check that `nvidia/cosmos-reason2-8b` is available to yours. To use a local
[NIM](https://developer.nvidia.com/nim) instead, skip the key and set `NVIDIA_BASE_URL` (for example
`http://127.0.0.1:8000/v1`) and `NVIDIA_MODEL` in `.env`.

**Running Cosmos on your own machine.** The notebooks run Cosmos Reason2 8B locally from Hugging
Face weights (about 16 GB of memory, on an NVIDIA GPU or Apple silicon). `setup.sh` already installed
what it needs. To do it by hand: `uv sync --extra local`.

The weights are gated: accept the license at
[nvidia/Cosmos-Reason2-8B](https://huggingface.co/nvidia/Cosmos-Reason2-8B) and set a valid
`HF_TOKEN` in `.env`. They download once into `assets/models/` (gitignored like all downloads, about 17 GB), and later
runs do not touch the network. The notebooks below take care of this for you.

If `.env` already exists, `setup.sh` leaves it alone.

## Notebooks

Both walk through the same flow: load the geometry, render 8 views, show exactly what is sent to
Cosmos (the prompts, the measured metadata, and the views), then show the resulting JSON record.
Both run Cosmos on your machine (see "Running Cosmos on your own machine" above). A download
section fetches the model once, and the last step shows live progress while it works.

| Notebook | Input |
|----------|-------|
| [`analyze_usd.ipynb`](notebooks/analyze_usd.ipynb) | A SimReady asset, by name or Hugging Face URL (find one in [SimReady Central](https://huggingface.co/spaces/nvidia/simready-central)). It is downloaded for you, and skipped if you already have it. |
| [`analyze_cad.ipynb`](notebooks/analyze_cad.ipynb) | A STEP or IGES file from your computer, chosen with a file dialog. |

```bash
# usd
uv run --extra local python -m jupyterlab notebooks/analyze_usd.ipynb

# cad
uv run --extra local python -m jupyterlab notebooks/analyze_cad.ipynb
```

## Supported formats

- **USD**: `.usd`, `.usda`, `.usdc`, `.usdz` (geometry, materials, textures)
- **Mesh**: `.stl`, `.obj`, `.ply`, `.glb`, `.gltf`, `.off`, `.dae`
- **CAD**: `.step`, `.stp`, `.iges`, `.igs`. The exact surfaces are tessellated with
  OpenCascade (via `build123d`). Each solid becomes one named part from the assembly tree.
  Units are millimeters and the up axis is Z. Colors are kept when the file has them;
  otherwise parts get palette colors.

## Layout

```
notebooks/                  # Jupyter notebooks; they import geo_describe
src/                        # installed and imported as `geo_describe`
├── cli.py                  # root CLI, registers each tool
├── env.py                  # .env loading
├── core/                   # generic geometry; no CLI, no network
│   ├── scene.py            #   LoadedScene, GeometryPart, materials, summary
│   └── loaders/            #   USD, mesh, and CAD (STEP/IGES) readers
├── tools/
│   ├── viewer/             # inspect, render (render.py is the VTK renderer)
│   ├── download/           # pack, simready (asset_packs.py, simready.py)
│   └── analyze/            # explain: prompts, reply parsing, record envelope
└── models/
    ├── base.py             # ImageDescriber: the interface every backend implements
    ├── cosmos_api.py       # Cosmos API client; calls an endpoint, does not download the model
    └── cosmos.py           # local Cosmos Reason2: downloads from Hugging Face and runs it
```

`tools/*` depend on `core/`, never the other way around. `analyze` also uses `viewer`'s
renderer; `download` depends on nothing else.

## License

The code is released under the [MIT License](LICENSE). Assets you download (SimReady packs,
Omniverse content) are not part of this repository and carry their own licenses.
