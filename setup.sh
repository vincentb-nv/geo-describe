#!/usr/bin/env bash
# One-time setup: install uv (if needed), sync the Python environment, and create .env.
# Every key prompt can be skipped by pressing Enter.
set -euo pipefail
cd "$(dirname "$0")"

if [ -f "$HOME/.local/bin/env" ]; then
    # shellcheck disable=SC1091
    source "$HOME/.local/bin/env"
fi

if ! command -v uv >/dev/null 2>&1; then
    echo "uv not found — installing uv..."
    curl -LsSf https://astral.sh/uv/install.sh | sh
    export PATH="$HOME/.local/bin:$PATH"
fi

# The local extra adds torch and transformers, which run Cosmos on this machine. A plain
# `uv sync` would remove them again.
uv sync --extra local

# Set KEY=VALUE in .env, replacing the existing line or appending one. The value is
# passed through the environment so tokens containing | / & or quotes are safe,
# which a sed substitution would not be. Also works on both macOS and Linux.
set_var() {
    local tmp
    tmp=$(mktemp)
    KEY="$1" VALUE="$2" awk '
        index($0, ENVIRON["KEY"] "=") == 1 && !done { print ENVIRON["KEY"] "=" ENVIRON["VALUE"]; done = 1; next }
        { print }
        END { if (!done) print ENVIRON["KEY"] "=" ENVIRON["VALUE"] }
    ' .env > "$tmp"
    cat "$tmp" > .env
    rm -f "$tmp"
}

# Ask for a secret without echoing it. Prints nothing if skipped or not interactive.
ask() {
    local value=""
    if [ -t 0 ]; then
        read -rsp "$1 (press Enter to skip): " value || true
        echo >&2
    fi
    printf '%s' "$value"
}

if [ -f .env ]; then
    echo ".env already exists, leaving it as it is."
else
    cp .env.example .env
    chmod 600 .env

    echo
    echo "The Hugging Face token downloads the Cosmos model that the notebooks run on this"
    echo "machine. The model is gated, so also accept its license at"
    echo "https://huggingface.co/nvidia/Cosmos-Reason2-8B. The token also speeds up SimReady"
    echo "downloads. The build.nvidia.com key is only for calling a hosted Cosmos API from the"
    echo "command line; the notebooks do not use it. Skip anything you do not have, and edit"
    echo ".env later to add it. Using a local NIM instead? Set NVIDIA_BASE_URL in .env."
    echo

    hf_token=$(ask "Hugging Face token")
    if [ -n "$hf_token" ]; then
        set_var HF_TOKEN "$hf_token"
    fi

    build_key=$(ask "build.nvidia.com key (optional, hosted API only)")
    if [ -n "$build_key" ]; then
        set_var NVIDIA_API_KEY "$build_key"
        set_var NVIDIA_BASE_URL "https://integrate.api.nvidia.com/v1"
        set_var NVIDIA_MODEL "nvidia/cosmos-reason2-8b"
    fi

    echo "Created .env"
fi

echo "Done. Open a notebook:"
echo "  uv run --extra local python -m jupyterlab notebooks/analyze_usd.ipynb"
echo "  uv run --extra local python -m jupyterlab notebooks/analyze_cad.ipynb"
