#!/usr/bin/env bash
# Run on a free cloud box (Colab/Kaggle terminal, HF Space, Oracle free tier, Codespaces).
# Installs headless Blender + MeshForge and starts the MCP server over HTTP.
set -euo pipefail
BL=4.2.3
if ! command -v blender >/dev/null && [ -z "${BLENDER_BIN:-}" ]; then
  apt-get update -qq && apt-get install -y -qq libxi6 libxxf86vm1 libxfixes3 libxrender1 libgl1 libsm6 xz-utils curl
  curl -L "https://download.blender.org/release/Blender4.2/blender-$BL-linux-x64.tar.xz" | tar -xJ -C /opt
  export BLENDER_BIN=/opt/blender-$BL-linux-x64/blender
fi
pip install -e "$(dirname "$0")/.."
# Optional GPU worker (needs a GPU runtime + your trained model):
#   MESHFORGE_MODEL=my_model:generate meshforge-worker &
#   export MESHFORGE_WORKER_URL=http://localhost:8100
exec meshforge-mcp --http
