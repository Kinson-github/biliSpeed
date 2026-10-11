#!/bin/bash
# One-time setup of BiliSpeed's own local ASR environment inside WSL.
#   wsl -d Ubuntu-24.04 -e bash /mnt/c/.../biliSpeed/asr_server/setup_wsl.sh
# Creates ~/bilispeed-asr/{.venv,models} — independent of any other project.
# Model source: an existing local copy if MODEL_SRC points at one, else ModelScope.
set -euo pipefail
export PATH="$HOME/.local/bin:$PATH"

HERE="$(cd "$(dirname "$0")" && pwd)"
DEST="$HOME/bilispeed-asr"
MODEL_DIR="$DEST/models/Qwen3-ASR-1.7B"
MODEL_SRC="${MODEL_SRC:-$HOME/pp-voice/pretrained_models/Qwen3-ASR-1.7B}"
mkdir -p "$DEST/models"

command -v uv >/dev/null || { echo "uv not found: curl -LsSf https://astral.sh/uv/install.sh | sh"; exit 1; }

# ── Python env (versions known to work on RTX 50xx / CUDA 12.8) ─────────────
[ -d "$DEST/.venv" ] || uv venv --python 3.12 "$DEST/.venv"
PY="$DEST/.venv/bin/python"
uv pip install --python "$PY" torch==2.8.0 torchaudio==2.8.0 --index-url https://download.pytorch.org/whl/cu128
printf "torch==2.8.0\ntorchaudio==2.8.0\n" > "$DEST/constraints.txt"
printf "transformers==4.57.6\n" > "$DEST/overrides.txt"
UV_CONSTRAINT="$DEST/constraints.txt" UV_OVERRIDE="$DEST/overrides.txt" \
  uv pip install --python "$PY" qwen-asr==0.0.6 soundfile fastapi uvicorn modelscope

# ── Model ───────────────────────────────────────────────────────────────────
if [ -f "$MODEL_DIR/config.json" ]; then
  echo "model already present: $MODEL_DIR"
elif [ -f "$MODEL_SRC/config.json" ]; then
  echo "copying model from $MODEL_SRC"
  cp -r "$MODEL_SRC" "$MODEL_DIR.partial" && mv "$MODEL_DIR.partial" "$MODEL_DIR"
else
  echo "downloading model from ModelScope"
  "$PY" -c "from modelscope import snapshot_download as d; d('Qwen/Qwen3-ASR-1.7B', local_dir='$MODEL_DIR')"
fi

cp "$HERE/server.py" "$DEST/server.py"
"$PY" -c "import torch, qwen_asr; print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), torch.cuda.get_device_name(0))"
du -sh "$MODEL_DIR"
echo BILISPEED_ASR_SETUP_OK
