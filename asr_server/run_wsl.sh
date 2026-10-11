#!/bin/bash
# Start the BiliSpeed ASR service (foreground). Logs: ~/bilispeed-asr/server.log
# Always runs the server.py next to this script, so repo edits take effect on restart.
HERE="$(cd "$(dirname "$0")" && pwd)"
DEST="$HOME/bilispeed-asr"
cd "$DEST" || { echo "run setup_wsl.sh first"; exit 1; }
if curl -s -m 2 "http://127.0.0.1:${BILISPEED_ASR_PORT:-9120}/health" >/dev/null 2>&1; then
  echo "BiliSpeed ASR already running"; exit 0
fi
exec "$DEST/.venv/bin/python" -u "$HERE/server.py" >> "$DEST/server.log" 2>&1
