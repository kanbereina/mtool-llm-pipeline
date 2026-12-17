#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

if [ $# -lt 1 ]; then
  echo "用法: ./run_unix.sh <ManualTransFile.json> [可选参数，如 --dry-run 或 --no-pause]"
  exit 1
fi

python3 -c "import httpx, tqdm" 2>/dev/null || pip3 install -r requirements.txt
python3 pipeline.py "$@"
