#!/bin/bash
# ダブルクリックで擬似アマデウスを起動する（macOS）
cd "$(dirname "$0")/.."
if [ ! -d .venv ]; then
  echo "初回の準備をしています（numpy と pywebview を入れます。数分かかることがあります）…"
  python3 -m venv .venv && ./.venv/bin/pip install -q -r requirements.txt -r app/requirements-mac.txt
fi
exec ./.venv/bin/python app/run.py --window
