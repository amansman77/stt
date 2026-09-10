#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-$(command -v python3.13 || true)}"

if [[ -z "$PYTHON_BIN" ]]; then
  echo "python3.13 not found. Install it with: brew install python@3.13" >&2
  exit 1
fi

cd "$ROOT_DIR"
"$PYTHON_BIN" -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install -e '.[dev]'
.venv/bin/mac-stt doctor
