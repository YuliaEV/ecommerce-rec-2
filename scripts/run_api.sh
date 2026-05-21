#!/usr/bin/env bash
set -euo pipefail
export PYTHONPATH="${PYTHONPATH:-}:$(pwd)/src"
export MODEL_PATH="${MODEL_PATH:-models/model.bin}"
uvicorn app.main:app --host 0.0.0.0 --port "${PORT:-8000}"
