#!/usr/bin/env bash
set -euo pipefail
mkdir -p mlruns mlartifacts
mlflow server \
  --backend-store-uri sqlite:///mlruns/mlflow.db \
  --default-artifact-root ./mlartifacts \
  --host 0.0.0.0 \
  --port 5000
