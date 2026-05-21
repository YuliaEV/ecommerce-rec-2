#!/usr/bin/env bash
set -euo pipefail
export PYTHONPATH="${PYTHONPATH:-}:$(pwd)/src"

if [ ! -f data/raw/events.csv ]; then
  echo "events.csv not found. Downloading dataset from Yandex Disk..."
  python scripts/download_data.py \
    --url "https://disk.yandex.ru/d/XPthmNk_pqEDaQ" \
    --output data/raw/archive.zip \
    --extract-dir data/raw
fi

python -m ecommerce_rec.train \
  --events data/raw/events.csv \
  --item-properties data/raw/item_properties.csv \
  --model-out models/model.bin \
  --validation-days "${VALIDATION_DAYS:-14}" \
  --max-eval-users "${MAX_EVAL_USERS:-5000}" \
  --mlflow-uri "${MLFLOW_TRACKING_URI:-http://127.0.0.1:5000}"
