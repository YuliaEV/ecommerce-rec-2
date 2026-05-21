#!/usr/bin/env bash
set -euo pipefail
export PYTHONPATH="${PYTHONPATH:-}:$(pwd)/src"
python scripts/make_smoke_data.py --out data/raw --n-users 180 --n-items 80 --random-state 42
python -m ecommerce_rec.train \
  --events data/raw/events.csv \
  --item-properties data/raw/item_properties.csv \
  --model-out models/model.bin \
  --validation-days 14 \
  --max-eval-users 200
