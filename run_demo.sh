#!/usr/bin/env bash
# One-command demo on macOS/Linux (after setup in README):  ./run_demo.sh
set -e
source .venv/bin/activate
[ -f models/best_model.joblib ] || { python ml/preprocessing.py; python ml/train.py; }
[ -d frontend/dist ] || (cd frontend && npm install && npm run build)
[ -f backend/fetalguard.db ] || python -m backend.seed_demo
echo "Open http://127.0.0.1:8000"
uvicorn backend.main:app --port 8000
