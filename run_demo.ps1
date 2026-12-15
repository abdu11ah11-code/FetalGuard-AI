# One-command demo on Windows PowerShell (after setup in README):
#   .\run_demo.ps1
.\.venv\Scripts\Activate.ps1
if (-not (Test-Path models\best_model.joblib)) { python ml\preprocessing.py; python ml\train.py }
if (-not (Test-Path frontend\dist)) { Push-Location frontend; npm install; npm run build; Pop-Location }
if (-not (Test-Path backend\fetalguard.db)) { python -m backend.seed_demo }
Start-Process "http://127.0.0.1:8000"
uvicorn backend.main:app --port 8000
