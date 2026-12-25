---
title: FurFund AI
emoji: 🐾
colorFrom: blue
colorTo: indigo
sdk: docker
app_port: 7860
pinned: false
---

# FurFund AI — PetFinder.my AI Fur Good Hackathon

Lightweight, **CPU-only, <$5/month per 1,000 MAU** digital fundraising & care-milestone engine built for the **PetFinder.my – AI Fur Good** $50,000 Kaggle Hackathon.

## Architecture
- `notebooks/furfund_ml_pipeline.ipynb` — Reproducible end-to-end ML pipeline (EDA → Baselines → 5-Fold `StratifiedGroupKFold` grouped by `RescuerID` → Counterfactual Uplift → Error Analysis → Model B Pawpularity + OpenCV → Artifact Export).
- `app/models/` — Compact exported joblib artifacts (`urgency_model.joblib` + `pawpularity_model.joblib`, **< 1 MB total**) and `metrics_report.json`.
- `app/backend/` — FastAPI service + shared feature engineering (`features.py`) + SQLite sandbox ledger (`ledger.py`) with rate limiting, payout caps, and anomaly flags.
- `app/frontend/` — Fast, responsive React + Vite UI with toggleable light/dark theme:
  1. **Urgent Care Feed** (ranked by `Urgency × Intervention Impact`, simulated FPX/card checkout)
  2. **Rescuer Studio** (fresh-input tester with real-time CPU scoring + OpenCV photo coaching)
  3. **Trust, Safety & Cost** (payout caps, anomaly queue, ledger, live unit-economics calculator)
- `docs/kaggle_writeup.md` — Draft Kaggle Writeup (≤ 1,500 words).
- `docs/demo_script_3min.md` — Tight 2:45 screen-recording script.

## Quickstart (Local CPU)
```powershell
# 1. Activate venv
.\.venv\Scripts\Activate.ps1

# 2. (Optional) Swap real Kaggle files into ./data/raw/ and re-run notebook
#    Otherwise synthetic schema-matched fallback datasets are already ready.
python scripts/verify_api.py

# 3. Serve production app (FastAPI serves API + built React SPA)
uvicorn app.backend.main:app --host 127.0.0.1 --port 8000
```
Open `http://127.0.0.1:8000` in your browser.

## Competition Compliance
- Zero live scraping of `petfinder.my`
- Purely digital care-milestone fundraising (sandbox checkout only)
- CPU-only training & inference (`$0` GPU / Vision LLM API spend)
- See `data/raw/DATA_PROVENANCE.md` for synthetic fallback notice & real-data drop-in guide.
