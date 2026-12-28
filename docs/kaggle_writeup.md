# FurFund AI: Zero-GPU Digital Care Bounties for Overlooked Shelter Pets

**Track:** *PetFinder.my – AI Fur Good* ($50,000 Main Track & $5,000 Budget Deployment Award)  
**Live Demo:** https://furfund-ai.onrender.com  
**Public Repo (MIT):** https://github.com/kavithashanmugavel2010-jpg/furfund-ai  
**Stack:** LightGBM + TF-IDF/SVD + OptimizedRounder + OpenCV + FastAPI + React/Vite + SQLite (100% CPU, <$5/mo per 1k MAU)  
**Data:** Official Kaggle `petfinder-ai-fur-good` datasets (`14,993` Adoption rows, `5,595` rescuers, `9,912` Pawpularity rows + JPEGs; zero scraping).

---

## 1. The Problem: Why Cutest Pets Get Funded While Seniors Wait

Traditional crowdfunding rewards viral cuteness. In animal rescue, the opposite happens: **older, mixed-breed, unvetted, injured, and poorly photographed pets** linger past 100 days. On real PetFinder.my data, **zero-photo listings face a 62.5% long-stay rate**—**2.2× the 28.0% baseline**.

**FurFund AI** converts ML predictions into **purely digital care-milestone bounties** (e.g., *RM 30: 1 Week Food*, *RM 65: Core Vaccination Booster*, *RM 120–180: Spay/Neuter*, *RM 25: Photo Session Kit*) ranked by **Urgency × Intervention Impact**, with 1-click **WhatsApp Share Pitch** links to accelerate community fundraising.

---

## 2. Solution & Money Flow (Purely Digital)

1. **Who pays:** Everyday donors sponsoring milestones (RM 22–RM 280) via simulated **FPX / Card / eWallet** rails, amplified by **+50% sponsor matching** on Critical/High-urgency verified listings.
2. **How funds flow:** Contributions split transparently in SQLite: **95% net to the verified shelter/rescuer** and **5% platform sustainability fee** (zero shipping or physical goods).
3. **Rescuer loop:** Before publishing, rescuers open **Rescuer Studio**, enter listing details, and upload a photo to get stay risk, monthly care-cost estimate (MYR), bounties, and **top 2 OpenCV photo fixes** in `<150 ms` on CPU.

---

## 3. Data Science & Modeling (Zero Leakage, CPU-Only)

All feature engineering, `TF-IDF + TruncatedSVD`, and `OptimizedRounder` helpers live in a single shared module (`app/backend/features.py`) imported by both `notebooks/furfund_ml_pipeline.ipynb` and FastAPI—guaranteeing **zero train/serve skew**.

### Model A — Adoption Urgency & Intervention Uplift
- **Dataset:** `14,993` real listings across `5,595` unique `RescuerID`s (`27.99%` `HighRiskLongStay`: `AdoptionSpeed == 4`, >100 days).
- **Proxy transparency:** Because the starter datasets lack historical donation logs, `AdoptionSpeed` serves as a declared proxy for *funding urgency*, not a direct donation-conversion prediction.
- **Validation:** 5-Fold `StratifiedGroupKFold` strictly grouped by `RescuerID` (**0 rescuer overlap** across all folds; `RescuerID` excluded from features).
- **Features:** Engineered flags (`IsMixedBreed`, `HasName`, `NColors`, `DescWordCount`), log-age/quantity/fee, photos per pet, `MedicalRiskScore`, `CareReadinessScore`, native categoricals, plus **in-fold `TF-IDF` (`max_features=2000`, sublinear TF, English stopwords) + `TruncatedSVD` (`16` components)** fit strictly on each training fold's `Description` text.
- **QWK Threshold Optimization:** A Nelder-Mead `OptimizedRounder` tunes the 4 ordinal cutoffs **strictly out-of-fold** (`[1.2606, 2.1555, 2.5553, 2.8746]` averaged across folds), boosting QWK from **`0.2587` → `0.3794`** (**+0.1208**) with zero validation leakage.

| Model (5-Fold RescuerID Group CV) | QWK | RMSE | ROC-AUC (Long-Stay) | Brier Score |
| :--- | :---: | :---: | :---: | :---: |
| Dummy Baseline (Mean / Prior) | 0.0000 | 1.1775 | 0.4995 | 0.2016 |
| Ridge / Logistic Regression | 0.2617 | 1.0901 | 0.7469 | 0.1698 |
| LightGBM + SVD (raw rounding) | 0.2587 | **1.0781** | **0.7520** | **0.1680** |
| **LightGBM + SVD + OptRounder (Selected)** | **0.3794** | **1.0781** | **0.7520** | **0.1680** |

Fold mean ± std: **OptRounder QWK `0.3787 ± 0.0202`** · **ROC-AUC `0.7526 ± 0.0172`** · **Brier `0.1680 ± 0.0044`**.

- **Counterfactual Uplift:** Flipping care flags (`Vaccinated: 2→1`, `Sterilized: 2→1`, `PhotoAmt→4`, `Health→1`) estimates reduced long-stay risk and days saved—explicitly labeled as *observational estimates*, not randomized causal trials.
- **Honest Subgroup Error Analysis (OOF):**

| Subgroup | Count | Long-Stay Rate | MAE (Speed) | ROC-AUC | Brier |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Overall | 14,993 | 28.0% | 0.907 | 0.752 | 0.168 |
| Zero Photos | 341 | **62.5%** | 1.068 | 0.655 | 0.226 |
| Missing Description | 13 | 38.5% | 0.880 | 0.600 | 0.247 |
| Minor / Serious Injury | 515 | 35.9% | 0.966 | 0.716 | 0.202 |
| Senior / Extreme Age (`>= 84 mo`) | 243 | 35.0% | 0.897 | 0.707 | 0.199 |
| Multi-pet Litter (`Qty > 1`) | 3,428 | 32.6% | 0.934 | 0.736 | 0.186 |

High uncertainty on zero-photo (`Brier 0.226`) and missing-bio (`n=13`, `Brier 0.247`) listings is surfaced directly as UI warnings prompting low-cost photo/bio bounties.

### Model B — Photo Appeal & Click-Through Coach (`Pawpularity`)
- **Dataset:** `9,912` real listings and JPEGs (`mean = 38.04`, `std = 20.59`).
- **Features:** 12 composition flags + 12 lightweight **OpenCV heuristics** (brightness, Laplacian blur variance, aspect ratio, center contrast, Canny edge density, saturation, clipping ratios).

| Model (5-Fold KFold CV) | RMSE | MAE |
| :--- | :---: | :---: |
| Mean Baseline | 20.5919 | 15.4273 |
| Ridge (Flags + OpenCV) | 20.5837 | 15.4203 |
| LightGBM (Flags only) | 20.5707 | 15.4080 |
| Blend (65% Ridge + 35% LGBM) | 20.5438 | 15.3902 |
| **LightGBM (Flags + OpenCV) [Selected]** | **20.5198** | **15.3752** |

- **Zero-GPU Photo Coach tradeoff:** Model B's modest RMSE gain (`20.52` vs `20.59` baseline) is an intentional CPU/OpenCV design choice that delivers instant (`<100 ms`) composition coaching at **`$3.90/mo` per 1,000 MAU** instead of burning shelter funds on GPU hosting or paid Vision LLM APIs.
- Total exported artifact size (`urgency_model.joblib` including TF-IDF/SVD + `pawpularity_model.joblib`): **`0.84 MB`** (nearly **18× under** the 15 MB target).

---

## 4. Trust, Safety & Anti-Abuse Safeguards

1. **Tiered Monthly Payout Caps:** RM 1,200–2,000 solo rescuers · RM 6,000 rescue groups · RM 12,000 verified shelters.
2. **Checkout Rate Limiter:** Max **10 simulated checkouts / 60s** per client (`HTTP 429`).
3. **Anomaly Review Queue:** Flags duplicate photo hashes, burst posting spikes, and fees `>= RM 800`.
4. **PII Scrubbing & State Alignment:** Seed listings scrub emails/URLs/phones; shelter home states align strictly with listing states (`0` mismatches).

---

## 5. Operating Cost & Unit Economics (<$5/mo per 1,000 MAU)

| Line Item (1,000 Monthly Active Users) | Monthly Cost (USD) | Approx. MYR |
| :--- | :---: | :---: |
| Frontend Static CDN (Cloudflare Pages / Vercel) | $0.00 | RM 0.00 |
| FastAPI CPU Container (Render / HF Spaces) | $3.50 | RM 15.58 |
| SQLite Persistent Volume + Backups | $0.40 | RM 1.78 |
| GPU Hosting / Paid Vision or LLM APIs | **$0.00** | **RM 0.00** |
| **Total Infrastructure / 1,000 Active Users** | **$3.90 / mo** | **RM 17.36 / mo** |

At **4.5% conversion** (`45` donors × **RM 48** avg) → **RM 2,160 gross**, **RM 2,052 net to shelters (95%)**, **RM 108 platform revenue (5%)**, **+RM 90.64/mo surplus** after cloud cost (**RM 118.20 delivered per RM 1 infra**; breakeven at ~0.8% conversion).

---

## 6. Limitations & Next Steps

Counterfactual uplift is observational, not causal; outcomes also depend on shelter responsiveness and location. Production payment fees (~1.5–2.9%) would be funded via the 5% sustainability fee or optional donor cover toggle. Next steps: perceptual image hashing (`pHash`) on live uploads and a shelter A/B pilot comparing *Urgency × Impact* ranking versus chronological feeds.
