# FurFund AI: Zero-GPU Digital Care Bounties for Overlooked Shelter Pets

**Track:** *PetFinder.my – AI Fur Good* ($50,000 Main Track & $5,000 Budget Deployment Award)  
**Live Demo:** https://furfund-ai.onrender.com  
**Public Repo (MIT):** https://github.com/kavithashanmugavel2010-jpg/furfund-ai  
**Stack:** LightGBM + Ridge + OpenCV + FastAPI + React/Vite + SQLite (100% CPU, <$5/month per 1,000 MAU)  
**Data:** Official Kaggle `petfinder-ai-fur-good` starter datasets (`14,993` Adoption listings, `5,595` unique `RescuerID`s, `9,912` Pawpularity listings + real training JPEGs; zero live scraping).

---

## 1. The Problem: Why Cutest Pets Get Funded While Seniors Wait

Traditional crowdfunding rewards viral cuteness. In animal rescue, the opposite happens: **older, mixed-breed, unvetted, injured, and poorly photographed pets** linger past 100 days in shelters. On the real PetFinder.my data, **listings with zero photos face a 62.5% long-stay rate**—more than **2.2× the 28.0% baseline**.

**FurFund AI** is a lightweight, embeddable digital fundraising engine for PetFinder.my, shelters, and solo rescuers. Instead of generic donate buttons or physical merchandise, it translates ML predictions into **purely digital care-milestone bounties** (e.g., *RM 30: 1 Week Food*, *RM 65: Core Vaccination Booster*, *RM 120–180: Spay/Neuter*, *RM 25: Volunteer Photo Session Kit*) ranked by **Urgency × Intervention Impact**.

---

## 2. Solution & Money Flow (Purely Digital)

1. **Who pays:** Everyday donors sponsoring bite-sized care milestones (RM 22–RM 280) via simulated **FPX / Card / eWallet** rails, amplified by **+50% partner sponsor matching** on Critical/High-urgency verified listings.
2. **How funds flow:** Every simulated contribution splits transparently in a SQLite ledger: **95% net to the verified shelter/rescuer** and **5% platform sustainability fee** (zero shipping, warehousing, or physical goods).
3. **Rescuer loop:** Before publishing, rescuers enter a fresh listing and photo in **Rescuer Studio** to get predicted stay risk, monthly care-cost estimate (MYR), recommended bounties, and **top 2 concrete OpenCV photo fixes** in `<200 ms` on CPU.

---

## 3. Data Science & Modeling (Zero Leakage, CPU-Only)

All feature engineering lives in a shared module (`app/backend/features.py`) imported by both `notebooks/furfund_ml_pipeline.ipynb` and the FastAPI server to guarantee **zero train/serve skew**.

### Model A — Adoption Urgency & Intervention Uplift
- **Dataset:** `14,993` real listings across `5,595` unique `RescuerID`s (`27.99%` `HighRiskLongStay`, defined as `AdoptionSpeed == 4`, >100 days).
- **Validation:** 5-Fold `StratifiedGroupKFold` strictly grouped by `RescuerID` (programmatically asserted **zero rescuer overlap** across all 5 folds) to measure true generalization to *unseen* rescuers.
- **Features:** Log-age, log-quantity, fee per pet, photos per pet, description length and keyword flags, `MedicalRiskScore`, `CareReadinessScore`, mixed-breed and black-coat indicators, plus native categoricals (`Breed1/2`, `Color1..3`, `State`, medical codes). `RescuerID` is strictly excluded to prevent memorization.

| Model (5-Fold RescuerID Group CV) | QWK | RMSE | ROC-AUC (Long-Stay) | Brier Score |
| :--- | :---: | :---: | :---: | :---: |
| Dummy Baseline (Mean / Prior) | 0.0000 | 1.1775 | 0.4995 | 0.2016 |
| Ridge / Logistic Regression | **0.2617** | 1.0901 | 0.7469 | 0.1698 |
| **LightGBM (Selected, OOF)** | 0.2569 | **1.0774** | **0.7542** | **0.1673** |

Across folds, LightGBM achieves **QWK 0.2568 ± 0.0205**, **ROC-AUC 0.7539 ± 0.0180**, and **Brier 0.1673 ± 0.0050**. With naive rounding at integer midpoints, Ridge slightly edges QWK (`0.2617` vs `0.2569`), while LightGBM clearly wins **RMSE (`1.0774` vs `1.0901`), ROC-AUC (`0.7542` vs `0.7469`), and calibration Brier (`0.1673` vs `0.1698`)**—the exact metrics driving urgent-feed ranking and counterfactual risk shifts.

- **Counterfactual Milestone Simulation:** Flipping actionable care flags (`Vaccinated: 2 → 1`, `Sterilized: 2 → 1`, `PhotoAmt → 4`, `Health → 1`) estimates reduced long-stay probability and days saved. UI labels explicitly disclose these as *observational estimates*, not randomized causal trials.
- **Honest Subgroup Error Analysis (OOF):**

| Subgroup | Count | Long-Stay Rate | MAE (Speed) | ROC-AUC | Brier |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Overall | 14,993 | 28.0% | 0.906 | 0.754 | 0.167 |
| Zero Photos | 341 | **62.5%** | 1.058 | 0.655 | 0.225 |
| Missing Description | 13 | 38.5% | 0.968 | 0.525 | 0.273 |
| Minor / Serious Injury | 515 | 35.9% | 0.955 | 0.724 | 0.199 |
| Senior / Extreme Age (`>= 84 mo`) | 243 | 35.0% | 0.892 | 0.695 | 0.201 |
| Multi-pet Litter (`Qty > 1`) | 3,428 | 32.6% | 0.930 | 0.738 | 0.184 |

Real-data error analysis exposes where predictions degrade: zero-photo (`Brier 0.225`) and missing-bio (`n=13`, `Brier 0.273`) listings carry high uncertainty. Rather than hiding this, Rescuer Studio flags those edge cases and recommends low-cost photo/bio bounties immediately.

### Model B — Photo Appeal & Click-Through Coach (`Pawpularity`)
- **Dataset:** `9,912` real listings and `9,912` real training JPEGs (`Pawpularity` mean `38.04`, std `20.59`, median `33.0`).
- **Features:** 12 binary composition flags (`Focus`, `Eyes`, `Face`, `Near`, `Action`, `Accessory`, `Group`, `Collage`, `Human`, `Occlusion`, `Info`, `Blur`) + 12 lightweight **OpenCV heuristics** (brightness mean/std/distance, Laplacian sharpness variance, aspect ratio, center-vs-border contrast, Canny edge density, saturation, dark/bright clip ratios). Zero GPUs or Vision LLMs required.

| Model (5-Fold KFold CV) | RMSE | MAE |
| :--- | :---: | :---: |
| Mean Baseline | 20.5919 | 15.4273 |
| Ridge (Flags + OpenCV) | 20.5837 | 15.4203 |
| LightGBM (Flags only) | 20.5707 | 15.4080 |
| Blend (65% Ridge + 35% LightGBM) | 20.5438 | 15.3902 |
| **LightGBM (Flags + OpenCV) [Selected]** | **20.5198** | **15.3752** |

On the full real corpus, **LightGBM (Flags + OpenCV)** outperforms every baseline, flags-only LightGBM, Ridge, and the blend—confirming real incremental signal from OpenCV saturation, edge density, dark ratio, center contrast, and sharpness variance at `<15 ms` per photo on CPU. Total exported model footprint (`urgency_model.joblib` + `pawpularity_model.joblib`) is **0.59 MB**—over **25× under** the 15 MB target.

---

## 4. Trust, Safety & Anti-Abuse Safeguards

1. **Tiered Monthly Payout Caps:** Solo rescuers capped at **RM 1,200–2,000/month**; verified rescue groups at **RM 6,000/month**; verified shelters at **RM 12,000/month**.
2. **Checkout Rate Limiter:** Sliding-window cap of **10 simulated checkouts / 60 seconds** per client (`HTTP 429`).
3. **Anomaly Review Queue:** Surfaces duplicate photo hashes, burst posting spikes, and abnormally high adoption fees (`>= RM 800`).
4. **PII Scrubbing & Verification Tiers:** Bundled seed listings scrub emails, URLs, and phone numbers; shelter home states align strictly with listing states; badges distinguish *Verified Shelter* / *Verified Rescue Group* from *Individual Rescuer*.

---

## 5. Operating Cost & Unit Economics (<$5/mo per 1,000 MAU)

With `0.59 MB` CPU models, static React hosting, and SQLite (`FURFUND_DATA_DIR`), **GPU and Vision API spend is $0.00/month**.

| Line Item (1,000 Monthly Active Users) | Monthly Cost (USD) | Approx. MYR |
| :--- | :---: | :---: |
| Frontend Static CDN (Cloudflare Pages / Vercel Hobby) | $0.00 | RM 0.00 |
| FastAPI CPU Container (Render / HF Spaces Free–Hobby) | $3.50 | RM 15.58 |
| SQLite Persistent Volume + Daily Backups | $0.40 | RM 1.78 |
| GPU Hosting / Paid Vision or LLM APIs | **$0.00** | **RM 0.00** |
| **Total Infrastructure / 1,000 Active Users** | **$3.90 / mo** | **RM 17.36 / mo** |

### Illustrative Conversion Math (1,000 MAU Baseline, Editable Live)
- Conversion rate: **4.5%** → **45 donors / month**
- Avg micro-sponsorship: **RM 48** → **RM 2,160 gross raised / month**
- **Net to verified shelters (95%):** **RM 2,052 / month**
- **Platform sustainability revenue (5%):** **RM 108 / month**
- **Net operating surplus after RM 17.36 infra:** **+RM 90.64 / month** (breakeven at **~0.8% conversion**)
- **Capital efficiency:** **RM 118.20 delivered to shelters per RM 1 spent on cloud infrastructure.**

*(Real payment gateway fees such as FPX/Stripe ~1.5–2.9% would come from the 5% sustainability fee or an optional donor fee-cover toggle in production.)*

---

## 6. Limitations & Next Steps

**Honest Limitations:** Tabular/OpenCV `Pawpularity` models explain limited visual variance compared to fine-tuned ConvNeXt/Swin Vision Transformers (`RMSE ~17.5` on GPU)—an intentional budget trade-off keeping inference at `$0/mo` with actionable photographic diagnostics. Counterfactual adoption-speed uplift is observational, not causal; outcomes also depend on shelter responsiveness and location.

**Next Steps:** (1) Optimize QWK ordinal thresholds via Nelder-Mead on OOF predictions, (2) add perceptual hashing (`pHash`) on live uploads to automate duplicate checks, and (3) run a shelter A/B pilot comparing *Urgency × Impact* ranking against chronological feeds.
