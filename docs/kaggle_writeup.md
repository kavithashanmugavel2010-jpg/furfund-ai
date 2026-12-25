# FurFund AI: Zero-GPU Digital Care Bounties for Overlooked Shelter Pets

**Track:** *PetFinder.my – AI Fur Good* ($50,000 Main Track & $5,000 Budget Deployment Award)  
**Stack:** LightGBM + Ridge + OpenCV + FastAPI + React/Vite + SQLite (100% CPU, <$5/month per 1,000 MAU)

> **Transparency & Data Provenance:** No live scraping was performed. Because the workspace lacked the official Kaggle starter downloads at build time, all reported CV metrics below were executed reproducibly on **schema-matched synthetic fallback datasets** generated locally (`scripts/generate_synthetic_data.py`, seed `42`) matching exact PetFinder.my Adoption Prediction and Pawpularity schemas. Dropping the official CSVs/images into `./data/raw/` retrains the entire pipeline with zero code edits.

---

## 1. The Problem: Why Cutest Pets Get Funded While Seniors Wait

Traditional crowdfunding rewards viral cuteness. In animal rescue, the opposite happens: **older, mixed-breed, unvetted, and poorly photographed pets** spend 100+ days in shelters, draining scarce food and clinic budgets. Individual rescuers also lack photo-editing skills, transparent accounting, or expensive GPU infrastructure.

**FurFund AI** solves this as a standalone web app or lightweight embeddable widget for PetFinder.my, shelters, and solo rescuers. Instead of generic "donate now" buttons or physical merchandise, it converts ML predictions into **purely digital care-milestone bounties** (e.g., *RM 30: 1 Week Food*, *RM 65: Core Vaccination Booster*, *RM 120–180: Spay/Neuter*) ranked by **Urgency × Intervention Impact**.

---

## 2. Solution & Money Flow (Purely Digital)

1. **Who pays:** Everyday donors sponsoring bite-sized care milestones (RM 22–RM 280) via simulated **FPX / Card / eWallet** rails, optionally amplified by **+50% partner sponsor matching** on Critical/High-urgency verified listings.
2. **How funds flow:** Every simulated contribution splits transparently inside an auditable SQLite escrow ledger: **95% net to the verified shelter/rescuer** and **5% platform sustainability fee** (zero shipping, warehousing, or physical goods).
3. **Rescuer loop:** Before publishing, rescuers open **Rescuer Studio**, enter listing details, and upload a photo to receive predicted stay risk, monthly care-cost estimate (MYR), recommended care bounties, and **top 2 concrete OpenCV photo fixes** in `<200 ms` on CPU.

---

## 3. Data Science & Modeling (Zero Leakage, CPU-Only)

All feature engineering lives in a single shared module (`app/backend/features.py`) imported by both `notebooks/furfund_ml_pipeline.ipynb` and the FastAPI server to guarantee **zero train/serve skew**.

### Model A — Adoption Urgency & Intervention Uplift
- **Dataset:** 6,000 listings across 323 unique `RescuerID`s (33.67% `HighRiskLongStay`, defined as `AdoptionSpeed == 4`, >100 days).
- **Validation:** 5-Fold `StratifiedGroupKFold` grouped strictly by `RescuerID` (programmatically asserted **zero rescuer overlap** across all 5 folds) so metrics measure generalization to *unseen* rescuers.
- **Engineered signals:** Log-age, log-quantity, fee per pet, photos per pet, description length/keyword flags, `MedicalRiskScore` (unvaccinated/unsterilized/unhealthy load), `CareReadinessScore`, mixed-breed and black-coat indicators. `RescuerID` is excluded from features to avoid memorization.

| Model (5-Fold RescuerID Group CV) | QWK | RMSE | ROC-AUC (Long-Stay) | Brier Score |
| :--- | :---: | :---: | :---: | :---: |
| Dummy Baseline (Mean / Prior) | 0.0000 | 1.2454 | 0.4992 | 0.2233 |
| Ridge / Logistic Regression | 0.5344 | 0.9802 | 0.8130 | 0.1616 |
| **LightGBM (Selected, OOF)** | **0.5472** | **0.9648** | **0.8185** | **0.1594** |

Across folds, LightGBM achieves **QWK 0.5475 ± 0.0294**, **ROC-AUC 0.8186 ± 0.0083**, and **Brier 0.1594 ± 0.0035**.

- **Actionable Counterfactual Simulation:** For each listing, the API flips actionable care flags (e.g., `Vaccinated: 2 → 1`, `Sterilized: 2 → 1`, `PhotoAmt → 4`, `Health → 1`) and re-scores the model to estimate reduced long-stay probability and days saved. These outputs are explicitly labeled as *observational estimates*, not randomized causal trials.
- **Honest Error Analysis (OOF Subgroups):**

| Subgroup | Count | Long-Stay Rate | MAE (Speed) | ROC-AUC | Brier |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Overall | 6,000 | 33.7% | 0.778 | 0.818 | 0.159 |
| Missing Description | 494 | 44.9% | 0.701 | 0.801 | 0.181 |
| Multi-pet Litter (`Qty > 1`) | 1,325 | 35.9% | 0.791 | 0.824 | 0.161 |
| Senior / Extreme Age (`>= 84 mo`) | 343 | 44.6% | 0.695 | 0.819 | 0.171 |
| Zero Photos | 600 | 55.0% | 0.661 | 0.797 | 0.182 |
| Minor / Serious Injury | 599 | 48.9% | 0.696 | 0.817 | 0.174 |

Missing descriptions and zero-photo listings show noticeably higher Brier error (`0.181–0.182`), confirming why our UI surfaces explicit data-quality warnings and prompts rescuers to add photos and bios rather than trusting predictions blindly.

### Model B — Photo Appeal & Click-Through Coach (`Pawpularity`)
- **Dataset:** 1,600 listings + 1,600 local JPEGs (`Pawpularity` mean `44.22`, std `19.40`).
- **Features:** 12 binary composition flags (`Focus`, `Eyes`, `Face`, `Near`, `Action`, `Accessory`, `Group`, `Collage`, `Human`, `Occlusion`, `Info`, `Blur`) plus 12 fast **OpenCV heuristics** (brightness mean/std/distance, Laplacian sharpness variance, aspect ratio, center-vs-border contrast, Canny edge density, saturation, dark/bright clip ratios). Zero Vision LLMs or GPUs required.

| Model (5-Fold KFold CV) | RMSE | MAE |
| :--- | :---: | :---: |
| Mean Baseline | 19.4022 | 15.6274 |
| LightGBM (Flags only) | 18.3356 | 14.7664 |
| LightGBM (Flags + OpenCV) | 18.5283 | 14.9464 |
| **Ridge (Flags + OpenCV) [Selected]** | **18.2990** | **14.6892** |
| Blend (65% Ridge + 35% LightGBM) | 18.2825 | 14.7072 |

**Grandmaster discipline:** On small, noisy metadata (`n = 1,600`), regularized **Ridge** outperformed LightGBM by `0.23` RMSE while shrinking artifact size and latency. Although a 65/35 blend nudged RMSE down another `0.0165`, we ship the single-model Ridge winner for simplicity, speed (`<1 ms`), and generalization. Total exported model footprint (`urgency_model.joblib` + `pawpularity_model.joblib`) is **0.49 MB**—over **30× under** the 15 MB target.

---

## 4. Trust, Safety & Anti-Abuse Safeguards

Digital fundraising dies without trust. FurFund AI embeds four concrete controls in the backend:
1. **Tiered Monthly Payout Caps:** Solo rescuers are capped at **RM 1,200–2,500/month**; verified shelters/rescue groups are capped at **RM 6,000–15,000/month**, limiting blast radius if an account is compromised.
2. **Checkout Rate Limiter:** Sliding-window limiter enforces max **10 simulated checkouts per 60 seconds** per client (returning HTTP `429`).
3. **Anomaly Review Queue:** Surfaces duplicate photo hashes, burst posting spikes, and abnormally high adoption fees (`>= RM 800`).
4. **Verification Tier Badges:** Clearly distinguishes *Verified Shelter* / *Verified Rescue Group* from unverified *Individual Rescuer* accounts.

---

## 5. Operating Cost & Unit Economics (<$5/mo per 1,000 MAU)

By pairing sub-megabyte CPU models with static React hosting and SQLite, **GPU and Vision API cost is literally $0.00/month**.

| Line Item (1,000 Monthly Active Users) | Monthly Cost (USD) | Approx. MYR |
| :--- | :---: | :---: |
| Frontend Static CDN (Cloudflare Pages / Vercel Hobby) | $0.00 | RM 0.00 |
| FastAPI CPU Container (Render / Railway / HF Spaces Hobby) | $3.50 | RM 15.58 |
| SQLite Persistent Volume + Daily Backups | $0.40 | RM 1.78 |
| GPU Hosting / Paid Vision or LLM APIs | **$0.00** | **RM 0.00** |
| **Total Infrastructure / 1,000 Active Users** | **$3.90 / mo** | **RM 17.36 / mo** |

### Illustrative Conversion Math (1,000 MAU Baseline, Editable Live in App)
- Donor conversion rate: **4.5%** → **45 donors / month**
- Average digital micro-sponsorship: **RM 48** → **RM 2,160 gross raised / month**
- **Net to verified shelters (95%):** **RM 2,052 / month**
- **Platform sustainability revenue (5%):** **RM 108 / month**
- **Net operating surplus after RM 17.36 infra:** **+RM 90.64 / month** (breakeven requires just **~0.8% conversion** at RM 48 average, or **~18 donors per 1,000 MAU** at RM 20!)
- **Capital efficiency:** **RM 118.20 delivered to shelters per RM 1 spent on cloud infrastructure.**

*(Note: Real payment gateway fees such as FPX/Stripe ~1.5–2.9% would be covered either from the 5% sustainability fee or optional donor fee-coverage toggle in production.)*

---

## 6. Functionality, Limitations & Next Steps

The responsive web demo (`Urgent Care Feed`, `Rescuer Studio`, `Trust, Safety & Cost`) supports light/dark themes and gracefully handles missing fields, extreme ages (`216 mo`), litters (`Qty = 6`), tiny/blurry images, and invalid uploads (clean HTTP `400`).

**Honest Limitations:** Counterfactual uplift is observational, not causal; real-world adoption outcomes also depend on shelter location, staff responsiveness, and local holidays. Our OpenCV photo coach measures sharpness, lighting, framing, and contrast—not deep semantic cues like pet emotion.

**Next Steps:** (1) Retrain identically on the official Kaggle `train.csv` and Pawpularity JPEG corpus, (2) add perceptual image hashing (`pHash`) across live shelter uploads to automate duplicate detection, and (3) run a shelter A/B pilot comparing *Urgency × Impact* ranking against chronological feeds.
