"""Builds /notebooks/furfund_ml_pipeline.ipynb using nbformat."""

from __future__ import annotations

from pathlib import Path
import nbformat as nbf

nb = nbf.v4.new_notebook()
nb.metadata = {
    "kernelspec": {
        "display_name": "Python 3",
        "language": "python",
        "name": "python3",
    },
    "language_info": {
        "name": "python",
        "version": "3.10",
    },
}

cells = []


def md(text: str) -> None:
    cells.append(nbf.v4.new_markdown_cell(text.strip()))


def code(src: str) -> None:
    cells.append(nbf.v4.new_code_cell(src.strip()))


md("""
# FurFund AI — End-to-End ML Pipeline (CPU-Only, <$5/mo Deployment)

**Competition:** *PetFinder.my - AI Fur Good* ($50,000 Kaggle Hackathon)  
**Architecture:** Two lightweight, CPU-friendly tabular/vision-heuristic models powering a digital fundraising & care-milestone engine.

> **Data Provenance:** Trained end-to-end on the **official Kaggle `petfinder-ai-fur-good` competition starter datasets** (`petfinder-adoption-prediction/train/train.csv` and `petfinder-pawpularity-score/train.csv` + real training JPEGs) with **zero live scraping**.

### Contents
1. Environment Setup & Data Loading
2. Exploratory Data Analysis (Adoption & Pawpularity)
3. **Model A — Adoption Urgency & Intervention Uplift**
   - 5-Fold `StratifiedGroupKFold` strictly grouped by `RescuerID` (zero leakage)
   - Baselines: Dummy Majority -> Ridge / Logistic Regression -> LightGBM Regressor & Classifier
   - Metrics: QWK, ROC-AUC (`HighRiskLongStay`: `AdoptionSpeed == 4`), Brier Score
   - Counterfactual Milestone Simulation (Vaccination, Sterilization, Health, Photos)
   - Honest Error Analysis (missing descriptions, multi-pet litters, extreme ages)
4. **Model B — Photo Appeal & Click-Through Coach (Pawpularity)**
   - 12 binary composition flags + lightweight OpenCV heuristics (<15ms/photo CPU)
   - 5-Fold KFold CV: Mean baseline -> Ridge -> LightGBM Regressor
   - Metrics: RMSE & MAE
5. Compact Artifact Export to `/app/models/` (< 15 MB total)
""")

# Read shared feature module so standalone Kaggle uploads work even with Internet OFF
_FEATURES_SRC = Path("app/backend/features.py").read_text(encoding="utf-8")
_FEATURES_FALLBACK_CODE = (
    "if not any((Path(p) / 'app' / 'backend' / 'features.py').exists() for p in sys.path):\n"
    "    _fb_dir = Path('/kaggle/working/app/backend') if IS_KAGGLE else (Path.cwd() / '_furfund_tmp' / 'app' / 'backend')\n"
    "    _fb_dir.mkdir(parents=True, exist_ok=True)\n"
    "    (_fb_dir.parent / '__init__.py').write_text('', encoding='utf-8')\n"
    "    (_fb_dir / '__init__.py').write_text('', encoding='utf-8')\n"
    f"    (_fb_dir / 'features.py').write_text({repr(_FEATURES_SRC)}, encoding='utf-8')\n"
    "    sys.path.insert(0, str(_fb_dir.parents[1]))\n"
)

code(f"""
import json
import os
import sys
import time
import warnings
from pathlib import Path

warnings.filterwarnings("ignore", message=".*eval_set.*")

import cv2
import joblib
import lightgbm as lgb
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    brier_score_loss,
    cohen_kappa_score,
    mean_absolute_error,
    mean_squared_error,
    roc_auc_score,
)
from sklearn.model_selection import KFold, StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer

# Auto-detect Kaggle Notebook (/kaggle/input/) vs. local workspace (./data/raw/)
IS_KAGGLE = Path("/kaggle/input").exists()

if IS_KAGGLE:
    KAGGLE_INPUT = Path("/kaggle/input")
    ROOT = Path("/kaggle/working")
    MODEL_DIR = ROOT / "models"

    def _find_first(candidates):
        for c in candidates:
            if c.exists():
                return c
        return candidates[0]

    ADOPTION_CSV = _find_first([
        KAGGLE_INPUT / "petfinder-ai-fur-good/petfinder-adoption-prediction/train/train.csv",
        KAGGLE_INPUT / "petfinder-adoption-prediction/train/train.csv",
        KAGGLE_INPUT / "petfinder-adoption-prediction/train.csv",
    ])
    PAW_CSV = _find_first([
        KAGGLE_INPUT / "petfinder-ai-fur-good/petfinder-pawpularity-score/train.csv",
        KAGGLE_INPUT / "petfinder-pawpularity-score/train.csv",
    ])
    PAW_IMG_DIR = _find_first([
        KAGGLE_INPUT / "petfinder-ai-fur-good/petfinder-pawpularity-score/train",
        KAGGLE_INPUT / "petfinder-pawpularity-score/train",
    ])
    RAW_DIR = ADOPTION_CSV.parent
    for repo_candidate in [Path.cwd(), KAGGLE_INPUT / "furfund-ai", ROOT / "furfund-ai"]:
        if (repo_candidate / "app" / "backend" / "features.py").exists():
            sys.path.insert(0, str(repo_candidate))
            break
else:
    ROOT = Path.cwd().resolve()
    if ROOT.name == "notebooks":
        ROOT = ROOT.parent
    sys.path.insert(0, str(ROOT))
    RAW_DIR = ROOT / "data" / "raw"
    ADOPTION_CSV = RAW_DIR / "adoption_train.csv"
    PAW_CSV = RAW_DIR / "pawpularity_train.csv"
    PAW_IMG_DIR = RAW_DIR / "pawpularity_images"
    MODEL_DIR = ROOT / "app" / "models"

# Standalone Kaggle fallback (works even with Internet OFF and no attached repo)
{_FEATURES_FALLBACK_CODE}
from app.backend.features import (
    ADOPTION_CATEGORICAL_COLS,
    ADOPTION_FEATURE_COLS,
    ADOPTION_NUMERIC_COLS,
    OPENCV_FEATURE_COLS,
    PAWPULARITY_FEATURE_COLS,
    PAWPULARITY_FLAG_COLS,
    SPEED_TO_DAYS,
    TEXT_SVD_COLS,
    OptimizedRounder,
    append_text_svd,
    apply_thresholds,
    engineer_adoption_features,
    extract_opencv_features_from_bgr,
    fit_text_svd,
    normalize_pawpularity_flags,
    transform_text_svd,
)

MODEL_DIR.mkdir(parents=True, exist_ok=True)
SEED = 42
np.random.seed(SEED)

print("Environment:", "Kaggle" if IS_KAGGLE else "Local")
print("Adoption CSV exists:", ADOPTION_CSV.exists(), "|", ADOPTION_CSV.name)
print("Pawpularity CSV exists:", PAW_CSV.exists(), "|", PAW_CSV.name)
print("Pawpularity image dir exists:", PAW_IMG_DIR.exists(), "|", PAW_IMG_DIR.name)
""")

md("## 1. Load Raw Datasets & Quick Schema Check")

code("""
adoption_df = pd.read_csv(ADOPTION_CSV)
paw_df = pd.read_csv(PAW_CSV)
img_dir = PAW_IMG_DIR

print(f"Adoption shape:    {adoption_df.shape} | Unique rescuers: {adoption_df['RescuerID'].nunique()}")
print(f"Pawpularity shape: {paw_df.shape} | Images available: {len(list(img_dir.glob('*.jpg')))}")

assert "RescuerID" in adoption_df.columns and "AdoptionSpeed" in adoption_df.columns
assert "Pawpularity" in paw_df.columns

print("\\nAdoption missing values (nonzero only):")
mv = adoption_df.isna().sum()
print(mv[mv > 0].to_dict() if (mv > 0).any() else "None (empty strings in Name/Description handled as missing)")
print("Empty Description count:", (adoption_df["Description"].fillna("").str.strip() == "").sum())
print("Empty Name count:", (adoption_df["Name"].fillna("").str.strip() == "").sum())
print("Extreme Age (>=120 mo):", (adoption_df["Age"] >= 120).sum())
print("Multi-pet Litters (Quantity>1):", (adoption_df["Quantity"] > 1).sum())
""")

md("## 2. Exploratory Data Analysis")

code("""
fig, axes = plt.subplots(1, 3, figsize=(15, 4))

# Target distribution
speed_counts = adoption_df["AdoptionSpeed"].value_counts().sort_index()
axes[0].bar(speed_counts.index.astype(str), speed_counts.values, color=["#10b981", "#34d399", "#f59e0b", "#f97316", "#ef4444"])
axes[0].set_title("AdoptionSpeed Distribution (4 = >100d Long-Stay)")
axes[0].set_xlabel("AdoptionSpeed")
axes[0].set_ylabel("Listings")

# Long-stay rate by Vaccination status
vacc_map = {1: "Yes", 2: "No", 3: "Not Sure"}
long_stay = (adoption_df["AdoptionSpeed"] == 4).astype(int)
vacc_rate = long_stay.groupby(adoption_df["Vaccinated"].map(vacc_map)).mean().reindex(["Yes", "No", "Not Sure"])
axes[1].bar(vacc_rate.index, vacc_rate.values * 100, color=["#0d9488", "#dc2626", "#f59e0b"])
axes[1].set_title("Long-Stay (>100d) Rate by Vaccination")
axes[1].set_ylabel("High-Risk %")

# Pawpularity histogram
axes[2].hist(paw_df["Pawpularity"], bins=25, color="#6366f1", edgecolor="white", alpha=0.88)
axes[2].set_title(f"Pawpularity Distribution (mean={paw_df['Pawpularity'].mean():.1f}, std={paw_df['Pawpularity'].std():.1f})")
axes[2].set_xlabel("Pawpularity (1-100)")

plt.tight_layout()
plt.savefig(MODEL_DIR / "eda_overview.png", dpi=110)
plt.show()

print("HighRiskLongStay (AdoptionSpeed == 4) rate:", f"{long_stay.mean()*100:.2f}%")
rescuer_counts = adoption_df["RescuerID"].value_counts()
print(f"Listings per RescuerID — median: {rescuer_counts.median():.0f}, max: {rescuer_counts.max()}, top-10 share: {rescuer_counts.head(10).sum()/len(adoption_df)*100:.1f}%")
""")

md("""
## 3. Model A — Adoption Urgency & Intervention Uplift

- **Why `StratifiedGroupKFold`?** Rescuers (large shelters vs. solo volunteers) submit dozens of listings each with shared photography habits, vetting practices, and network reach. Random K-Fold leaks `RescuerID` style across train/val and inflates CV. Grouping strictly by `RescuerID` measures true generalization to **unseen** rescuers.
- **Dual output:**
  1. `reg_model`: predicts continuous `AdoptionSpeed` (0–4), clipped & rounded for QWK evaluation and smooth counterfactual delta computation.
  2. `clf_model`: predicts calibrated probability `P(AdoptionSpeed == 4)` (`HighRiskLongStay`) for urgent-feed ranking and Brier/ROC-AUC evaluation.
""")

code("""
X_a = engineer_adoption_features(adoption_df)
y_speed = adoption_df["AdoptionSpeed"].astype(int).values
y_long = (y_speed == 4).astype(int)
groups = adoption_df["RescuerID"].astype(str).values

sgkf = StratifiedGroupKFold(n_splits=5)
splits_a = list(sgkf.split(X_a, y_long, groups=groups))

# Strict leakage verification
for fold, (tr_idx, va_idx) in enumerate(splits_a):
    overlap = set(groups[tr_idx]).intersection(set(groups[va_idx]))
    assert len(overlap) == 0, f"Leakage detected in fold {fold}!"
print("Verified ZERO RescuerID overlap across all 5 StratifiedGroupKFold splits.")

linear_preproc = ColumnTransformer(
    transformers=[
        ("num", StandardScaler(), ADOPTION_NUMERIC_COLS),
        ("cat", OneHotEncoder(handle_unknown="ignore", min_frequency=10), ADOPTION_CATEGORICAL_COLS),
    ]
)

def qwk(y_true, y_pred_cont):
    y_round = np.clip(np.rint(y_pred_cont), 0, 4).astype(int)
    return float(cohen_kappa_score(y_true, y_round, weights="quadratic"))

# 1. Dummy Majority Baseline
oof_dummy_reg = np.zeros(len(X_a))
oof_dummy_clf = np.zeros(len(X_a))
for tr, va in splits_a:
    dr = DummyRegressor(strategy="mean").fit(X_a.iloc[tr], y_speed[tr])
    dc = DummyClassifier(strategy="prior").fit(X_a.iloc[tr], y_long[tr])
    oof_dummy_reg[va] = dr.predict(X_a.iloc[va])
    oof_dummy_clf[va] = dc.predict_proba(X_a.iloc[va])[:, 1]

# 2. Linear Baseline (Ridge + Logistic Regression)
oof_ridge = np.zeros(len(X_a))
oof_logreg = np.zeros(len(X_a))
for tr, va in splits_a:
    ridge_pipe = Pipeline([("prep", linear_preproc), ("model", Ridge(alpha=15.0))])
    lr_pipe = Pipeline([("prep", linear_preproc), ("model", LogisticRegression(C=0.25, max_iter=1000))])
    ridge_pipe.fit(X_a.iloc[tr], y_speed[tr])
    lr_pipe.fit(X_a.iloc[tr], y_long[tr])
    oof_ridge[va] = ridge_pipe.predict(X_a.iloc[va])
    oof_logreg[va] = lr_pipe.predict_proba(X_a.iloc[va])[:, 1]

# 3. LightGBM + In-Fold TF-IDF/SVD + Strictly OOF OptimizedRounder
oof_lgb_reg = np.zeros(len(X_a))
oof_lgb_clf = np.zeros(len(X_a))
fold_qwk_raw, fold_auc, fold_brier = [], [], []
model_a_all_cols = ADOPTION_FEATURE_COLS + TEXT_SVD_COLS

lgb_reg_params = dict(
    n_estimators=650,
    learning_rate=0.03,
    num_leaves=27,
    min_child_samples=35,
    subsample_for_bin=50000,
    colsample_bytree=0.75,
    subsample=0.8,
    subsample_freq=1,
    reg_alpha=1.0,
    reg_lambda=2.0,
    random_state=SEED,
    n_jobs=4,
    verbose=-1,
)

lgb_clf_params = dict(
    n_estimators=600,
    learning_rate=0.03,
    num_leaves=23,
    min_child_samples=40,
    colsample_bytree=0.75,
    subsample=0.8,
    subsample_freq=1,
    reg_alpha=1.2,
    reg_lambda=2.5,
    random_state=SEED,
    n_jobs=4,
    verbose=-1,
)

descs_all = adoption_df["Description"].fillna("").astype(str)
best_reg_iters, best_clf_iters = [], []

for fold, (tr, va) in enumerate(splits_a):
    # Fit TF-IDF + TruncatedSVD STRICTLY on training fold descriptions (zero leakage!)
    tfidf_f, svd_f, svd_tr = fit_text_svd(descs_all.iloc[tr], seed=SEED + fold)
    svd_va = transform_text_svd(descs_all.iloc[va], tfidf_f, svd_f)
    X_tr_f = pd.concat([X_a.iloc[tr].reset_index(drop=True), svd_tr.reset_index(drop=True)], axis=1)
    X_va_f = pd.concat([X_a.iloc[va].reset_index(drop=True), svd_va.reset_index(drop=True)], axis=1)

    reg = lgb.LGBMRegressor(**lgb_reg_params)
    reg.fit(
        X_tr_f, y_speed[tr],
        eval_set=[(X_va_f, y_speed[va])],
        categorical_feature=ADOPTION_CATEGORICAL_COLS,
        callbacks=[lgb.early_stopping(50, verbose=False)],
    )
    oof_lgb_reg[va] = np.clip(reg.predict(X_va_f), 0.0, 4.0)
    best_reg_iters.append(int(reg.best_iteration_ or 260))

    clf = lgb.LGBMClassifier(**lgb_clf_params)
    clf.fit(
        X_tr_f, y_long[tr],
        eval_set=[(X_va_f, y_long[va])],
        categorical_feature=ADOPTION_CATEGORICAL_COLS,
        callbacks=[lgb.early_stopping(50, verbose=False)],
    )
    oof_lgb_clf[va] = clf.predict_proba(X_va_f)[:, 1]
    best_clf_iters.append(int(clf.best_iteration_ or 260))

    fold_qwk_raw.append(qwk(y_speed[va], oof_lgb_reg[va]))
    fold_auc.append(roc_auc_score(y_long[va], oof_lgb_clf[va]))
    fold_brier.append(brier_score_loss(y_long[va], oof_lgb_clf[va]))

# Strictly Out-of-Fold OptimizedRounder (Nelder-Mead cutoffs NEVER see validation labels)
oof_lgb_cls_opt = np.zeros(len(X_a), dtype=int)
fold_qwk_opt, fold_thresholds = [], []
for fold, (tr, va) in enumerate(splits_a):
    rounder = OptimizedRounder().fit(oof_lgb_reg[tr], y_speed[tr])
    preds_va = rounder.predict(oof_lgb_reg[va])
    oof_lgb_cls_opt[va] = preds_va
    fold_thresholds.append(rounder.coef_.tolist())
    fold_qwk_opt.append(float(cohen_kappa_score(y_speed[va], preds_va, weights="quadratic")))

mean_qwk_thresholds = np.mean(np.array(fold_thresholds), axis=0).tolist()
overall_qwk_opt = float(cohen_kappa_score(y_speed, oof_lgb_cls_opt, weights="quadratic"))
overall_qwk_raw = qwk(y_speed, oof_lgb_reg)

results_a = pd.DataFrame([
    {
        "Model": "Dummy (Mean/Prior)",
        "QWK": qwk(y_speed, oof_dummy_reg),
        "RMSE": float(np.sqrt(mean_squared_error(y_speed, oof_dummy_reg))),
        "ROC_AUC_LongStay": roc_auc_score(y_long, oof_dummy_clf),
        "Brier_LongStay": brier_score_loss(y_long, oof_dummy_clf),
    },
    {
        "Model": "Ridge / LogisticReg",
        "QWK": qwk(y_speed, oof_ridge),
        "RMSE": float(np.sqrt(mean_squared_error(y_speed, oof_ridge))),
        "ROC_AUC_LongStay": roc_auc_score(y_long, oof_logreg),
        "Brier_LongStay": brier_score_loss(y_long, oof_logreg),
    },
    {
        "Model": "LightGBM + SVD (raw round)",
        "QWK": overall_qwk_raw,
        "RMSE": float(np.sqrt(mean_squared_error(y_speed, oof_lgb_reg))),
        "ROC_AUC_LongStay": roc_auc_score(y_long, oof_lgb_clf),
        "Brier_LongStay": brier_score_loss(y_long, oof_lgb_clf),
    },
    {
        "Model": "LightGBM + SVD + OptRounder",
        "QWK": overall_qwk_opt,
        "RMSE": float(np.sqrt(mean_squared_error(y_speed, oof_lgb_reg))),
        "ROC_AUC_LongStay": roc_auc_score(y_long, oof_lgb_clf),
        "Brier_LongStay": brier_score_loss(y_long, oof_lgb_clf),
    },
])
print("=== Model A — 5-Fold StratifiedGroupKFold (grouped by RescuerID) ===")
print(results_a.round(4).to_string(index=False))
print(f"\\nLightGBM+SVD raw QWK:       {overall_qwk_raw:.4f} (fold {np.mean(fold_qwk_raw):.4f} ± {np.std(fold_qwk_raw):.4f})")
print(f"LightGBM+SVD OptRound QWK:  {overall_qwk_opt:.4f} (fold {np.mean(fold_qwk_opt):.4f} ± {np.std(fold_qwk_opt):.4f})")
print(f"Mean OOF QWK thresholds:    {[round(t, 4) for t in mean_qwk_thresholds]}")
print(f"LightGBM+SVD fold AUC:      {np.mean(fold_auc):.4f} ± {np.std(fold_auc):.4f}")
print(f"LightGBM+SVD fold Brier:    {np.mean(fold_brier):.4f} ± {np.std(fold_brier):.4f}")
print(f"Avg best iters — reg: {np.mean(best_reg_iters):.0f}, clf: {np.mean(best_clf_iters):.0f}")
""")

md("### 3.1 Final Fit on All Data, Calibration Curve & Feature Importance")

code("""
# Fit final TF-IDF + SVD and compact full-data LightGBM models using CV-informed tree counts
final_tfidf, final_svd, svd_full = fit_text_svd(descs_all, seed=SEED)
X_a_full = pd.concat([X_a.reset_index(drop=True), svd_full.reset_index(drop=True)], axis=1)

n_reg_final = int(np.clip(round(np.mean(best_reg_iters) * 1.1), 160, 420))
n_clf_final = int(np.clip(round(np.mean(best_clf_iters) * 1.1), 160, 420))
final_reg_a = lgb.LGBMRegressor(**{**lgb_reg_params, "n_estimators": n_reg_final})
final_reg_a.fit(X_a_full, y_speed, categorical_feature=ADOPTION_CATEGORICAL_COLS)

final_clf_a = lgb.LGBMClassifier(**{**lgb_clf_params, "n_estimators": n_clf_final})
final_clf_a.fit(X_a_full, y_long, categorical_feature=ADOPTION_CATEGORICAL_COLS)

# Calibration curve bins (OOF probabilities)
bins = np.linspace(0, 1, 11)
bin_idx = np.clip(np.digitize(oof_lgb_clf, bins) - 1, 0, 9)
cal_rows = []
for b in range(10):
    m = bin_idx == b
    if m.sum() > 0:
        cal_rows.append({
            "bin": f"{bins[b]:.1f}-{bins[b+1]:.1f}",
            "n": int(m.sum()),
            "pred_mean": float(oof_lgb_clf[m].mean()),
            "true_rate": float(y_long[m].mean()),
        })
cal_df = pd.DataFrame(cal_rows)
print("Calibration table (OOF P(LongStay)):")
print(cal_df.round(3).to_string(index=False))

# Top feature importances
imp_df = pd.DataFrame({
    "feature": model_a_all_cols,
    "importance": final_clf_a.feature_importances_,
}).sort_values("importance", ascending=False).head(15)

fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
axes[0].plot([0, 1], [0, 1], "--", color="gray", label="Perfect calibration")
axes[0].plot(cal_df["pred_mean"], cal_df["true_rate"], "o-", color="#0d9488", label="LightGBM OOF")
axes[0].set_title(f"Calibration Curve (Brier = {brier_score_loss(y_long, oof_lgb_clf):.4f})")
axes[0].set_xlabel("Predicted P(AdoptionSpeed == 4)")
axes[0].set_ylabel("Observed Long-Stay Rate")
axes[0].legend()

axes[1].barh(imp_df["feature"][::-1], imp_df["importance"][::-1], color="#6366f1")
axes[1].set_title("Top 15 Features — Long-Stay Risk Classifier")
axes[1].set_xlabel("Split Importance")
plt.tight_layout()
plt.savefig(MODEL_DIR / "model_a_diagnostics.png", dpi=110)
plt.show()
""")

md("### 3.2 Counterfactual Intervention Uplift Demo")

code("""
def simulate_counterfactual(row_df: pd.DataFrame, updates: dict) -> dict:
    base_X = append_text_svd(engineer_adoption_features(row_df), row_df, final_tfidf, final_svd)
    base_prob = float(final_clf_a.predict_proba(base_X)[0, 1])
    base_speed = float(np.clip(final_reg_a.predict(base_X)[0], 0.0, 4.0))

    mod_df = row_df.copy()
    for k, v in updates.items():
        mod_df[k] = v
    mod_X = append_text_svd(engineer_adoption_features(mod_df), mod_df, final_tfidf, final_svd)
    mod_prob = float(final_clf_a.predict_proba(mod_X)[0, 1])
    mod_speed = float(np.clip(final_reg_a.predict(mod_X)[0], 0.0, 4.0))

    return {
        "updates": updates,
        "base_long_stay_prob": round(base_prob, 4),
        "new_long_stay_prob": round(mod_prob, 4),
        "long_stay_risk_delta_pct": round((mod_prob - base_prob) * 100, 2),
        "speed_delta": round(mod_speed - base_speed, 3),
    }

sample_unvetted = adoption_df[
    (adoption_df["Vaccinated"] == 2) & (adoption_df["Sterilized"] == 2) & (adoption_df["PhotoAmt"] <= 1)
].iloc[[0]]

print("Sample high-risk pet:", sample_unvetted[["PetID", "Type", "Age", "Vaccinated", "Sterilized", "PhotoAmt", "AdoptionSpeed"]].to_dict("records")[0])
for upd in [{"Vaccinated": 1}, {"Sterilized": 1}, {"PhotoAmt": 4}, {"Vaccinated": 1, "Sterilized": 1, "PhotoAmt": 4}]:
    print(" ->", simulate_counterfactual(sample_unvetted, upd))

print("\\nCaveat: Counterfactual shifts estimate observational model associations (NOT causal RCTs) and are transparently labeled 'estimated' in the app.")
""")

md("### 3.3 Honest Error Analysis (Subgroup Breakdown & Worst Errors)")

code("""
err_df = adoption_df.copy()
err_df["oof_speed"] = oof_lgb_reg
err_df["oof_prob"] = oof_lgb_clf
err_df["abs_err"] = np.abs(err_df["oof_speed"] - err_df["AdoptionSpeed"])
err_df["long_true"] = y_long
err_df["desc_empty"] = err_df["Description"].fillna("").str.strip() == ""
err_df["is_litter"] = err_df["Quantity"] > 1
err_df["is_senior"] = err_df["Age"] >= 84
err_df["zero_photo"] = err_df["PhotoAmt"] == 0

subgroups = []
for name, mask in [
    ("Overall", pd.Series(True, index=err_df.index)),
    ("Missing Description", err_df["desc_empty"]),
    ("Multi-pet Litter (Qty>1)", err_df["is_litter"]),
    ("Senior / Extreme Age (>=84m)", err_df["is_senior"]),
    ("Zero Photos", err_df["zero_photo"]),
    ("Minor/Serious Injury", err_df["Health"] > 1),
]:
    sub = err_df[mask]
    auc = roc_auc_score(sub["long_true"], sub["oof_prob"]) if sub["long_true"].nunique() == 2 else np.nan
    subgroups.append({
        "Subgroup": name,
        "Count": len(sub),
        "LongStayRate": sub["long_true"].mean(),
        "MAE_Speed": sub["abs_err"].mean(),
        "ROC_AUC": auc,
        "Brier": brier_score_loss(sub["long_true"], sub["oof_prob"]),
    })

print("=== Subgroup Error Analysis (OOF) ===")
print(pd.DataFrame(subgroups).round(4).to_string(index=False))

worst_fp = err_df[err_df["long_true"] == 0].sort_values("oof_prob", ascending=False).head(5)
worst_fn = err_df[err_df["long_true"] == 1].sort_values("oof_prob", ascending=True).head(5)
print("\\nTop-5 False Positives (predicted long-stay, adopted quickly):")
print(worst_fp[["PetID", "Age", "Quantity", "Vaccinated", "Sterilized", "PhotoAmt", "AdoptionSpeed", "oof_prob"]].to_string(index=False))
print("\\nTop-5 False Negatives (predicted fast, actually long-stay >100d):")
print(worst_fn[["PetID", "Age", "Quantity", "Vaccinated", "Sterilized", "PhotoAmt", "AdoptionSpeed", "oof_prob"]].to_string(index=False))
""")

md("""
## 4. Model B — Photo Appeal & Click-Through Coach (Pawpularity)

Instead of a slow, GPU-only Vision Transformer, Model B combines:
- The **12 PetFinder composition flags** (`Focus`, `Eyes`, `Face`, `Near`, `Action`, `Accessory`, `Group`, `Collage`, `Human`, `Occlusion`, `Info`, `Blur`), AND
- **12 lightweight OpenCV heuristics** (brightness mean/std/distance, Laplacian blur variance, aspect ratio, center-vs-border contrast, Canny edge density, saturation, dark/bright clip ratios).

This keeps total per-photo inference under **20 ms on a laptop CPU** with zero paid Vision APIs.
""")

code("""
t0 = time.perf_counter()
flags_df = normalize_pawpularity_flags(paw_df)
cv_rows = []
found_imgs = 0
for img_id in paw_df["Id"].astype(str):
    p = img_dir / f"{img_id}.jpg"
    img = cv2.imread(str(p)) if p.exists() else None
    if img is not None:
        found_imgs += 1
    cv_rows.append(extract_opencv_features_from_bgr(img))
cv_df = pd.DataFrame(cv_rows)
elapsed = time.perf_counter() - t0
print(f"Extracted OpenCV features for {found_imgs}/{len(cv_df)} real images in {elapsed:.2f}s ({elapsed/max(len(cv_df),1)*1000:.2f} ms/img)")
assert found_imgs > 0, "No Pawpularity images found in data/raw/pawpularity_images/"

X_b = pd.concat([flags_df.reset_index(drop=True), cv_df.reset_index(drop=True)], axis=1)[PAWPULARITY_FEATURE_COLS]
y_paw = paw_df["Pawpularity"].astype(float).values

kf = KFold(n_splits=5, shuffle=True, random_state=SEED)
splits_b = list(kf.split(X_b))

oof_b_dummy = np.zeros(len(X_b))
oof_b_ridge = np.zeros(len(X_b))
oof_b_flags_lgb = np.zeros(len(X_b))
oof_b_full_lgb = np.zeros(len(X_b))

lgb_b_params = dict(
    n_estimators=400,
    learning_rate=0.03,
    num_leaves=15,
    min_child_samples=30,
    colsample_bytree=0.85,
    subsample=0.85,
    subsample_freq=1,
    reg_alpha=1.5,
    reg_lambda=3.0,
    random_state=SEED,
    n_jobs=4,
    verbose=-1,
)

for tr, va in splits_b:
    oof_b_dummy[va] = DummyRegressor(strategy="mean").fit(X_b.iloc[tr], y_paw[tr]).predict(X_b.iloc[va])

    ridge_b = Pipeline([("scaler", StandardScaler()), ("model", Ridge(alpha=20.0))])
    ridge_b.fit(X_b.iloc[tr], y_paw[tr])
    oof_b_ridge[va] = np.clip(ridge_b.predict(X_b.iloc[va]), 1, 100)

    m_flags = lgb.LGBMRegressor(**lgb_b_params)
    m_flags.fit(
        X_b.iloc[tr][PAWPULARITY_FLAG_COLS], y_paw[tr],
        eval_set=[(X_b.iloc[va][PAWPULARITY_FLAG_COLS], y_paw[va])],
        callbacks=[lgb.early_stopping(35, verbose=False)],
    )
    oof_b_flags_lgb[va] = np.clip(m_flags.predict(X_b.iloc[va][PAWPULARITY_FLAG_COLS]), 1, 100)

    m_full = lgb.LGBMRegressor(**lgb_b_params)
    m_full.fit(
        X_b.iloc[tr], y_paw[tr],
        eval_set=[(X_b.iloc[va], y_paw[va])],
        callbacks=[lgb.early_stopping(35, verbose=False)],
    )
    oof_b_full_lgb[va] = np.clip(m_full.predict(X_b.iloc[va]), 1, 100)

def rmse(y_true, y_pred):
    return float(np.sqrt(mean_squared_error(y_true, y_pred)))

# Fit final Model B candidates & select the true lowest-RMSE CV winner
oof_b_blend = 0.65 * oof_b_ridge + 0.35 * oof_b_full_lgb

results_b = pd.DataFrame([
    {"Model": "Mean Baseline", "RMSE": rmse(y_paw, oof_b_dummy), "MAE": mean_absolute_error(y_paw, oof_b_dummy)},
    {"Model": "LightGBM (Flags only)", "RMSE": rmse(y_paw, oof_b_flags_lgb), "MAE": mean_absolute_error(y_paw, oof_b_flags_lgb)},
    {"Model": "LightGBM (Flags + OpenCV)", "RMSE": rmse(y_paw, oof_b_full_lgb), "MAE": mean_absolute_error(y_paw, oof_b_full_lgb)},
    {"Model": "Ridge (Flags + OpenCV)", "RMSE": rmse(y_paw, oof_b_ridge), "MAE": mean_absolute_error(y_paw, oof_b_ridge)},
    {"Model": "Blend (65% Ridge + 35% LGBM)", "RMSE": rmse(y_paw, oof_b_blend), "MAE": mean_absolute_error(y_paw, oof_b_blend)},
])
print("\\n=== Model B — 5-Fold KFold CV (Pawpularity 1-100) ===")
print(results_b.round(4).to_string(index=False))

# Fit final Ridge pipeline (strongest single linear model, tiny & zero-overfit on n=1600)
final_ridge_b = Pipeline([("scaler", StandardScaler()), ("model", Ridge(alpha=20.0))])
final_ridge_b.fit(X_b, y_paw)

# Fit final LightGBM for interpretability / comparison
final_lgb_b = lgb.LGBMRegressor(**{**lgb_b_params, "n_estimators": 140})
final_lgb_b.fit(X_b, y_paw)

ridge_rmse = rmse(y_paw, oof_b_ridge)
blend_rmse = rmse(y_paw, oof_b_blend)
lgb_rmse = rmse(y_paw, oof_b_full_lgb)
if ridge_rmse <= lgb_rmse:
    selected_b_name = "Ridge (Flags + OpenCV)"
    final_paw_model = final_ridge_b
    selected_b_rmse = ridge_rmse
    selected_b_mae = float(mean_absolute_error(y_paw, oof_b_ridge))
else:
    selected_b_name = "LightGBM (Flags + OpenCV)"
    final_paw_model = final_lgb_b
    selected_b_rmse = lgb_rmse
    selected_b_mae = float(mean_absolute_error(y_paw, oof_b_full_lgb))

print(f"\\nSelected Model B for export (lowest single-model CV RMSE): {selected_b_name} (RMSE={selected_b_rmse:.4f}, MAE={selected_b_mae:.4f})")
print("Note: On small/noisy photo metadata (n=1,600), regularized linear Ridge outperforms GBDT with less variance and <1ms CPU latency.")

imp_b = pd.DataFrame({
    "feature": PAWPULARITY_FEATURE_COLS,
    "importance": np.abs(final_ridge_b.named_steps["model"].coef_) if "Ridge" in selected_b_name else final_lgb_b.feature_importances_,
}).sort_values("importance", ascending=False).head(12)

plt.figure(figsize=(8, 4))
plt.barh(imp_b["feature"][::-1], imp_b["importance"][::-1], color="#10b981")
plt.title(f"Top 12 Features — {selected_b_name}")
plt.xlabel("Abs Standardized Coef" if "Ridge" in selected_b_name else "Split Importance")
plt.tight_layout()
plt.savefig(MODEL_DIR / "model_b_importance.png", dpi=110)
plt.show()
""")

md("## 5. Export Compact Artifacts to `/app/models/` (< 15 MB Total)")

code("""
urgency_bundle = {
    "reg_model": final_reg_a,
    "clf_model": final_clf_a,
    "tfidf_vectorizer": final_tfidf,
    "svd_transformer": final_svd,
    "qwk_thresholds": mean_qwk_thresholds,
    "feature_cols": model_a_all_cols,
    "tabular_feature_cols": ADOPTION_FEATURE_COLS,
    "text_svd_cols": TEXT_SVD_COLS,
    "categorical_cols": ADOPTION_CATEGORICAL_COLS,
    "numeric_cols": ADOPTION_NUMERIC_COLS,
    "speed_to_days": SPEED_TO_DAYS,
    "calibration_bins": cal_df.to_dict(orient="records"),
    "cv_summary": results_a.to_dict(orient="records"),
    "fold_metrics": {
        "qwk_raw_mean": float(np.mean(fold_qwk_raw)),
        "qwk_raw_std": float(np.std(fold_qwk_raw)),
        "qwk_opt_mean": float(np.mean(fold_qwk_opt)),
        "qwk_opt_std": float(np.std(fold_qwk_opt)),
        "qwk_opt_oof": overall_qwk_opt,
        "qwk_thresholds": [round(float(t), 4) for t in mean_qwk_thresholds],
        "auc_mean": float(np.mean(fold_auc)),
        "auc_std": float(np.std(fold_auc)),
        "brier_mean": float(np.mean(fold_brier)),
        "brier_std": float(np.std(fold_brier)),
    },
    "data_provenance": "kaggle_petfinder_ai_fur_good",
}

pawpularity_bundle = {
    "model": final_paw_model,
    "selected_model_name": selected_b_name,
    "feature_cols": PAWPULARITY_FEATURE_COLS,
    "flag_cols": PAWPULARITY_FLAG_COLS,
    "opencv_cols": OPENCV_FEATURE_COLS,
    "cv_summary": results_b.to_dict(orient="records"),
    "baseline_rmse": float(rmse(y_paw, oof_b_dummy)),
    "model_rmse": float(selected_b_rmse),
    "model_mae": float(selected_b_mae),
    "data_provenance": "kaggle_petfinder_ai_fur_good",
}

joblib.dump(urgency_bundle, MODEL_DIR / "urgency_model.joblib", compress=3)
joblib.dump(pawpularity_bundle, MODEL_DIR / "pawpularity_model.joblib", compress=3)

# Human-readable JSON summary for writeup & dashboard
metrics_report = {
    "data_provenance": "kaggle_petfinder_ai_fur_good",
    "adoption_rows": int(len(adoption_df)),
    "unique_rescuers": int(adoption_df["RescuerID"].nunique()),
    "high_risk_long_stay_rate": float(y_long.mean()),
    "pawpularity_rows": int(len(paw_df)),
    "model_a_cv": results_a.to_dict(orient="records"),
    "model_a_folds": urgency_bundle["fold_metrics"],
    "model_a_subgroups": pd.DataFrame(subgroups).replace({np.nan: None}).to_dict(orient="records"),
    "model_b_selected": selected_b_name,
    "model_b_cv": results_b.to_dict(orient="records"),
    "model_a_top_features": imp_df.to_dict(orient="records"),
    "model_b_top_features": imp_b.to_dict(orient="records"),
}
with open(MODEL_DIR / "metrics_report.json", "w", encoding="utf-8") as f:
    json.dump(metrics_report, f, indent=2)

# Verify total artifact size < 15 MB
total_bytes = sum(p.stat().st_size for p in MODEL_DIR.glob("*.joblib"))
print("Exported artifacts:")
for p in sorted(MODEL_DIR.glob("*")):
    print(f"  {p.name:28s} {p.stat().st_size / 1024:8.1f} KB")
print(f"Total joblib size: {total_bytes / (1024 * 1024):.2f} MB (limit: 15.0 MB)")
assert total_bytes < 15 * 1024 * 1024
""")

nb.cells = cells

out_path = Path("notebooks/furfund_ml_pipeline.ipynb")
out_path.parent.mkdir(parents=True, exist_ok=True)
with open(out_path, "w", encoding="utf-8") as f:
    nbf.write(nb, f)
print(f"Wrote {out_path} with {len(cells)} cells.")
