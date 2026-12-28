"""Shared feature engineering, OpenCV image heuristics, and counterfactual helpers.

Used by BOTH /notebooks/furfund_ml_pipeline.ipynb and /app/backend/main.py
to guarantee zero train/serve skew.
"""

from __future__ import annotations

import math
from typing import Any
import cv2
import numpy as np
import pandas as pd

# Exact Model A input columns expected by the tabular pipeline
SVD_N_COMPONENTS = 16
TEXT_SVD_COLS = [f"desc_svd_{i}" for i in range(SVD_N_COMPONENTS)]

ADOPTION_NUMERIC_COLS = [
    "Age", "LogAge", "Quantity", "LogQuantity", "Fee", "LogFee",
    "PhotoAmt", "VideoAmt", "HasPhoto", "HasVideo", "HasName",
    "DescLen", "DescWordCount", "HasDesc", "DescHasHealthKw", "DescHasAdoptKw",
    "MedicalRiskScore", "CareReadinessScore", "IsMixedBreed", "IsBlackPrimary",
    "HasSecondBreed", "HasSecondColor", "HasThirdColor", "NColors", "IsLitter",
    "IsSenior", "IsPuppyKitten", "FeePerPet", "PhotosPerPet",
]

ADOPTION_CATEGORICAL_COLS = [
    "Type", "Breed1", "Breed2", "Gender", "Color1", "Color2", "Color3",
    "MaturitySize", "FurLength", "Vaccinated", "Dewormed", "Sterilized",
    "Health", "State",
]

ADOPTION_FEATURE_COLS = ADOPTION_NUMERIC_COLS + ADOPTION_CATEGORICAL_COLS

# Official Pawpularity flags (accepts both 'Subject Focus' and 'Focus')
PAWPULARITY_FLAG_COLS = [
    "Focus", "Eyes", "Face", "Near", "Action", "Accessory",
    "Group", "Collage", "Human", "Occlusion", "Info", "Blur",
]

OPENCV_FEATURE_COLS = [
    "cv_brightness_mean",
    "cv_brightness_std",
    "cv_brightness_dist_opt",
    "cv_laplacian_var",
    "cv_log_laplacian_var",
    "cv_aspect_ratio",
    "cv_aspect_dist_square",
    "cv_center_contrast",
    "cv_edge_density",
    "cv_saturation_mean",
    "cv_dark_ratio",
    "cv_bright_clip_ratio",
]

PAWPULARITY_FEATURE_COLS = PAWPULARITY_FLAG_COLS + OPENCV_FEATURE_COLS

# Mapping AdoptionSpeed integer -> approximate expected stay in days (midpoints)
SPEED_TO_DAYS = {
    0: 1.0,    # Same day
    1: 4.0,    # 1-7 days
    2: 19.0,   # 8-30 days
    3: 60.0,   # 31-90 days
    4: 145.0,  # >100 days (no adoption)
}

STATE_CODE_TO_NAME = {
    41336: "Johor",
    41325: "Kedah",
    41367: "Kelantan",
    41401: "Kuala Lumpur",
    41415: "Labuan",
    41324: "Melaka",
    41332: "Negeri Sembilan",
    41335: "Pahang",
    41330: "Perak",
    41380: "Perlis",
    41327: "Pulau Pinang",
    41345: "Sabah",
    41342: "Sarawak",
    41326: "Selangor",
    41361: "Terengganu",
}

HEALTH_KEYWORDS = ("vaccin", "neuter", "spay", "deworm", "vet", "steril", "health", "check", "recover", "injur")
ADOPT_KEYWORDS = ("adopt", "home", "lov", "friend", "play", "gentle", "sweet", "trained", "kid", "cuddle")


def _safe_int(val: Any, default: int = 0) -> int:
    try:
        if val is None or (isinstance(val, float) and math.isnan(val)):
            return default
        return int(float(val))
    except (TypeError, ValueError):
        return default


def _safe_float(val: Any, default: float = 0.0) -> float:
    try:
        if val is None or (isinstance(val, float) and math.isnan(val)):
            return default
        v = float(val)
        return default if math.isinf(v) else v
    except (TypeError, ValueError):
        return default


def engineer_adoption_features(df: pd.DataFrame) -> pd.DataFrame:
    """Transform raw PetFinder Adoption Prediction dataframe into model features.

    Strictly avoids target leakage and RescuerID memorization.
    Handles missing fields, extreme ages, zero photos, and empty descriptions cleanly.
    """
    out = pd.DataFrame(index=df.index)

    # Raw categorical columns normalized to non-negative ints
    cat_defaults = {
        "Type": 1, "Breed1": 307, "Breed2": 0, "Gender": 1,
        "Color1": 1, "Color2": 0, "Color3": 0,
        "MaturitySize": 2, "FurLength": 1,
        "Vaccinated": 3, "Dewormed": 3, "Sterilized": 3,
        "Health": 1, "State": 41326,
    }
    for col, default in cat_defaults.items():
        if col in df.columns:
            out[col] = pd.to_numeric(df[col], errors="coerce").fillna(default).astype(int)
        else:
            out[col] = default

    age = pd.to_numeric(df["Age"], errors="coerce").fillna(12).clip(0, 240) if "Age" in df.columns else pd.Series(12, index=df.index)
    qty = pd.to_numeric(df["Quantity"], errors="coerce").fillna(1).clip(1, 30) if "Quantity" in df.columns else pd.Series(1, index=df.index)
    fee = pd.to_numeric(df["Fee"], errors="coerce").fillna(0).clip(0, 5000) if "Fee" in df.columns else pd.Series(0, index=df.index)
    photo_amt = pd.to_numeric(df["PhotoAmt"], errors="coerce").fillna(0).clip(0, 50) if "PhotoAmt" in df.columns else pd.Series(0, index=df.index)
    video_amt = pd.to_numeric(df["VideoAmt"], errors="coerce").fillna(0).clip(0, 20) if "VideoAmt" in df.columns else pd.Series(0, index=df.index)

    names = df["Name"].fillna("").astype(str) if "Name" in df.columns else pd.Series("", index=df.index)
    descs = df["Description"].fillna("").astype(str) if "Description" in df.columns else pd.Series("", index=df.index)
    descs_lower = descs.str.lower()

    out["Age"] = age.astype(float)
    out["LogAge"] = np.log1p(age)
    out["Quantity"] = qty.astype(float)
    out["LogQuantity"] = np.log1p(qty)
    out["Fee"] = fee.astype(float)
    out["LogFee"] = np.log1p(fee)
    out["PhotoAmt"] = photo_amt.astype(float)
    out["VideoAmt"] = video_amt.astype(float)
    out["HasPhoto"] = (photo_amt > 0).astype(int)
    out["HasVideo"] = (video_amt > 0).astype(int)
    out["HasName"] = (names.str.strip().str.len() > 0).astype(int)

    out["DescLen"] = descs.str.strip().str.len().astype(float)
    out["DescWordCount"] = descs.str.split().str.len().astype(float)
    out["HasDesc"] = (out["DescLen"] > 0).astype(int)
    out["DescHasHealthKw"] = descs_lower.apply(lambda s: int(any(k in s for k in HEALTH_KEYWORDS)))
    out["DescHasAdoptKw"] = descs_lower.apply(lambda s: int(any(k in s for k in ADOPT_KEYWORDS)))

    # Domain scores: higher MedicalRiskScore => more vet work still needed
    vacc_risk = out["Vaccinated"].map({1: 0, 2: 2, 3: 1}).fillna(1)
    dew_risk = out["Dewormed"].map({1: 0, 2: 1, 3: 0.5}).fillna(0.5)
    ster_risk = out["Sterilized"].map({1: 0, 2: 2, 3: 1}).fillna(1)
    health_risk = (out["Health"] - 1).clip(0, 2) * 2.5
    out["MedicalRiskScore"] = vacc_risk + dew_risk + ster_risk + health_risk

    out["CareReadinessScore"] = (
        (out["Vaccinated"] == 1).astype(int)
        + (out["Dewormed"] == 1).astype(int)
        + (out["Sterilized"] == 1).astype(int)
        + (out["Health"] == 1).astype(int)
        + (out["PhotoAmt"] >= 3).astype(int)
    ).astype(float)

    out["IsMixedBreed"] = out["Breed1"].isin([307, 266]).astype(int)
    out["IsBlackPrimary"] = (out["Color1"] == 1).astype(int)
    out["HasSecondBreed"] = (out["Breed2"] > 0).astype(int)
    out["HasSecondColor"] = (out["Color2"] > 0).astype(int)
    out["HasThirdColor"] = (out["Color3"] > 0).astype(int)
    out["NColors"] = (
        (out["Color1"] > 0).astype(int)
        + (out["Color2"] > 0).astype(int)
        + (out["Color3"] > 0).astype(int)
    ).astype(int)
    out["IsLitter"] = (qty > 1).astype(int)
    out["IsSenior"] = (age >= 60).astype(int)
    out["IsPuppyKitten"] = (age <= 6).astype(int)
    out["FeePerPet"] = fee / qty
    out["PhotosPerPet"] = photo_amt / qty

    return out[ADOPTION_FEATURE_COLS]


def fit_text_svd(
    descriptions: pd.Series,
    n_components: int = SVD_N_COMPONENTS,
    max_features: int = 2000,
    seed: int = 42,
) -> tuple[Any, Any, pd.DataFrame]:
    """Fit TF-IDF + TruncatedSVD on training descriptions ONLY (prevents leakage)."""
    from sklearn.decomposition import TruncatedSVD
    from sklearn.feature_extraction.text import TfidfVectorizer

    texts = descriptions.fillna("").astype(str).tolist()
    tfidf = TfidfVectorizer(
        max_features=max_features,
        sublinear_tf=True,
        stop_words="english",
        ngram_range=(1, 2),
        min_df=2,
    )
    mat = tfidf.fit_transform(texts)
    actual_k = max(1, min(n_components, mat.shape[1] - 1, mat.shape[0] - 1))
    svd = TruncatedSVD(n_components=actual_k, random_state=seed)
    emb = svd.fit_transform(mat)
    cols = [f"desc_svd_{i}" for i in range(n_components)]
    padded = np.zeros((len(texts), n_components), dtype=np.float32)
    padded[:, :actual_k] = emb.astype(np.float32)
    return tfidf, svd, pd.DataFrame(padded, index=descriptions.index, columns=cols)


def transform_text_svd(
    descriptions: pd.Series,
    tfidf: Any,
    svd: Any,
    n_components: int = SVD_N_COMPONENTS,
) -> pd.DataFrame:
    """Transform unseen descriptions with pre-fitted TF-IDF + TruncatedSVD."""
    texts = descriptions.fillna("").astype(str).tolist()
    mat = tfidf.transform(texts)
    emb = svd.transform(mat)
    cols = [f"desc_svd_{i}" for i in range(n_components)]
    padded = np.zeros((len(texts), n_components), dtype=np.float32)
    padded[:, : emb.shape[1]] = emb.astype(np.float32)
    return pd.DataFrame(padded, index=descriptions.index, columns=cols)


def append_text_svd(
    X_tab: pd.DataFrame,
    raw_df: pd.DataFrame,
    tfidf: Any | None,
    svd: Any | None,
) -> pd.DataFrame:
    """Append TF-IDF+SVD description columns identically in training and serving."""
    if tfidf is None or svd is None:
        return X_tab
    descs = raw_df["Description"] if "Description" in raw_df.columns else pd.Series("", index=raw_df.index)
    svd_df = transform_text_svd(descs, tfidf, svd)
    svd_df.index = X_tab.index
    return pd.concat([X_tab, svd_df], axis=1)


def apply_thresholds(preds: np.ndarray, thresholds: list[float] | np.ndarray) -> np.ndarray:
    """Map continuous AdoptionSpeed predictions to ordinal classes 0..4."""
    t = np.sort(np.asarray(thresholds, dtype=float))
    arr = np.asarray(preds, dtype=float)
    out = np.empty(arr.shape, dtype=int)
    out[arr < t[0]] = 0
    out[(arr >= t[0]) & (arr < t[1])] = 1
    out[(arr >= t[1]) & (arr < t[2])] = 2
    out[(arr >= t[2]) & (arr < t[3])] = 3
    out[arr >= t[3]] = 4
    return out


class OptimizedRounder:
    """Nelder-Mead threshold tuner maximizing Quadratic Weighted Kappa (fit OOF strictly)."""

    def __init__(self, initial_coef: tuple[float, float, float, float] = (0.5, 1.5, 2.5, 3.5)) -> None:
        self.initial_coef = list(initial_coef)
        self.coef_: np.ndarray = np.array(initial_coef, dtype=float)

    def _loss(self, coef: np.ndarray, X: np.ndarray, y: np.ndarray) -> float:
        from sklearn.metrics import cohen_kappa_score

        y_pred = apply_thresholds(X, coef)
        return -float(cohen_kappa_score(y, y_pred, weights="quadratic"))

    def fit(self, X: np.ndarray, y: np.ndarray) -> "OptimizedRounder":
        from scipy.optimize import minimize

        X_arr = np.asarray(X, dtype=float)
        y_arr = np.asarray(y, dtype=int)
        # Seed Nelder-Mead from both midpoint and quantile-informed starts
        q_init = np.quantile(X_arr, [0.04, 0.24, 0.51, 0.72]).tolist()
        best_val = float("inf")
        best_coef = np.array(self.initial_coef, dtype=float)
        for init in (self.initial_coef, q_init, [1.2, 2.0, 2.5, 3.0]):
            res = minimize(self._loss, init, args=(X_arr, y_arr), method="Nelder-Mead", options={"maxiter": 600})
            if res.fun < best_val:
                best_val = float(res.fun)
                best_coef = np.sort(res.x)
        self.coef_ = best_coef
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        return apply_thresholds(X, self.coef_)


def normalize_pawpularity_flags(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize Pawpularity binary flag columns (handles 'Subject Focus' or 'Focus')."""
    out = pd.DataFrame(index=df.index)
    for col in PAWPULARITY_FLAG_COLS:
        if col == "Focus" and "Focus" not in df.columns and "Subject Focus" in df.columns:
            out["Focus"] = pd.to_numeric(df["Subject Focus"], errors="coerce").fillna(0).clip(0, 1).astype(int)
        elif col in df.columns:
            out[col] = pd.to_numeric(df[col], errors="coerce").fillna(0).clip(0, 1).astype(int)
        else:
            out[col] = 0
    return out


def extract_opencv_features_from_bgr(img_bgr: np.ndarray | None) -> dict[str, float]:
    """Compute lightweight (<15 ms CPU) OpenCV composition heuristics."""
    if img_bgr is None or img_bgr.size == 0:
        return {k: 0.0 for k in OPENCV_FEATURE_COLS}

    h, w = img_bgr.shape[:2]
    if h < 4 or w < 4:
        return {k: 0.0 for k in OPENCV_FEATURE_COLS}

    # Resize large uploads so CPU inference stays strictly <25 ms
    max_dim = 320
    if max(h, w) > max_dim:
        scale = max_dim / float(max(h, w))
        img_bgr = cv2.resize(img_bgr, (max(8, int(w * scale)), max(8, int(h * scale))), interpolation=cv2.INTER_AREA)

    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)

    b_mean = float(gray.mean())
    b_std = float(gray.std())
    lap_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    aspect = float(w) / float(max(h, 1))

    # Center vs border contrast proxy for subject prominence
    rh, rw = gray.shape
    cy1, cy2 = int(rh * 0.22), int(rh * 0.78)
    cx1, cx2 = int(rw * 0.22), int(rw * 0.78)
    center = gray[cy1:cy2, cx1:cx2]
    mask = np.ones_like(gray, dtype=bool)
    mask[cy1:cy2, cx1:cx2] = False
    border = gray[mask]
    center_contrast = float(abs(float(center.mean()) - float(border.mean()))) if center.size and border.size else 0.0

    # Edge density via Canny
    edges = cv2.Canny(gray, 80, 180)
    edge_density = float((edges > 0).mean())

    sat_mean = float(hsv[:, :, 1].mean())
    dark_ratio = float((gray < 35).mean())
    bright_clip_ratio = float((gray > 240).mean())

    return {
        "cv_brightness_mean": round(b_mean, 3),
        "cv_brightness_std": round(b_std, 3),
        "cv_brightness_dist_opt": round(abs(b_mean - 142.0), 3),
        "cv_laplacian_var": round(lap_var, 3),
        "cv_log_laplacian_var": round(math.log1p(max(0.0, lap_var)), 4),
        "cv_aspect_ratio": round(aspect, 4),
        "cv_aspect_dist_square": round(abs(aspect - 1.0), 4),
        "cv_center_contrast": round(center_contrast, 3),
        "cv_edge_density": round(edge_density, 4),
        "cv_saturation_mean": round(sat_mean, 3),
        "cv_dark_ratio": round(dark_ratio, 4),
        "cv_bright_clip_ratio": round(bright_clip_ratio, 4),
    }


def extract_opencv_features_from_bytes(raw_bytes: bytes) -> tuple[dict[str, float], np.ndarray | None]:
    """Decode uploaded image bytes safely and compute OpenCV features."""
    if not raw_bytes:
        return {k: 0.0 for k in OPENCV_FEATURE_COLS}, None
    arr = np.frombuffer(raw_bytes, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        return {k: 0.0 for k in OPENCV_FEATURE_COLS}, None
    return extract_opencv_features_from_bgr(img), img


def infer_flags_from_cv(cv_feats: dict[str, float]) -> dict[str, int]:
    """Zero-GPU heuristic estimate of Pawpularity flags for brand-new uploaded photos."""
    blur = int(cv_feats["cv_laplacian_var"] < 45.0)
    focus = int(cv_feats["cv_center_contrast"] >= 14.0 and blur == 0)
    near = int(cv_feats["cv_edge_density"] >= 0.065)
    eyes = int(focus == 1 and cv_feats["cv_brightness_mean"] >= 55.0 and blur == 0)
    face = int(cv_feats["cv_brightness_std"] >= 22.0 and cv_feats["cv_dark_ratio"] < 0.65)
    occlusion = int(cv_feats["cv_dark_ratio"] > 0.35 or cv_feats["cv_bright_clip_ratio"] > 0.25)
    return {
        "Focus": focus,
        "Eyes": eyes,
        "Face": face,
        "Near": near,
        "Action": 0,
        "Accessory": 0,
        "Group": 0,
        "Collage": 0,
        "Human": 0,
        "Occlusion": occlusion,
        "Info": 0,
        "Blur": blur,
    }


def generate_photo_tips(cv_feats: dict[str, float], flags: dict[str, int]) -> list[dict[str, str]]:
    """Return top 2 concrete, actionable photo improvement tips."""
    candidates: list[tuple[int, str, str]] = []

    if cv_feats["cv_laplacian_var"] < 55.0 or flags.get("Blur", 0) == 1:
        candidates.append((
            100,
            "Reduce motion blur",
            "Laplacian sharpness is low. Brace your phone, tap to focus on the pet's eyes, and shoot in bright daylight.",
        ))
    if cv_feats["cv_brightness_mean"] < 85.0:
        candidates.append((
            90,
            "Brighten the lighting",
            "Photo is underexposed. Move closer to a window or take the portrait outdoors in soft shade.",
        ))
    elif cv_feats["cv_brightness_mean"] > 205.0 or cv_feats["cv_bright_clip_ratio"] > 0.22:
        candidates.append((
            82,
            "Soften harsh highlights",
            "Background or fur is slightly washed out. Avoid direct midday glare so facial features stay crisp.",
        ))
    if cv_feats["cv_center_contrast"] < 14.0 or flags.get("Focus", 0) == 0:
        candidates.append((
            86,
            "Center & separate the subject",
            "Low center-to-border contrast. Frame the pet's face in the center against a cleaner, contrasting background.",
        ))
    if cv_feats["cv_aspect_dist_square"] > 0.45:
        candidates.append((
            70,
            "Crop closer to 1:1 or 4:5",
            "Wide or tall framing shrinks the pet in feed cards. Crop tighter so the face fills 40-60% of the frame.",
        ))
    if flags.get("Occlusion", 0) == 1 or cv_feats["cv_dark_ratio"] > 0.35:
        candidates.append((
            88,
            "Clear visual obstructions",
            "Dark foreground shadows or cage bars detected. Shoot through an open door or angle closer to remove barriers.",
        ))
    if flags.get("Collage", 0) == 1:
        candidates.append((
            78,
            "Use a single hero portrait",
            "Collages consistently score lower in Pawpularity. Upload one sharp portrait as the lead photo.",
        ))
    if flags.get("Info", 0) == 1:
        candidates.append((
            76,
            "Remove text overlays",
            "Keep phone numbers and banners inside the description field instead of covering the pet photo.",
        ))

    if not candidates:
        candidates = [
            (
                60,
                "Add a second eye-level angle",
                "Composition looks strong! Adding a playful side-view or outdoor shot boosts donor confidence even further.",
            ),
            (
                50,
                "Keep natural catchlights visible",
                "Facing gentle indirect light creates bright eye reflections that lift click-through rates in mobile feeds.",
            ),
        ]

    candidates.sort(key=lambda x: x[0], reverse=True)
    return [{"title": t, "action": a} for _, t, a in candidates[:2]]


def estimate_monthly_care_cost_myr(pet: dict[str, Any]) -> dict[str, int]:
    """Realistic Malaysian shelter monthly care cost breakdown (MYR)."""
    pet_type = _safe_int(pet.get("Type"), 1)
    maturity = _safe_int(pet.get("MaturitySize"), 2)
    qty = max(1, min(12, _safe_int(pet.get("Quantity"), 1)))
    health = _safe_int(pet.get("Health"), 1)
    age = _safe_int(pet.get("Age"), 12)

    base_food = 110 if pet_type == 1 else 75
    if maturity == 1:
        base_food -= 15
    elif maturity >= 3:
        base_food += 40
    if age <= 6:
        base_food += 15  # puppy/kitten formula

    base_vet = 45 if pet_type == 1 else 35
    if health == 2:
        base_vet += 85
    elif health == 3:
        base_vet += 180
    if age >= 84:
        base_vet += 45

    food = int(round(base_food * (1 + 0.55 * (qty - 1))))
    vet = int(round(base_vet * (1 + 0.45 * (qty - 1))))
    litter_hygiene = int(round((25 if pet_type == 2 else 20) * (1 + 0.4 * (qty - 1))))
    return {
        "food_myr": food,
        "vet_myr": vet,
        "hygiene_myr": litter_hygiene,
        "total_monthly_myr": food + vet + litter_hygiene,
    }


def recommended_bounties(pet: dict[str, Any]) -> list[dict[str, Any]]:
    """Generate transparent, purely digital micro-sponsorship milestones in MYR."""
    pet_type = _safe_int(pet.get("Type"), 1)
    qty = max(1, min(8, _safe_int(pet.get("Quantity"), 1)))
    bounties: list[dict[str, Any]] = [
        {
            "id": "food_week",
            "title": "1 Week Nourishing Food",
            "amount_myr": (30 if pet_type == 1 else 22) * (1 if qty == 1 else 2),
            "category": "Food",
            "intervention": None,
            "description": "Covers balanced meals and clean water supply for 7 days.",
        }
    ]
    if _safe_int(pet.get("Dewormed"), 3) != 1:
        bounties.append({
            "id": "deworm",
            "title": "Deworming Treatment",
            "amount_myr": 35,
            "category": "Medical",
            "intervention": {"Dewormed": 1},
            "description": "Basic internal parasite treatment prior to adoption.",
        })
    if _safe_int(pet.get("Vaccinated"), 3) != 1:
        bounties.append({
            "id": "vaccinate",
            "title": "Core Vaccination Booster",
            "amount_myr": 65 if pet_type == 1 else 55,
            "category": "Medical",
            "intervention": {"Vaccinated": 1},
            "description": "First core vaccine + clinic health card update.",
        })
    if _safe_int(pet.get("Sterilized"), 3) != 1:
        bounties.append({
            "id": "sterilize",
            "title": "Spay / Neuter Surgery",
            "amount_myr": 180 if pet_type == 1 else 120,
            "category": "Medical",
            "intervention": {"Sterilized": 1},
            "description": "Prevents future strays and significantly boosts adoption speed.",
        })
    if _safe_int(pet.get("Health"), 1) > 1:
        bounties.append({
            "id": "vet_recovery",
            "title": "Vet Recovery & Checkup",
            "amount_myr": 150 if _safe_int(pet.get("Health"), 1) == 2 else 280,
            "category": "Recovery",
            "intervention": {"Health": 1},
            "description": "Follow-up clinic visit, medication, and recovery monitoring.",
        })
    if _safe_int(pet.get("PhotoAmt"), 0) < 3:
        bounties.append({
            "id": "photo_pack",
            "title": "Volunteer Photo Session Kit",
            "amount_myr": 25,
            "category": "Visibility",
            "intervention": {"PhotoAmt": 4},
            "description": "Digital lighting guide & volunteer transport stipend for 4+ clear photos.",
        })
    return bounties
