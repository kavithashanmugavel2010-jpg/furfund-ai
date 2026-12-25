"""Generate schema-matched synthetic PetFinder.my datasets in ./data/raw/.

These files are fallback synthetic datasets mirroring the exact column schemas
and domain distributions of:
  1. PetFinder.my Adoption Prediction (adoption_train.csv)
  2. PetFinder.my Pawpularity Contest (pawpularity_train.csv + pawpularity_images/)
  3. Simulated shelter/rescuer directory & checkout seed (shelters_seed.json)

Zero scraping is performed. Swap in real Kaggle competition CSVs/images into
./data/raw/ to retrain with zero code changes in the notebook.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import numpy as np
import pandas as pd
import cv2

RNG = np.random.default_rng(42)
RAW_DIR = Path("data/raw")
IMG_DIR = RAW_DIR / "pawpularity_images"

# Malaysian state IDs matching PetFinder.my convention
STATE_IDS = [
    (41326, "Selangor", 0.30),
    (41401, "Kuala Lumpur", 0.22),
    (41327, "Pulau Pinang", 0.12),
    (41325, "Johor", 0.11),
    (41324, "Melaka", 0.05),
    (41330, "Perak", 0.06),
    (41332, "Negeri Sembilan", 0.04),
    (41336, "Kedah", 0.03),
    (41335, "Pahang", 0.03),
    (41342, "Sarawak", 0.02),
    (41345, "Sabah", 0.02),
]

PET_NAMES = [
    "Milo", "Kopi", "Teh", "Luna", "Buddy", "Coco", "Oreo", "Ginger", "Simba",
    "Bella", "Nala", "Loki", "Pepper", "Biscuit", "Mochi", "Chai", "Tofu",
    "Comel", "Hitam", "Putih", "Belang", "Kiko", "Max", "Daisy", "Lucky",
    "Shadow", "Pebble", "Peanut", "Brownie", "Sunny", "Marble", "Yuki", "Kai",
    "Mittens", "Socks", "Pudding", "Cinnamon", "Pandan", "Santan", "Boba",
]

DESC_SNIPPETS_GOOD = [
    "Sweet and affectionate rescue looking for a loving indoor home.",
    "Litter trained, playful with kids, and loves evening cuddles.",
    "Rescued near a neighborhood market; fully vetted and gentle natured.",
    "Friendly personality, walks well on leash, gets along with calm pets.",
    "Active, curious, and eager to bond with a patient adopter.",
    "Vet-checked, dewormed, and ready for immediate adoption.",
]

DESC_SNIPPETS_PLAIN = [
    "Found stray. Needs home urgently.",
    "Good boy. Call for viewing.",
    "Looking for adopter in KL area.",
    "Rescued recently, still shy.",
    "Healthy pet, free adoption with contract.",
]


def _make_description(row: dict, rng: np.random.Generator) -> str:
    roll = rng.random()
    if roll < 0.08:
        return ""  # realistic missing description edge case
    parts = []
    if rng.random() < 0.65:
        parts.append(str(rng.choice(DESC_SNIPPETS_GOOD)))
        if row["Vaccinated"] == 1:
            parts.append("Already vaccinated with updated health card.")
        if row["Sterilized"] == 1:
            parts.append("Neutered/spayed to support responsible ownership.")
        if row["Health"] > 1:
            parts.append("Currently recovering well and needs continued care.")
        if row["Quantity"] > 1:
            parts.append(f"Bonded litter of {row['Quantity']} looking for homes.")
    else:
        parts.append(str(rng.choice(DESC_SNIPPETS_PLAIN)))
    return " ".join(parts)


def generate_adoption_dataset(n_rows: int = 6000) -> tuple[pd.DataFrame, list[dict]]:
    # Build skewed rescuer pool: 18 shelters (heavy volume) + 320 solo rescuers
    shelter_names = [
        "SPCA Selangor", "PAWS Animal Welfare", "Hope Rescue KL",
        "Penang Fur Haven", "Johor Stray Care", "MyPetsHaven Rescue",
        "S.I. Home Shelter", "Melaka Paws Sanctuary", "Ipoh Second Chance",
        "Klang Valley Tails", "Seremban Whiskers", "Alor Setar Paws",
        "Kuantan Stray Friends", "Kuching Kindred Paws", "KK Animal Aid",
        "Subang Fur Collective", "Bangsar Cat Sanctuary", "Cyberjaya Rescue Hub",
    ]
    rescuers = []
    for i, sname in enumerate(shelter_names):
        rid = f"SH{i:04d}_{sname[:3].upper()}"
        rescuers.append({
            "RescuerID": rid,
            "name": sname,
            "tier": "Verified Shelter" if i < 12 else "Verified Rescue Group",
            "state": STATE_IDS[i % len(STATE_IDS)][1],
            "monthly_cap_myr": int(RNG.choice([6000, 8000, 12000, 15000])),
            "verified": True,
            "weight": float(RNG.uniform(45, 130)),
        })
    for i in range(320):
        rid = f"IR{i:05d}"
        rescuers.append({
            "RescuerID": rid,
            "name": f"Community Rescuer #{i + 1:03d}",
            "tier": "Individual Rescuer",
            "state": str(RNG.choice([s[1] for s in STATE_IDS], p=[s[2] for s in STATE_IDS])),
            "monthly_cap_myr": int(RNG.choice([1200, 1800, 2500])),
            "verified": bool(RNG.random() < 0.72),
            "weight": float(RNG.lognormal(mean=0.9, sigma=0.75)),
        })

    r_ids = [r["RescuerID"] for r in rescuers]
    r_weights = np.array([r["weight"] for r in rescuers], dtype=float)
    r_probs = r_weights / r_weights.sum()
    rescuer_tier_map = {r["RescuerID"]: r["tier"] for r in rescuers}

    state_vals = [s[0] for s in STATE_IDS]
    state_probs = [s[2] for s in STATE_IDS]

    rows = []
    for idx in range(n_rows):
        pet_type = int(RNG.choice([1, 2], p=[0.52, 0.48]))  # 1=Dog, 2=Cat
        # Skewed age in months, with realistic extreme ages (e.g., 120-216 months)
        age_roll = RNG.random()
        if age_roll < 0.42:
            age = int(RNG.integers(1, 6))
        elif age_roll < 0.72:
            age = int(RNG.integers(6, 18))
        elif age_roll < 0.94:
            age = int(RNG.integers(18, 84))
        else:
            age = int(RNG.integers(84, 210))

        # Breeds: 307=Mixed Breed (Dog), 266=DLH/DSH (Cat), 265=DSH, others popular breeds
        if pet_type == 1:
            breed1 = int(RNG.choice([307, 109, 179, 205, 195, 128, 76, 305], p=[0.58, 0.08, 0.07, 0.07, 0.06, 0.05, 0.05, 0.04]))
            breed2 = int(RNG.choice([0, 307, 109, 205], p=[0.74, 0.14, 0.06, 0.06]))
        else:
            breed1 = int(RNG.choice([266, 265, 299, 292, 285, 254, 247, 264], p=[0.46, 0.22, 0.08, 0.07, 0.05, 0.05, 0.04, 0.03]))
            breed2 = int(RNG.choice([0, 266, 265, 299], p=[0.76, 0.12, 0.07, 0.05]))

        gender = int(RNG.choice([1, 2, 3], p=[0.39, 0.47, 0.14]))  # 1=Male, 2=Female, 3=Mixed
        quantity = 1 if gender != 3 else int(RNG.choice([2, 3, 4, 5, 6, 8], p=[0.42, 0.24, 0.15, 0.10, 0.06, 0.03]))
        if gender != 3 and RNG.random() < 0.09:
            quantity = int(RNG.choice([2, 3, 4], p=[0.60, 0.28, 0.12]))

        color1 = int(RNG.choice([1, 2, 3, 4, 5, 6, 7], p=[0.24, 0.22, 0.16, 0.10, 0.09, 0.10, 0.09]))
        color2 = int(RNG.choice([0, 1, 2, 3, 4, 5, 6, 7], p=[0.35, 0.12, 0.13, 0.09, 0.08, 0.08, 0.08, 0.07]))
        color3 = int(RNG.choice([0, 1, 2, 7], p=[0.72, 0.10, 0.10, 0.08]))
        maturity = int(RNG.choice([1, 2, 3, 4], p=[0.22, 0.62, 0.14, 0.02]))
        fur = int(RNG.choice([1, 2, 3], p=[0.57, 0.35, 0.08]))

        vaccinated = int(RNG.choice([1, 2, 3], p=[0.40, 0.48, 0.12]))
        dewormed = int(RNG.choice([1, 2, 3], p=[0.56, 0.33, 0.11]))
        sterilized = int(RNG.choice([1, 2, 3], p=[0.23, 0.65, 0.12]))
        health = int(RNG.choice([1, 2, 3], p=[0.90, 0.085, 0.015]))

        fee_roll = RNG.random()
        if fee_roll < 0.80:
            fee = 0
        elif fee_roll < 0.94:
            fee = int(RNG.choice([50, 80, 100, 150, 200, 250]))
        else:
            fee = int(RNG.choice([300, 400, 500, 800, 1200]))

        state = int(RNG.choice(state_vals, p=state_probs))
        rid = str(RNG.choice(r_ids, p=r_probs))
        tier = rescuer_tier_map[rid]

        photo_amt = int(np.clip(RNG.poisson(3.6 if tier != "Individual Rescuer" else 2.5), 0, 20))
        if RNG.random() < 0.06:
            photo_amt = 0
        video_amt = int(RNG.choice([0, 1, 2], p=[0.92, 0.065, 0.015]))

        name = "" if RNG.random() < 0.11 else (
            f"{RNG.choice(PET_NAMES)}" if RNG.random() < 0.72 else f"{RNG.choice(PET_NAMES)} & Friends"
        )

        # Latent adoption delay score (higher => slower adoption / higher AdoptionSpeed)
        # Positive weights increase wait time; negative weights speed up adoption.
        rescuer_effect = -0.35 if tier == "Verified Shelter" else (-0.18 if tier == "Verified Rescue Group" else 0.18)
        # Add deterministic hash-based rescuer unmeasured effect so group CV genuinely matters
        rid_seed = (sum(ord(c) for c in rid) % 19 - 9) / 15.0

        latent = 1.48
        latent += 0.58 * np.log1p(age) / 3.2          # older pets wait much longer
        latent += 0.28 if pet_type == 1 else -0.10     # dogs slightly slower than cats in urban MY
        latent += 0.34 if breed1 in (307, 266) else -0.45  # mixed/local breeds wait longer
        latent += 0.42 if vaccinated == 2 else (0.28 if vaccinated == 3 else -0.22)
        latent += 0.25 if dewormed == 2 else (0.16 if dewormed == 3 else -0.12)
        latent += 0.48 if sterilized == 2 else (0.22 if sterilized == 3 else -0.30)
        latent += 0.0 if health == 1 else (0.65 if health == 2 else 1.25)
        latent += 0.18 * np.log1p(quantity)
        latent += 0.0014 * min(fee, 600)
        latent += -0.42 if photo_amt >= 4 else (-0.22 if photo_amt >= 2 else 0.58)
        latent += -0.18 if video_amt >= 1 else 0.0
        latent += 0.22 if fur == 1 else (-0.18 if fur == 3 else 0.0)
        latent += 0.14 if maturity == 3 else (-0.14 if maturity == 1 else 0.0)
        latent += 0.16 if color1 == 1 else 0.0  # mild black-pet bias documented in literature
        latent += rescuer_effect + rid_seed

        row = {
            "Type": pet_type,
            "Name": name,
            "Age": age,
            "Breed1": breed1,
            "Breed2": breed2,
            "Gender": gender,
            "Color1": color1,
            "Color2": color2,
            "Color3": color3,
            "MaturitySize": maturity,
            "FurLength": fur,
            "Vaccinated": vaccinated,
            "Dewormed": dewormed,
            "Sterilized": sterilized,
            "Health": health,
            "Quantity": quantity,
            "Fee": fee,
            "State": state,
            "RescuerID": rid,
            "VideoAmt": video_amt,
            "Description": "",
            "PetID": f"PF{idx:06d}",
            "PhotoAmt": photo_amt,
        }
        desc = _make_description(row, RNG)
        row["Description"] = desc
        # Rich description speeds up adoption slightly
        if len(desc) == 0:
            latent += 0.45
        elif len(desc) > 100:
            latent -= 0.26

        # Realistic noise so CV is honest and not artificially near-perfect
        noisy = latent + RNG.normal(0, 0.92)
        if noisy < 0.35:
            speed = 0
        elif noisy < 1.38:
            speed = 1
        elif noisy < 2.28:
            speed = 2
        elif noisy < 3.05:
            speed = 3
        else:
            speed = 4
        row["AdoptionSpeed"] = int(speed)
        rows.append(row)

    df = pd.DataFrame(rows)
    # Strip internal weight from shelters metadata
    shelters_meta = [
        {k: v for k, v in r.items() if k != "weight"} for r in rescuers
    ]
    return df, shelters_meta


def _synthesize_pet_image(
    width: int,
    height: int,
    brightness_target: float,
    blur_flag: int,
    near_flag: int,
    eyes_flag: int,
    face_flag: int,
    focus_flag: int,
    occlusion_flag: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Create a lightweight synthetic RGB photo reflecting composition cues."""
    bg_val = int(np.clip(brightness_target + rng.normal(0, 18), 25, 235))
    img = np.full((height, width, 3), bg_val, dtype=np.float32)

    # Subtle background gradient/texture
    y_grad = np.linspace(-18, 18, height)[:, None, None]
    x_grad = np.linspace(-12, 12, width)[None, :, None]
    img += y_grad + x_grad
    img += rng.normal(0, 6.0, img.shape)
    img = np.clip(img, 0, 255).astype(np.uint8)

    # Pet silhouette (warm fur tone contrasting with background)
    fur_palette = [
        (60, 110, 175),   # golden/orange (BGR)
        (45, 55, 70),     # dark charcoal
        (210, 215, 222),  # cream/white
        (80, 105, 135),   # tabby brown
        (135, 138, 142),  # silver grey
    ]
    fur = fur_palette[int(rng.integers(0, len(fur_palette)))]

    cx = width // 2 if focus_flag else int(width * rng.uniform(0.28, 0.72))
    cy = height // 2 if focus_flag else int(height * rng.uniform(0.32, 0.70))
    scale = rng.uniform(0.28, 0.38) if near_flag else rng.uniform(0.16, 0.25)
    rx = max(12, int(min(width, height) * scale))
    ry = max(12, int(min(width, height) * scale * 0.92))

    # Draw ears
    ear_color = (max(0, fur[0] - 20), max(0, fur[1] - 20), max(0, fur[2] - 20))
    cv2.ellipse(img, (cx - int(rx * 0.6), cy - int(ry * 0.85)), (int(rx * 0.30), int(ry * 0.45)), -20, 0, 360, ear_color, -1)
    cv2.ellipse(img, (cx + int(rx * 0.6), cy - int(ry * 0.85)), (int(rx * 0.30), int(ry * 0.45)), 20, 0, 360, ear_color, -1)

    # Draw head/body
    if face_flag:
        cv2.ellipse(img, (cx, cy), (rx, ry), 0, 0, 360, fur, -1)
        # Fur texture lines for sharpness signal
        for _ in range(18):
            ang = rng.uniform(0, 2 * np.pi)
            r0 = rng.uniform(0.3, 0.8)
            p1 = (int(cx + np.cos(ang) * rx * r0), int(cy + np.sin(ang) * ry * r0))
            p2 = (int(cx + np.cos(ang) * rx * min(0.98, r0 + 0.22)), int(cy + np.sin(ang) * ry * min(0.98, r0 + 0.22)))
            cv2.line(img, p1, p2, ear_color, 1)

    # Eyes
    if eyes_flag:
        ey = cy - int(ry * 0.16)
        ex_off = int(rx * 0.36)
        eye_r = max(2, int(rx * 0.15))
        cv2.circle(img, (cx - ex_off, ey), eye_r, (20, 20, 25), -1)
        cv2.circle(img, (cx + ex_off, ey), eye_r, (20, 20, 25), -1)
        cv2.circle(img, (cx - ex_off - 1, ey - 1), max(1, eye_r // 3), (245, 245, 245), -1)
        cv2.circle(img, (cx + ex_off - 1, ey - 1), max(1, eye_r // 3), (245, 245, 245), -1)

    # Nose
    cv2.circle(img, (cx, cy + int(ry * 0.18)), max(2, int(rx * 0.11)), (50, 50, 90), -1)

    # Occlusion bar
    if occlusion_flag:
        cv2.rectangle(img, (0, int(height * 0.55)), (int(width * 0.48), height), (35, 35, 40), -1)

    # Blur effect if Blur==1
    if blur_flag:
        k = int(rng.choice([7, 9, 11]))
        img = cv2.GaussianBlur(img, (k, k), 0)
    else:
        # Crisp micro-sharpen
        kernel = np.array([[0, -0.3, 0], [-0.3, 2.2, -0.3], [0, -0.3, 0]], dtype=np.float32)
        img = np.clip(cv2.filter2D(img, -1, kernel), 0, 255).astype(np.uint8)

    return img


def generate_pawpularity_dataset(n_rows: int = 1600) -> pd.DataFrame:
    IMG_DIR.mkdir(parents=True, exist_ok=True)
    rows = []
    aspect_choices = [(160, 120), (120, 160), (144, 144), (160, 96), (112, 168)]
    aspect_probs = [0.32, 0.28, 0.22, 0.10, 0.08]

    for idx in range(n_rows):
        img_id = f"paw_{idx:05d}"
        focus = int(RNG.random() < 0.72)
        eyes = int(RNG.random() < 0.74)
        face = int(RNG.random() < 0.88)
        near = int(RNG.random() < 0.50)
        action = int(RNG.random() < 0.08)
        accessory = int(RNG.random() < 0.08)
        group = int(RNG.random() < 0.13)
        collage = int(RNG.random() < 0.05)
        human = int(RNG.random() < 0.16)
        occlusion = int(RNG.random() < 0.17)
        info = int(RNG.random() < 0.06)
        blur = int(RNG.random() < 0.10)

        w, h = aspect_choices[int(RNG.choice(len(aspect_choices), p=aspect_probs))]
        # Good lighting centers around 125-170; overly dark/bright hurts appeal slightly
        bright_target = float(np.clip(RNG.normal(136, 42), 38, 225))
        img = _synthesize_pet_image(w, h, bright_target, blur, near, eyes, face, focus, occlusion, RNG)
        cv2.imwrite(str(IMG_DIR / f"{img_id}.jpg"), img, [int(cv2.IMWRITE_JPEG_QUALITY), 82])

        # Compute true image stats directly to blend realistic signal into Pawpularity
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        mean_bright = float(gray.mean())
        lap_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
        bright_penalty = -abs(mean_bright - 142.0) / 14.0
        sharp_bonus = min(lap_var, 400.0) / 45.0

        paw = 29.0
        paw += 4.2 * focus + 5.5 * eyes + 3.2 * face + 2.8 * near
        paw += 2.6 * action + 2.8 * accessory + 2.0 * group
        paw += -4.5 * collage + -1.8 * human + -4.2 * occlusion + -5.0 * info + -8.0 * blur
        paw += bright_penalty * 0.8 + sharp_bonus * 0.7
        paw += 2.2 if abs(w / h - 1.0) <= 0.35 else -2.2
        # Realistic variance comparable to Kaggle Pawpularity (std ~20)
        paw += float(RNG.normal(0, 18.2))
        paw = int(np.clip(round(paw), 1, 100))

        rows.append({
            "Id": img_id,
            "Subject Focus": focus,
            "Eyes": eyes,
            "Face": face,
            "Near": near,
            "Action": action,
            "Accessory": accessory,
            "Group": group,
            "Collage": collage,
            "Human": human,
            "Occlusion": occlusion,
            "Info": info,
            "Blur": blur,
            "Pawpularity": paw,
        })

    return pd.DataFrame(rows)


def main() -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    print("Generating synthetic Adoption Prediction dataset (6,000 rows)...")
    adoption_df, shelters_meta = generate_adoption_dataset(6000)
    adoption_df.to_csv(RAW_DIR / "adoption_train.csv", index=False)

    print("Generating synthetic Pawpularity dataset (1,600 rows + images)...")
    paw_df = generate_pawpularity_dataset(1600)
    paw_df.to_csv(RAW_DIR / "pawpularity_train.csv", index=False)

    with open(RAW_DIR / "shelters_seed.json", "w", encoding="utf-8") as f:
        json.dump(shelters_meta, f, indent=2)

    print(f"Done!")
    print(f"  adoption_train.csv:   {adoption_df.shape}, rescuers={adoption_df['RescuerID'].nunique()}")
    print(f"  pawpularity_train.csv: {paw_df.shape}, images={len(list(IMG_DIR.glob('*.jpg')))}")
    print(f"  shelters_seed.json:   {len(shelters_meta)} entities")
    print("AdoptionSpeed distribution:")
    print(adoption_df["AdoptionSpeed"].value_counts().sort_index().to_dict())
    print("Pawpularity summary:", paw_df["Pawpularity"].describe().round(2).to_dict())


if __name__ == "__main__":
    main()
