"""Build compact, non-PII production seed files in app/backend/seed/ from real Kaggle data.

Actions:
  - Samples 300 real listings across species, urgency tiers, and Malaysian states.
  - Scrubs potential PII (phone numbers, emails, URLs) from free-text descriptions.
  - Maps real RescuerIDs to anonymized display names and aligns each pet's State
    strictly with its rescuer/shelter home state so there is zero state mismatch.
  - Copies BreedLabels.csv & StateLabels.csv for accurate real breed/state names.
"""

from __future__ import annotations

import json
import re
import shutil
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
SEED_DIR = ROOT / "app" / "backend" / "seed"

EMAIL_RE = re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+")
PHONE_RE = re.compile(r"(?:\+?6?0[\s\-]?\d{1,2}[\s\-]?\d{3,4}[\s\-]?\d{3,4}|\b\d{3}[\s\-]\d{3,4}[\s\-]?\d{4}\b|\b\d{9,11}\b)")
URL_RE = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)


def scrub_pii(text: object) -> str:
    if not isinstance(text, str):
        return ""
    s = EMAIL_RE.sub("[contact removed]", text)
    s = URL_RE.sub("[link removed]", s)
    s = PHONE_RE.sub("[phone removed]", s)
    return re.sub(r"\s+", " ", s).strip()[:420]


def main() -> None:
    SEED_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(RAW_DIR / "adoption_train.csv")
    state_df = pd.read_csv(RAW_DIR / "StateLabels.csv")
    state_map = dict(zip(state_df["StateID"].astype(int), state_df["StateName"].astype(str)))

    # Identify listing volume per real RescuerID to classify tiers realistically
    rescuer_counts = df["RescuerID"].value_counts()

    # Stratified sample across AdoptionSpeed to showcase rich urgency variety
    parts = []
    for spd, frac_n in [(4, 110), (3, 70), (2, 55), (1, 45), (0, 20)]:
        sub = df[df["AdoptionSpeed"] == spd]
        parts.append(sub.sample(n=min(frac_n, len(sub)), random_state=42))
    sample = pd.concat(parts, ignore_index=True).drop_duplicates(subset=["PetID"]).reset_index(drop=True)

    # Align each rescuer's home State strictly to their modal State across the full dataset
    rescuer_home_state = (
        df.groupby("RescuerID")["State"]
        .agg(lambda s: int(s.mode().iloc[0]))
        .to_dict()
    )

    shelters = []
    seen_rids: dict[str, int] = {}
    aligned_states = []
    clean_descs = []

    for _, row in sample.iterrows():
        rid = str(row["RescuerID"])
        home_code = int(rescuer_home_state.get(rid, int(row["State"])))
        home_name = state_map.get(home_code, "Selangor")
        aligned_states.append(home_code)
        clean_descs.append(scrub_pii(row.get("Description", "")))

        if rid not in seen_rids:
            idx = len(seen_rids) + 1
            seen_rids[rid] = idx
            vol = int(rescuer_counts.get(rid, 1))
            if vol >= 80:
                tier = "Verified Shelter"
                verified = True
                cap = 12000
                name = f"Partner Shelter #{idx:02d} ({home_name})"
            elif vol >= 20:
                tier = "Verified Rescue Group"
                verified = True
                cap = 6000
                name = f"Rescue Group #{idx:02d} ({home_name})"
            else:
                tier = "Individual Rescuer"
                verified = bool(vol >= 5)
                cap = 2000 if verified else 1200
                name = f"Community Rescuer #{idx:03d}"
            shelters.append({
                "RescuerID": rid,
                "name": name,
                "tier": tier,
                "state": home_name,
                "monthly_cap_myr": cap,
                "verified": verified,
            })

    # Clean names slightly (no email/phone leakage)
    sample["Description"] = clean_descs
    sample["Name"] = sample["Name"].fillna("").astype(str).apply(lambda x: scrub_pii(x)[:40])
    sample["State"] = aligned_states

    # Save compact seed files
    sample.to_csv(SEED_DIR / "adoption_train.csv", index=False)
    with open(SEED_DIR / "shelters_seed.json", "w", encoding="utf-8") as f:
        json.dump(shelters, f, indent=2)

    shutil.copy2(RAW_DIR / "BreedLabels.csv", SEED_DIR / "BreedLabels.csv")
    shutil.copy2(RAW_DIR / "StateLabels.csv", SEED_DIR / "StateLabels.csv")

    print(f"Prepared real non-PII seed in {SEED_DIR}:")
    print(f"  adoption_train.csv:  {sample.shape} ({(SEED_DIR / 'adoption_train.csv').stat().st_size / 1024:.1f} KB)")
    print(f"  shelters_seed.json:  {len(shelters)} entities ({(SEED_DIR / 'shelters_seed.json').stat().st_size / 1024:.1f} KB)")
    # Verify 100% state alignment
    sh_state = {s["RescuerID"]: s["state"] for s in shelters}
    mismatches = sum(
        1 for _, r in sample.iterrows()
        if state_map.get(int(r["State"]), "Selangor") != sh_state[str(r["RescuerID"])]
    )
    print(f"  State alignment mismatches: {mismatches} (expected 0)")


if __name__ == "__main__":
    main()
