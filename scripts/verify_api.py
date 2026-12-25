"""End-to-end API & edge-case verification for FurFund AI.

Usage:
  python scripts/verify_api.py                            # in-process TestClient
  python scripts/verify_api.py --base-url http://127.0.0.1:7860  # live server check
"""

from __future__ import annotations

import argparse
import io
import sys
from pathlib import Path

import cv2
import httpx
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def make_jpeg(w: int, h: int, color: tuple[int, int, int], blur: bool = False) -> bytes:
    img = np.full((h, w, 3), color, dtype=np.uint8)
    cv2.circle(img, (w // 2, h // 2), max(2, min(w, h) // 3), (200, 180, 120), -1)
    if blur and w >= 7 and h >= 7:
        img = cv2.GaussianBlur(img, (7, 7), 0)
    ok, buf = cv2.imencode(".jpg", img)
    assert ok
    return buf.tobytes()


def run_checks(client: httpx.Client | object) -> None:
    # 1. Health & metrics
    r = client.get("/api/health")
    assert r.status_code == 200, r.text
    h = r.json()
    assert h["models_loaded"] is True and h["feed_count"] > 0
    print("[OK] /api/health:", h)

    m = client.get("/api/metrics")
    assert m.status_code == 200
    total_kb = sum(m.json()["model_sizes_kb"].values())
    assert total_kb < 15 * 1024
    print(f"[OK] /api/metrics: total joblib size = {total_kb/1024:.2f} MB")

    # 2. Donor Feed ranking & filters
    f = client.get("/api/feed?sort_by=priority&limit=10").json()
    assert f["count"] == 10
    top_pet = f["items"][0]
    print(
        f"[OK] /api/feed top pet: {top_pet['name']} ({top_pet['pet_id']}), "
        f"urgency={top_pet['urgency_score']}, priority={top_pet['priority_score']}, "
        f"bounties={len(top_pet['bounties'])}"
    )

    # 3. Edge case: Empty bio, extreme age 216 mo, tiny 12x12 image
    tiny_jpg = make_jpeg(12, 12, (40, 40, 40), blur=False)
    res_tiny = client.post(
        "/api/studio/analyze",
        data={
            "pet_type": "1", "name": "", "age": "216", "breed1": "307",
            "vaccinated": "2", "dewormed": "2", "sterilized": "2",
            "health": "3", "quantity": "6", "fee": "1200", "photo_amt": "0",
            "description": "",
        },
        files={"photo": ("tiny.jpg", io.BytesIO(tiny_jpg), "image/jpeg")},
    )
    assert res_tiny.status_code == 200, res_tiny.text
    jt = res_tiny.json()
    assert len(jt["warnings"]) >= 3
    assert jt["photo_coach"]["appeal_score"] >= 1
    print(
        f"[OK] Edge case (extreme age/empty bio/tiny image): "
        f"urgency={jt['urgency']['urgency_score']}, photo={jt['photo_coach']['appeal_score']}, "
        f"latency={jt['total_latency_ms']} ms, warnings={len(jt['warnings'])}"
    )

    # 4. Edge case: Blurry dark photo
    blur_jpg = make_jpeg(300, 120, (30, 35, 40), blur=True)
    res_blur = client.post(
        "/api/studio/analyze",
        data={"pet_type": "2", "age": "6", "vaccinated": "1", "sterilized": "1", "description": "Sweet cat looking for home."},
        files={"photo": ("blur.jpg", io.BytesIO(blur_jpg), "image/jpeg")},
    )
    assert res_blur.status_code == 200, res_blur.text
    jb = res_blur.json()
    print(f"[OK] Blurry dark photo: appeal={jb['photo_coach']['appeal_score']}, tips={[t['title'] for t in jb['photo_coach']['tips']]}")

    # 5. Edge case: Invalid corrupted image bytes should return clean 400 (never 500)
    res_bad = client.post(
        "/api/studio/analyze",
        data={"pet_type": "1", "age": "12"},
        files={"photo": ("bad.jpg", io.BytesIO(b"not-a-real-image"), "image/jpeg")},
    )
    assert res_bad.status_code == 400, f"Expected 400, got {res_bad.status_code}"
    print("[OK] Corrupt image cleanly rejected with HTTP 400")

    # 6. Simulated checkout
    bounty = top_pet["bounties"][0]
    res_don = client.post(
        "/api/donations/simulate",
        json={
            "pet_id": top_pet["pet_id"],
            "bounty_id": bounty["id"],
            "amount_myr": float(bounty["amount_myr"]),
            "payment_method": "FPX (Maybank2u)",
            "donor_label": "Verification Bot",
        },
    )
    assert res_don.status_code == 200, res_don.text
    jd = res_don.json()
    assert abs((jd["shelter_net_myr"] + jd["platform_fee_myr"]) - jd["amount_myr"]) < 0.02
    print(f"[OK] Simulated checkout: ref={jd['tx_ref']}, net=RM {jd['shelter_net_myr']}, fee=RM {jd['platform_fee_myr']}, match=RM {jd['matched_amount_myr']}")

    # 7. Trust & Unit Economics
    t = client.get("/api/trust")
    assert t.status_code == 200 and len(t.json()["safeguards"]) == 4
    e = client.get("/api/economics?active_users=1000&conversion_rate_pct=4.5&avg_donation_myr=48")
    assert e.status_code == 200
    je = e.json()
    assert je["under_5_usd_per_1k"] is True
    print(f"[OK] Unit Economics @ 1k MAU: ${je['hosting_breakdown_usd']['cost_per_1000_users_usd']:.2f}/mo, raised=RM {je['shelter_net_myr']}, ratio=RM {je['shelter_myr_per_1_myr_infra']}/RM1")

    # 8. Static SPA serving check & API 404 guard
    root_res = client.get("/")
    assert root_res.status_code == 200 and "FurFund AI" in root_res.text
    api_miss = client.get("/api/does-not-exist")
    assert api_miss.status_code == 404, f"Expected 404 for unknown API route, got {api_miss.status_code}"
    print("[OK] Static React build served cleanly at / and unknown /api/* returns 404")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url", default="", help="Optional live server base URL (e.g. http://127.0.0.1:7860)")
    args = parser.parse_args()

    if args.base_url:
        print(f"Testing live server at {args.base_url} ...")
        with httpx.Client(base_url=args.base_url.rstrip("/"), timeout=20.0) as client:
            run_checks(client)
    else:
        from fastapi.testclient import TestClient
        from app.backend.main import app

        with TestClient(app) as client:
            run_checks(client)


if __name__ == "__main__":
    main()
