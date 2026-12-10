"""
tests/test_app.py — End-to-End Integration & Unit Tests
for The Lost & Found Detective.
"""

import io
import os
import sys

import numpy as np
import pytest
from PIL import Image

# Ensure project root is importable
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import database as db
from agents.image_agent import ImageAnalysisAgent
from agents.matching_agent import MatchingAgent
from agents.verification_agent import OwnershipVerificationAgent
from app import create_app


def _make_png_bytes(color_rgb=(79, 70, 229), draw_box=True) -> io.BytesIO:
    """Create a valid in-memory PNG image for upload testing."""
    arr = np.full((120, 160, 3), 240, dtype=np.uint8)
    arr[20:100, 30:130] = color_rgb
    if draw_box:
        arr[40:80, 55:105] = (20, 25, 40)
    img = Image.fromarray(arr, mode="RGB")
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    buf.seek(0)
    return buf


@pytest.fixture
def client(tmp_path):
    db_file = str(tmp_path / "test_detective.db")
    flask_app = create_app(db_path=db_file)
    flask_app.config["TESTING"] = True
    flask_app.config["UPLOAD_DIR"] = str(tmp_path / "uploads")
    flask_app.config["STATIC_DIR"] = str(tmp_path)
    os.makedirs(flask_app.config["UPLOAD_DIR"], exist_ok=True)
    with flask_app.test_client() as test_client:
        yield test_client, flask_app


def _login(client, email, password):
    return client.post(
        "/login",
        data={"email": email, "password": password},
        follow_redirects=True,
    )


def test_home_search_and_auth_flows(client):
    c, _ = client
    res = c.get("/")
    assert res.status_code == 200
    assert b"Lost Something?" in res.data
    assert b"Let's Find It." in res.data

    # Register a new user
    res = c.post(
        "/register",
        data={
            "full_name": "Priya Patel",
            "email": "priya@university.edu",
            "phone": "555-0199",
            "password": "Password123",
            "confirm_password": "Password123",
        },
        follow_redirects=True,
    )
    assert res.status_code == 200
    assert b"Welcome to ReclaimX!" in res.data

    # Profile update
    res = c.post(
        "/profile",
        data={"full_name": "Priya S. Patel", "phone": "555-0188", "new_password": ""},
        follow_redirects=True,
    )
    assert b"Profile updated successfully." in res.data

    # Logout
    res = c.get("/logout", follow_redirects=True)
    assert b"You have been signed out." in res.data


def test_invalid_image_rejected_and_duplicate_prevented(client):
    c, _ = client
    _login(c, "alex@detective.local", "Demo@123")

    # Invalid file extension
    res = c.post(
        "/report-lost",
        data={
            "item_name": "Black Laptop",
            "category": "Electronics",
            "description": "Sleek black laptop left in lecture hall 101.",
            "event_date": "2026-12-09",
            "event_time": "10:00",
            "location": "Lecture Hall 101",
            "identifying_info": "Dell XPS matte black with penguin sticker",
            "image": (io.BytesIO(b"not an image"), "malware.exe"),
        },
        content_type="multipart/form-data",
        follow_redirects=True,
    )
    assert b"Unsupported file format" in res.data

    # Valid submission
    res = c.post(
        "/report-lost",
        data={
            "item_name": "Black Laptop",
            "category": "Electronics",
            "description": "Sleek black laptop left in lecture hall 101.",
            "event_date": "2026-12-09",
            "event_time": "10:00",
            "location": "Lecture Hall 101",
            "identifying_info": "Dell XPS matte black with penguin sticker",
            "image": (_make_png_bytes((40, 40, 50)), "laptop.png"),
        },
        content_type="multipart/form-data",
        follow_redirects=True,
    )
    assert res.status_code == 200
    assert b"Report submitted!" in res.data

    # Duplicate submission guard
    res = c.post(
        "/report-lost",
        data={
            "item_name": "Black Laptop",
            "category": "Electronics",
            "description": "Sleek black laptop left in lecture hall 101.",
            "event_date": "2026-12-09",
            "event_time": "10:00",
            "location": "Lecture Hall 101",
            "identifying_info": "Dell XPS matte black with penguin sticker",
        },
        content_type="multipart/form-data",
        follow_redirects=True,
    )
    assert b"already exists" in res.data


def test_full_multi_agent_matching_verification_and_notifications(client):
    c, app = client
    db_file = app.config["DB_PATH"]

    # 1. Alex reports a lost laptop with private identifying details
    _login(c, "alex@detective.local", "Demo@123")
    c.post(
        "/report-lost",
        data={
            "item_name": "Silver Dell XPS 13 Laptop",
            "category": "Electronics",
            "description": "13 inch silver ultrabook inside a navy sleeve lost at Central Library.",
            "event_date": "2026-12-09",
            "event_time": "14:00",
            "location": "Central Library 2nd Floor",
            "identifying_info": "Brand: Dell XPS 13, Color: Silver, Stickers: NASA and Python stickers, Serial 8842",
            "image": (_make_png_bytes((180, 185, 200)), "lost_laptop.png"),
        },
        content_type="multipart/form-data",
        follow_redirects=True,
    )
    c.get("/logout")

    # 2. Maya reports a matching found laptop
    _login(c, "maya@detective.local", "Demo@123")
    res = c.post(
        "/report-found",
        data={
            "item_name": "Silver Ultrabook Laptop",
            "category": "Electronics",
            "description": "Found a silver 13 inch Dell laptop in a navy sleeve at Central Library second floor.",
            "event_date": "2026-12-09",
            "event_time": "15:30",
            "location": "Central Library 2nd Floor Quiet Desk",
            "identifying_info": "Held at Central Library security desk, has NASA sticker on lid.",
            "image": (_make_png_bytes((178, 183, 198)), "found_laptop.png"),
        },
        content_type="multipart/form-data",
        follow_redirects=True,
    )
    assert res.status_code == 200
    assert b"AI Match Results" in res.data

    # Verify match was created in SQLite with real non-random score
    matches = db.get_matches(db_path=db_file)
    assert len(matches) == 1
    m = matches[0]
    assert m["overall_score"] >= 55.0
    assert m["image_score"] > 50.0
    assert m["description_score"] > 35.0
    assert m["location_score"] > 50.0
    assert m["date_score"] >= 90.0

    # Agent 4: Both Alex and Maya received notifications
    alex = db.get_user_by_email("alex@detective.local", db_file)
    maya = db.get_user_by_email("maya@detective.local", db_file)
    assert db.get_unread_notification_count(alex["id"], db_file) >= 1
    assert db.get_unread_notification_count(maya["id"], db_file) >= 1
    c.get("/logout")

    # Privacy check: Non-owner viewing item detail must NOT see Alex's private identifying_info
    res_public = c.get(f"/item/{m['lost_item_id']}")
    assert b"Serial 8842" not in res_public.data
    assert b"Private identifying details are hidden" in res_public.data

    # 3. Ownership verification: wrong answers fail, right answers succeed
    _login(c, "alex@detective.local", "Demo@123")
    res_wrong = c.post(
        f"/verify/{m['id']}",
        data={
            "question_keys": ["brand_model", "color_finish", "unique_marks", "serial_or_name"],
            "question_prompts": ["Q1", "Q2", "Q3", "Q4"],
            "answers": ["HP Pavilion", "Bright Pink", "Floral decal", "0000"],
        },
        follow_redirects=True,
    )
    assert b"did not match protected details" in res_wrong.data

    # Correct answers verify ownership and mark both items Recovered
    res_right = c.post(
        f"/verify/{m['id']}",
        data={
            "question_keys": ["brand_model", "color_finish", "unique_marks", "serial_or_name"],
            "question_prompts": ["Q1", "Q2", "Q3", "Q4"],
            "answers": ["Dell XPS 13", "Silver aluminum", "NASA and Python stickers", "8842"],
        },
        follow_redirects=True,
    )
    assert b"Ownership Verified" in res_right.data

    lost_after = db.get_item_by_id(m["lost_item_id"], db_file)
    found_after = db.get_item_by_id(m["found_item_id"], db_file)
    assert lost_after["status"] == "recovered"
    assert found_after["status"] == "recovered"


def test_search_edit_delete_weights_and_admin_demo(client):
    c, app = client
    db_file = app.config["DB_PATH"]

    # Admin login & demo data seeding
    _login(c, "admin@detective.local", "Admin@123")
    res = c.post("/admin/seed-demo", follow_redirects=True)
    assert b"clearly labeled [DEMO] items" in res.data

    # Search filtering
    res_search = c.get("/search?q=Wallet&report_type=lost&category=Wallet+%26+Keys")
    assert res_search.status_code == 200
    assert b"Brown Leather Bifold Wallet" in res_search.data

    # Update AI weights from dashboard
    res_w = c.post(
        "/dashboard/weights",
        data={
            "image_weight": "25",
            "description_weight": "45",
            "location_weight": "20",
            "date_weight": "10",
        },
        follow_redirects=True,
    )
    assert b"AI matching weights updated" in res_w.data
    weights = db.get_matching_weights(db_file)
    assert weights == {"image": 25, "description": 45, "location": 20, "date": 10}

    # Edit & Delete an item
    items = db.search_items(q="Headphones", db_path=db_file)
    assert len(items) == 1
    hid = items[0]["id"]
    res_edit = c.post(
        f"/item/{hid}/edit",
        data={
            "item_name": "[DEMO] Sony WH-1000XM5 Headphones",
            "category": "Electronics",
            "description": "Updated description for matte black Sony noise cancelling headphones.",
            "event_date": items[0]["event_date"],
            "event_time": "10:00",
            "location": "Engineering Block B",
            "identifying_info": "Tiny scratch on right earcup",
            "status": "open",
        },
        follow_redirects=True,
    )
    assert b"Report updated" in res_edit.data

    res_del = c.post(f"/item/{hid}/delete", follow_redirects=True)
    assert b"Report deleted successfully." in res_del.data
    assert db.get_item_by_id(hid, db_file) is None


def test_agent_modules_unit_checks(tmp_path):
    # Agent 1 direct check
    p1 = str(tmp_path / "img1.png")
    p2 = str(tmp_path / "img2.png")
    _make_png_bytes((50, 120, 220)).seek(0)
    Image.open(_make_png_bytes((50, 120, 220))).save(p1)
    Image.open(_make_png_bytes((220, 40, 40))).save(p2)

    img_agent = ImageAnalysisAgent()
    feat = img_agent.analyze_image(p1)
    assert feat["has_image"] is True
    assert len(feat["dominant_colors"]) == 3

    same_res = img_agent.compare_images("img1.png", "img1.png", str(tmp_path))
    diff_res = img_agent.compare_images("img1.png", "img2.png", str(tmp_path))
    assert same_res["score"] > diff_res["score"]

    # Agent 2 & Agent 3 instantiation check
    assert MatchingAgent(img_agent).confidence_for_score(78.0) == "High Confidence"
    assert OwnershipVerificationAgent().name == "Ownership Verification Agent"


def test_serverless_pure_python_vision_and_vercel_entrypoint(tmp_path):
    """Verify <10 MB Pure-Python vision/PNG fallback & Vercel api/index.py entrypoint."""
    from ai.image_similarity import (
        _pure_python_analyze,
        _pure_python_similarity,
        parse_image_dimensions_stdlib,
    )
    from demo_data import _generate_demo_image_pure_python

    png1 = str(tmp_path / "pure_laptop1.png")
    png2 = str(tmp_path / "pure_laptop2.png")
    png3 = str(tmp_path / "pure_wallet.png")
    _generate_demo_image_pure_python(png1, "laptop", (185, 190, 200), (99, 102, 241))
    _generate_demo_image_pure_python(png2, "laptop", (180, 186, 196), (105, 98, 235))
    _generate_demo_image_pure_python(png3, "wallet", (42, 68, 112), (180, 140, 90))

    with open(png1, "rb") as f:
        meta = parse_image_dimensions_stdlib(f.read())
    assert meta == (210, 160, "PNG")
    assert parse_image_dimensions_stdlib(b"not-an-image") is None

    feat = _pure_python_analyze(png1)
    assert feat["has_image"] is True
    assert len(feat["dominant_colors"]) >= 1

    sim_laptops = _pure_python_similarity(png1, png2)
    sim_diff = _pure_python_similarity(png1, png3)
    assert sim_laptops["score"] > sim_diff["score"]
    assert sim_laptops["score"] >= 80.0

    # Verify Vercel entrypoint imports app cleanly
    import api.index as vercel_entry
    assert vercel_entry.app is not None


