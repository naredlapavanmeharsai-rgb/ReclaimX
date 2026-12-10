"""
demo_data.py — Clearly Labeled Demo Dataset Generator for Evaluation & Testing.

Generates realistic lost & found pairs along with clean OpenCV-rendered PNG
sample images in static/uploads/ so computer vision (HSV + ORB + CLIP) and
NLP matching run on genuine data without any hardcoded fake scores.
"""

import os
import uuid
from datetime import date, timedelta

import cv2
import numpy as np

import database as db
from agents.workflow import workflow


def _generate_demo_image(upload_dir: str, kind: str, bg_bgr, accent_bgr, label: str) -> str:
    """Create a realistic synthetic item illustration PNG for reproducible CV testing."""
    os.makedirs(upload_dir, exist_ok=True)
    canvas = np.full((320, 420, 3), 242, dtype=np.uint8)

    if kind == "laptop":
        cv2.rectangle(canvas, (70, 55), (350, 235), bg_bgr, -1)
        cv2.rectangle(canvas, (84, 69), (336, 221), (32, 41, 58), -1)
        cv2.circle(canvas, (210, 145), 26, accent_bgr, -1)
        cv2.rectangle(canvas, (48, 238), (372, 262), bg_bgr, -1)
    elif kind == "wallet":
        cv2.rectangle(canvas, (90, 90), (330, 240), bg_bgr, -1)
        cv2.rectangle(canvas, (90, 90), (330, 240), accent_bgr, 3)
        cv2.line(canvas, (90, 140), (330, 140), accent_bgr, 2)
        cv2.circle(canvas, (295, 165), 10, accent_bgr, -1)
    elif kind == "headphones":
        cv2.ellipse(canvas, (210, 165), (90, 95), 0, 180, 360, bg_bgr, 16)
        cv2.ellipse(canvas, (122, 185), (24, 38), 0, 0, 360, accent_bgr, -1)
        cv2.ellipse(canvas, (298, 185), (24, 38), 0, 0, 360, accent_bgr, -1)
    else:
        cv2.rectangle(canvas, (105, 65), (315, 255), bg_bgr, -1)
        cv2.circle(canvas, (210, 145), 35, accent_bgr, -1)

    cv2.putText(
        canvas,
        label,
        (16, 302),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (71, 85, 105),
        1,
        cv2.LINE_AA,
    )

    filename = f"demo_{uuid.uuid4().hex[:10]}.png"
    abs_path = os.path.join(upload_dir, filename)
    cv2.imwrite(abs_path, canvas)
    return f"uploads/{filename}"


def seed_demo_dataset(static_dir: str, db_path: str = db.DEFAULT_DB_PATH) -> int:
    """
    Insert clearly labeled demo lost & found items and run the 4-Agent AI workflow.
    Returns the number of new demo items created.
    """
    alex = db.get_user_by_email("alex@detective.local", db_path)
    maya = db.get_user_by_email("maya@detective.local", db_path)
    if not alex or not maya:
        return 0

    upload_dir = os.path.join(static_dir, "uploads")
    today = date.today()
    d_yesterday = (today - timedelta(days=1)).strftime("%Y-%m-%d")
    d_today = today.strftime("%Y-%m-%d")
    d_3days = (today - timedelta(days=3)).strftime("%Y-%m-%d")

    demo_specs = [
        {
            "user_id": alex["id"],
            "report_type": "lost",
            "item_name": "[DEMO] Silver Dell XPS 13 Laptop",
            "category": "Electronics",
            "description": "13-inch silver aluminum ultrabook laptop inside a dark navy sleeve. Left near study tables.",
            "identifying_info": "Brand: Dell XPS 13, Color: Silver, Stickers: NASA and Python stickers on lid, Serial ending 8842",
            "location": "Central Library - 2nd Floor",
            "event_date": d_yesterday,
            "event_time": "14:30",
            "img": ("laptop", (185, 190, 200), (99, 102, 241), "DEMO LOST: Silver Laptop"),
        },
        {
            "user_id": maya["id"],
            "report_type": "found",
            "item_name": "[DEMO] Silver Ultrabook Laptop in Sleeve",
            "category": "Electronics",
            "description": "Found a 13-inch silver Dell laptop in a navy protective sleeve on the library second floor quiet desk.",
            "identifying_info": "Turned in at Central Library Security Desk. Has two tech/space stickers on top lid.",
            "location": "Central Library 2nd Floor Quiet Zone",
            "event_date": d_yesterday,
            "event_time": "16:00",
            "img": ("laptop", (180, 186, 196), (105, 98, 235), "DEMO FOUND: Silver Laptop"),
        },
        {
            "user_id": alex["id"],
            "report_type": "lost",
            "item_name": "[DEMO] Brown Leather Bifold Wallet",
            "category": "Wallet & Keys",
            "description": "Dark brown leather wallet with student ID and transit pass inside.",
            "identifying_info": "Brand: Fossil, Color: Dark brown leather, Contents: University ID for Alex Rivera and blue metro card",
            "location": "Student Union Cafeteria",
            "event_date": d_3days,
            "event_time": "12:15",
            "img": ("wallet", (42, 68, 112), (180, 140, 90), "DEMO LOST: Leather Wallet"),
        },
        {
            "user_id": maya["id"],
            "report_type": "found",
            "item_name": "[DEMO] Dark Brown Leather Wallet",
            "category": "Wallet & Keys",
            "description": "Found a brown Fossil leather wallet under a table near the cafeteria coffee counter.",
            "identifying_info": "Kept with Student Union Lost & Found desk. Contains campus ID and blue transit card.",
            "location": "Student Union Cafeteria Counter",
            "event_date": d_3days,
            "event_time": "13:00",
            "img": ("wallet", (45, 72, 115), (175, 138, 88), "DEMO FOUND: Leather Wallet"),
        },
        {
            "user_id": maya["id"],
            "report_type": "lost",
            "item_name": "[DEMO] Matte Black Wireless Headphones",
            "category": "Electronics",
            "description": "Over-ear noise-cancelling black headphones with subtle purple LED ring.",
            "identifying_info": "Brand: Sony WH-1000XM5, Color: Matte black, Mark: Tiny scratch on right earcup",
            "location": "Engineering Block A",
            "event_date": d_today,
            "event_time": "09:45",
            "img": ("headphones", (35, 38, 46), (139, 92, 246), "DEMO LOST: Black Headphones"),
        },
    ]

    created_ids = []
    for spec in demo_specs:
        existing = db.find_duplicate_item(
            spec["user_id"],
            spec["report_type"],
            spec["item_name"],
            spec["location"],
            spec["event_date"],
            db_path=db_path,
        )
        if existing:
            continue

        rel_img = _generate_demo_image(upload_dir, *spec["img"])
        abs_img = os.path.join(static_dir, rel_img)
        visual_features = workflow.analyze_uploaded_image(abs_img)
        item_id = db.create_item(
            user_id=spec["user_id"],
            report_type=spec["report_type"],
            item_name=spec["item_name"],
            category=spec["category"],
            description=spec["description"],
            identifying_info=spec["identifying_info"],
            image_path=rel_img,
            visual_features=visual_features,
            location=spec["location"],
            event_date=spec["event_date"],
            event_time=spec["event_time"],
            is_demo=1,
            db_path=db_path,
        )
        created_ids.append(item_id)

    for iid in created_ids:
        workflow.process_report_matches(iid, static_dir=static_dir, db_path=db_path)

    return len(created_ids)

