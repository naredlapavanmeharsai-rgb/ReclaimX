"""
demo_data.py — Clearly Labeled Demo Dataset Generator for Evaluation & Testing.

Generates realistic lost & found pairs along with real PNG sample images
using OpenCV when available or a Pure-Python PNG encoder in serverless <10 MB mode.
"""

import os
import struct
import uuid
import zlib
from datetime import date, timedelta

try:
    import cv2
    import numpy as np
    _CV_AVAILABLE = True
except ImportError:
    cv2 = None  # type: ignore
    np = None  # type: ignore
    _CV_AVAILABLE = False

import database as db
from agents.workflow import workflow


def _encode_png_rgb(width: int, height: int, rgb_rows: list) -> bytes:
    """Pure-Python 8-bit RGB PNG encoder using stdlib zlib & struct."""
    def chunk(ctype: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(ctype + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + ctype + data + struct.pack(">I", crc)

    raw_scanlines = bytearray()
    for row in rgb_rows:
        raw_scanlines.append(0)  # Filter type 0 (None)
        raw_scanlines.extend(row)

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    idat = zlib.compress(bytes(raw_scanlines), level=6)
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", idat) + chunk(b"IEND", b"")


def _generate_demo_image_pure_python(abs_path: str, kind: str, bg_bgr, accent_bgr) -> None:
    """Draw a synthetic PNG illustration using only Python stdlib."""
    w, h = 210, 160
    bg_rgb = (int(bg_bgr[2]), int(bg_bgr[1]), int(bg_bgr[0]))
    acc_rgb = (int(accent_bgr[2]), int(accent_bgr[1]), int(accent_bgr[0]))
    rows = [bytearray([242, 242, 242] * w) for _ in range(h)]

    def fill_rect(x0: int, y0: int, x1: int, y1: int, col: tuple) -> None:
        for y in range(max(0, y0), min(h, y1)):
            row = rows[y]
            for x in range(max(0, x0), min(w, x1)):
                idx = x * 3
                row[idx], row[idx + 1], row[idx + 2] = col

    if kind == "laptop":
        fill_rect(35, 28, 175, 118, bg_rgb)
        fill_rect(42, 35, 168, 110, (32, 41, 58))
        fill_rect(90, 60, 120, 86, acc_rgb)
        fill_rect(24, 120, 186, 132, bg_rgb)
    elif kind == "wallet":
        fill_rect(45, 45, 165, 120, bg_rgb)
        fill_rect(45, 68, 165, 72, acc_rgb)
        fill_rect(140, 78, 154, 92, acc_rgb)
    elif kind == "headphones":
        fill_rect(60, 35, 150, 50, bg_rgb)
        fill_rect(52, 50, 70, 110, acc_rgb)
        fill_rect(140, 50, 158, 110, acc_rgb)
    else:
        fill_rect(52, 32, 158, 128, bg_rgb)
        fill_rect(88, 56, 122, 92, acc_rgb)

    with open(abs_path, "wb") as f:
        f.write(_encode_png_rgb(w, h, rows))


def _generate_demo_image(upload_dir: str, kind: str, bg_bgr, accent_bgr, label: str) -> str:
    """Create a realistic synthetic item illustration PNG for reproducible CV testing."""
    os.makedirs(upload_dir, exist_ok=True)
    filename = f"demo_{uuid.uuid4().hex[:10]}.png"
    abs_path = os.path.join(upload_dir, filename)

    if not _CV_AVAILABLE:
        _generate_demo_image_pure_python(abs_path, kind, bg_bgr, accent_bgr)
        return f"uploads/{filename}"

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

    cv2.imwrite(abs_path, canvas)
    return f"uploads/{filename}"


def seed_demo_dataset(static_dir: str, upload_dir: str = "", db_path: str = db.DEFAULT_DB_PATH) -> int:
    """
    Insert clearly labeled demo lost & found items and run the 4-Agent AI workflow.
    Returns the number of new demo items created.
    """
    alex = db.get_user_by_email("alex@detective.local", db_path)
    maya = db.get_user_by_email("maya@detective.local", db_path)
    if not alex or not maya:
        return 0

    target_upload_dir = upload_dir or os.path.join(static_dir, "uploads")
    media_root = os.path.dirname(os.path.abspath(target_upload_dir))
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

        rel_img = _generate_demo_image(target_upload_dir, *spec["img"])
        filename = os.path.basename(rel_img)
        abs_img = os.path.join(target_upload_dir, filename)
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
        workflow.process_report_matches(iid, static_dir=media_root, db_path=db_path)

    return len(created_ids)
