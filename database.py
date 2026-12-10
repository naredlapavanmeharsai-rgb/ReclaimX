"""
database.py — SQLite Database Schema, Connection Manager, and Query Helpers
for The Lost & Found Detective.

Stores:
- Users (with hashed passwords and roles)
- Lost & Found Item Reports (including protected identifying_info)
- Potential AI Matches (with transparent sub-scores & overall score)
- Ownership Verification Attempts (questions, claimant answers, verdict)
- Notifications (for both lost-item owners and finders)
- App Settings (configurable AI matching weights)
"""

import json
import os
import sqlite3
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from werkzeug.security import generate_password_hash

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_DB_PATH = os.path.join(BASE_DIR, "lost_found_detective.db")

CATEGORIES = [
    "Electronics",
    "Wallet & Keys",
    "Bags & Luggage",
    "Documents & ID",
    "Jewelry & Watches",
    "Clothing & Accessories",
    "Books & Stationery",
    "Other",
]

DEFAULT_WEIGHTS = {
    "image": 40,
    "description": 30,
    "location": 20,
    "date": 10,
}


def utc_now_iso() -> str:
    """Return current UTC timestamp in ISO-8601 format."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def get_connection(db_path: str = DEFAULT_DB_PATH) -> sqlite3.Connection:
    """Open a SQLite connection with foreign keys enabled and dict-like rows."""
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    return conn


def init_db(db_path: str = DEFAULT_DB_PATH) -> None:
    """Create all database tables and seed default system settings and starter accounts."""
    conn = get_connection(db_path)
    try:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                full_name TEXT NOT NULL,
                email TEXT UNIQUE NOT NULL,
                phone TEXT DEFAULT '',
                password_hash TEXT NOT NULL,
                role TEXT NOT NULL DEFAULT 'user' CHECK(role IN ('user', 'admin')),
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS items (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL,
                report_type TEXT NOT NULL CHECK(report_type IN ('lost', 'found')),
                item_name TEXT NOT NULL,
                category TEXT NOT NULL,
                description TEXT NOT NULL,
                identifying_info TEXT DEFAULT '',
                image_path TEXT DEFAULT '',
                visual_features_json TEXT DEFAULT '{}',
                location TEXT NOT NULL,
                event_date TEXT NOT NULL,
                event_time TEXT DEFAULT '',
                status TEXT NOT NULL DEFAULT 'open' CHECK(status IN ('open', 'matched', 'recovered')),
                is_demo INTEGER NOT NULL DEFAULT 0,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS matches (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                lost_item_id INTEGER NOT NULL,
                found_item_id INTEGER NOT NULL,
                image_score REAL NOT NULL DEFAULT 0.0,
                description_score REAL NOT NULL DEFAULT 0.0,
                location_score REAL NOT NULL DEFAULT 0.0,
                date_score REAL NOT NULL DEFAULT 0.0,
                overall_score REAL NOT NULL DEFAULT 0.0,
                confidence_label TEXT NOT NULL DEFAULT 'Low Confidence',
                explanation TEXT NOT NULL DEFAULT '',
                status TEXT NOT NULL DEFAULT 'pending'
                    CHECK(status IN ('pending', 'under_review', 'verified', 'rejected')),
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                UNIQUE(lost_item_id, found_item_id),
                FOREIGN KEY (lost_item_id) REFERENCES items(id) ON DELETE CASCADE,
                FOREIGN KEY (found_item_id) REFERENCES items(id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS verifications (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                match_id INTEGER NOT NULL,
                claimant_user_id INTEGER NOT NULL,
                questions_answers_json TEXT NOT NULL,
                verification_score REAL NOT NULL DEFAULT 0.0,
                status TEXT NOT NULL DEFAULT 'needs_review'
                    CHECK(status IN ('verified', 'needs_review', 'rejected')),
                evaluator_notes TEXT NOT NULL DEFAULT '',
                reviewed_by_user_id INTEGER,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                FOREIGN KEY (match_id) REFERENCES matches(id) ON DELETE CASCADE,
                FOREIGN KEY (claimant_user_id) REFERENCES users(id) ON DELETE CASCADE,
                FOREIGN KEY (reviewed_by_user_id) REFERENCES users(id) ON DELETE SET NULL
            );

            CREATE TABLE IF NOT EXISTS notifications (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL,
                match_id INTEGER,
                title TEXT NOT NULL,
                message TEXT NOT NULL,
                is_read INTEGER NOT NULL DEFAULT 0,
                created_at TEXT NOT NULL,
                FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE,
                FOREIGN KEY (match_id) REFERENCES matches(id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS app_settings (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL
            );
            """
        )

        # Ensure default AI weights exist
        for k, v in {
            "weight_image": str(DEFAULT_WEIGHTS["image"]),
            "weight_description": str(DEFAULT_WEIGHTS["description"]),
            "weight_location": str(DEFAULT_WEIGHTS["location"]),
            "weight_date": str(DEFAULT_WEIGHTS["date"]),
        }.items():
            conn.execute(
                "INSERT OR IGNORE INTO app_settings (key, value) VALUES (?, ?)",
                (k, v),
            )

        # Seed default Admin and Demo evaluation accounts if not present
        now = utc_now_iso()
        if not conn.execute("SELECT id FROM users WHERE email = ?", ("admin@detective.local",)).fetchone():
            conn.execute(
                """
                INSERT INTO users (full_name, email, phone, password_hash, role, created_at)
                VALUES (?, ?, ?, ?, 'admin', ?)
                """,
                ("System Admin", "admin@detective.local", "+1-555-0100", generate_password_hash("Admin@123"), now),
            )

        if not conn.execute("SELECT id FROM users WHERE email = ?", ("alex@detective.local",)).fetchone():
            conn.execute(
                """
                INSERT INTO users (full_name, email, phone, password_hash, role, created_at)
                VALUES (?, ?, ?, ?, 'user', ?)
                """,
                ("Alex Rivera", "alex@detective.local", "+1-555-0142", generate_password_hash("Demo@123"), now),
            )

        if not conn.execute("SELECT id FROM users WHERE email = ?", ("maya@detective.local",)).fetchone():
            conn.execute(
                """
                INSERT INTO users (full_name, email, phone, password_hash, role, created_at)
                VALUES (?, ?, ?, ?, 'user', ?)
                """,
                ("Maya Lin", "maya@detective.local", "+1-555-0188", generate_password_hash("Demo@123"), now),
            )

        conn.commit()
    finally:
        conn.close()


# ---------------------------------------------------------------------------
# Settings Helpers
# ---------------------------------------------------------------------------
def get_matching_weights(db_path: str = DEFAULT_DB_PATH) -> Dict[str, int]:
    """Retrieve the configured AI matching weights (0-100 summing to 100)."""
    conn = get_connection(db_path)
    try:
        rows = conn.execute(
            "SELECT key, value FROM app_settings WHERE key LIKE 'weight_%'"
        ).fetchall()
        mapping = {r["key"]: int(float(r["value"])) for r in rows}
        return {
            "image": mapping.get("weight_image", DEFAULT_WEIGHTS["image"]),
            "description": mapping.get("weight_description", DEFAULT_WEIGHTS["description"]),
            "location": mapping.get("weight_location", DEFAULT_WEIGHTS["location"]),
            "date": mapping.get("weight_date", DEFAULT_WEIGHTS["date"]),
        }
    finally:
        conn.close()


def save_matching_weights(
    image: int,
    description: int,
    location: int,
    date: int,
    db_path: str = DEFAULT_DB_PATH,
) -> None:
    """Persist new AI matching weights (must sum to 100)."""
    if image + description + location + date != 100:
        raise ValueError("Matching weights must sum to exactly 100.")
    conn = get_connection(db_path)
    try:
        updates = [
            ("weight_image", str(image)),
            ("weight_description", str(description)),
            ("weight_location", str(location)),
            ("weight_date", str(date)),
        ]
        for k, v in updates:
            conn.execute(
                "INSERT INTO app_settings (key, value) VALUES (?, ?) "
                "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                (k, v),
            )
        conn.commit()
    finally:
        conn.close()


# ---------------------------------------------------------------------------
# User Helpers
# ---------------------------------------------------------------------------
def create_user(
    full_name: str,
    email: str,
    phone: str,
    password_hash: str,
    role: str = "user",
    db_path: str = DEFAULT_DB_PATH,
) -> int:
    conn = get_connection(db_path)
    try:
        cur = conn.execute(
            """
            INSERT INTO users (full_name, email, phone, password_hash, role, created_at)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (full_name.strip(), email.strip().lower(), phone.strip(), password_hash, role, utc_now_iso()),
        )
        conn.commit()
        return cur.lastrowid
    finally:
        conn.close()


def get_user_by_email(email: str, db_path: str = DEFAULT_DB_PATH) -> Optional[sqlite3.Row]:
    conn = get_connection(db_path)
    try:
        return conn.execute(
            "SELECT * FROM users WHERE email = ?", (email.strip().lower(),)
        ).fetchone()
    finally:
        conn.close()


def get_user_by_id(user_id: int, db_path: str = DEFAULT_DB_PATH) -> Optional[sqlite3.Row]:
    conn = get_connection(db_path)
    try:
        return conn.execute("SELECT * FROM users WHERE id = ?", (user_id,)).fetchone()
    finally:
        conn.close()


def update_user_profile(
    user_id: int,
    full_name: str,
    phone: str,
    password_hash: Optional[str] = None,
    db_path: str = DEFAULT_DB_PATH,
) -> None:
    conn = get_connection(db_path)
    try:
        if password_hash:
            conn.execute(
                "UPDATE users SET full_name = ?, phone = ?, password_hash = ? WHERE id = ?",
                (full_name.strip(), phone.strip(), password_hash, user_id),
            )
        else:
            conn.execute(
                "UPDATE users SET full_name = ?, phone = ? WHERE id = ?",
                (full_name.strip(), phone.strip(), user_id),
            )
        conn.commit()
    finally:
        conn.close()


# ---------------------------------------------------------------------------
# Item Report Helpers
# ---------------------------------------------------------------------------
def find_duplicate_item(
    user_id: int,
    report_type: str,
    item_name: str,
    location: str,
    event_date: str,
    db_path: str = DEFAULT_DB_PATH,
) -> Optional[sqlite3.Row]:
    """Prevent accidental duplicate submissions of the same report by the same user."""
    conn = get_connection(db_path)
    try:
        return conn.execute(
            """
            SELECT * FROM items
            WHERE user_id = ?
              AND report_type = ?
              AND LOWER(TRIM(item_name)) = LOWER(TRIM(?))
              AND LOWER(TRIM(location)) = LOWER(TRIM(?))
              AND event_date = ?
              AND status != 'recovered'
            """,
            (user_id, report_type, item_name, location, event_date),
        ).fetchone()
    finally:
        conn.close()


def create_item(
    user_id: int,
    report_type: str,
    item_name: str,
    category: str,
    description: str,
    identifying_info: str,
    image_path: str,
    visual_features: Dict[str, Any],
    location: str,
    event_date: str,
    event_time: str = "",
    is_demo: int = 0,
    db_path: str = DEFAULT_DB_PATH,
) -> int:
    now = utc_now_iso()
    conn = get_connection(db_path)
    try:
        cur = conn.execute(
            """
            INSERT INTO items (
                user_id, report_type, item_name, category, description,
                identifying_info, image_path, visual_features_json,
                location, event_date, event_time, status, is_demo, created_at, updated_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'open', ?, ?, ?)
            """,
            (
                user_id,
                report_type,
                item_name.strip(),
                category.strip(),
                description.strip(),
                identifying_info.strip(),
                image_path,
                json.dumps(visual_features or {}),
                location.strip(),
                event_date.strip(),
                event_time.strip(),
                is_demo,
                now,
                now,
            ),
        )
        conn.commit()
        return cur.lastrowid
    finally:
        conn.close()


def get_item_by_id(item_id: int, db_path: str = DEFAULT_DB_PATH) -> Optional[sqlite3.Row]:
    conn = get_connection(db_path)
    try:
        return conn.execute(
            """
            SELECT i.*, u.full_name AS reporter_name, u.email AS reporter_email
            FROM items i
            JOIN users u ON i.user_id = u.id
            WHERE i.id = ?
            """,
            (item_id,),
        ).fetchone()
    finally:
        conn.close()


def search_items(
    q: str = "",
    report_type: str = "",
    category: str = "",
    location: str = "",
    event_date: str = "",
    limit: int = 100,
    db_path: str = DEFAULT_DB_PATH,
) -> List[sqlite3.Row]:
    conn = get_connection(db_path)
    try:
        query = """
            SELECT i.*, u.full_name AS reporter_name
            FROM items i
            JOIN users u ON i.user_id = u.id
            WHERE 1=1
        """
        params: List[Any] = []
        if q:
            query += " AND (LOWER(i.item_name) LIKE ? OR LOWER(i.description) LIKE ?)"
            like_q = f"%{q.strip().lower()}%"
            params.extend([like_q, like_q])
        if report_type in ("lost", "found"):
            query += " AND i.report_type = ?"
            params.append(report_type)
        if category:
            query += " AND i.category = ?"
            params.append(category)
        if location:
            query += " AND LOWER(i.location) LIKE ?"
            params.append(f"%{location.strip().lower()}%")
        if event_date:
            query += " AND i.event_date = ?"
            params.append(event_date.strip())

        query += " ORDER BY i.created_at DESC LIMIT ?"
        params.append(limit)
        return conn.execute(query, params).fetchall()
    finally:
        conn.close()


def get_items_by_user(user_id: int, db_path: str = DEFAULT_DB_PATH) -> List[sqlite3.Row]:
    conn = get_connection(db_path)
    try:
        return conn.execute(
            "SELECT * FROM items WHERE user_id = ? ORDER BY created_at DESC",
            (user_id,),
        ).fetchall()
    finally:
        conn.close()


def get_candidate_items(opposite_type: str, db_path: str = DEFAULT_DB_PATH) -> List[sqlite3.Row]:
    """Fetch open or matched items of the opposite report type for AI comparison."""
    conn = get_connection(db_path)
    try:
        return conn.execute(
            """
            SELECT i.*, u.full_name AS reporter_name
            FROM items i
            JOIN users u ON i.user_id = u.id
            WHERE i.report_type = ? AND i.status != 'recovered'
            ORDER BY i.created_at DESC
            """,
            (opposite_type,),
        ).fetchall()
    finally:
        conn.close()


def update_item(
    item_id: int,
    item_name: str,
    category: str,
    description: str,
    identifying_info: str,
    location: str,
    event_date: str,
    event_time: str,
    status: str,
    image_path: Optional[str] = None,
    visual_features: Optional[Dict[str, Any]] = None,
    db_path: str = DEFAULT_DB_PATH,
) -> None:
    conn = get_connection(db_path)
    try:
        if image_path is not None:
            conn.execute(
                """
                UPDATE items
                SET item_name = ?, category = ?, description = ?, identifying_info = ?,
                    location = ?, event_date = ?, event_time = ?, status = ?,
                    image_path = ?, visual_features_json = ?, updated_at = ?
                WHERE id = ?
                """,
                (
                    item_name.strip(),
                    category.strip(),
                    description.strip(),
                    identifying_info.strip(),
                    location.strip(),
                    event_date.strip(),
                    event_time.strip(),
                    status,
                    image_path,
                    json.dumps(visual_features or {}),
                    utc_now_iso(),
                    item_id,
                ),
            )
        else:
            conn.execute(
                """
                UPDATE items
                SET item_name = ?, category = ?, description = ?, identifying_info = ?,
                    location = ?, event_date = ?, event_time = ?, status = ?, updated_at = ?
                WHERE id = ?
                """,
                (
                    item_name.strip(),
                    category.strip(),
                    description.strip(),
                    identifying_info.strip(),
                    location.strip(),
                    event_date.strip(),
                    event_time.strip(),
                    status,
                    utc_now_iso(),
                    item_id,
                ),
            )
        conn.commit()
    finally:
        conn.close()


def delete_item(item_id: int, db_path: str = DEFAULT_DB_PATH) -> None:
    conn = get_connection(db_path)
    try:
        conn.execute("DELETE FROM items WHERE id = ?", (item_id,))
        conn.commit()
    finally:
        conn.close()


# ---------------------------------------------------------------------------
# Match Helpers
# ---------------------------------------------------------------------------
def upsert_match(
    lost_item_id: int,
    found_item_id: int,
    image_score: float,
    description_score: float,
    location_score: float,
    date_score: float,
    overall_score: float,
    confidence_label: str,
    explanation: str,
    db_path: str = DEFAULT_DB_PATH,
) -> Dict[str, Any]:
    """Insert or update a match record; returns {'id': int, 'is_new': bool}."""
    now = utc_now_iso()
    conn = get_connection(db_path)
    try:
        existing = conn.execute(
            "SELECT id FROM matches WHERE lost_item_id = ? AND found_item_id = ?",
            (lost_item_id, found_item_id),
        ).fetchone()

        if existing:
            conn.execute(
                """
                UPDATE matches
                SET image_score = ?, description_score = ?, location_score = ?,
                    date_score = ?, overall_score = ?, confidence_label = ?,
                    explanation = ?, updated_at = ?
                WHERE id = ?
                """,
                (
                    image_score,
                    description_score,
                    location_score,
                    date_score,
                    overall_score,
                    confidence_label,
                    explanation,
                    now,
                    existing["id"],
                ),
            )
            conn.commit()
            return {"id": existing["id"], "is_new": False}

        cur = conn.execute(
            """
            INSERT INTO matches (
                lost_item_id, found_item_id, image_score, description_score,
                location_score, date_score, overall_score, confidence_label,
                explanation, status, created_at, updated_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 'pending', ?, ?)
            """,
            (
                lost_item_id,
                found_item_id,
                image_score,
                description_score,
                location_score,
                date_score,
                overall_score,
                confidence_label,
                explanation,
                now,
                now,
            ),
        )
        # Mark open items as 'matched' when a potential match is discovered
        conn.execute(
            "UPDATE items SET status = 'matched', updated_at = ? WHERE id IN (?, ?) AND status = 'open'",
            (now, lost_item_id, found_item_id),
        )
        conn.commit()
        return {"id": cur.lastrowid, "is_new": True}
    finally:
        conn.close()


def get_matches(item_id: Optional[int] = None, db_path: str = DEFAULT_DB_PATH) -> List[sqlite3.Row]:
    conn = get_connection(db_path)
    try:
        query = """
            SELECT m.*,
                   li.item_name AS lost_name, li.category AS lost_category,
                   li.description AS lost_description, li.image_path AS lost_image,
                   li.location AS lost_location, li.event_date AS lost_date,
                   li.event_time AS lost_time, li.user_id AS lost_user_id,
                   fi.item_name AS found_name, fi.category AS found_category,
                   fi.description AS found_description, fi.image_path AS found_image,
                   fi.location AS found_location, fi.event_date AS found_date,
                   fi.event_time AS found_time, fi.user_id AS found_user_id
            FROM matches m
            JOIN items li ON m.lost_item_id = li.id
            JOIN items fi ON m.found_item_id = fi.id
            WHERE 1=1
        """
        params: List[Any] = []
        if item_id is not None:
            query += " AND (m.lost_item_id = ? OR m.found_item_id = ?)"
            params.extend([item_id, item_id])
        query += " ORDER BY m.overall_score DESC, m.updated_at DESC"
        return conn.execute(query, params).fetchall()
    finally:
        conn.close()


def get_match_by_id(match_id: int, db_path: str = DEFAULT_DB_PATH) -> Optional[sqlite3.Row]:
    conn = get_connection(db_path)
    try:
        return conn.execute(
            """
            SELECT m.*,
                   li.item_name AS lost_name, li.category AS lost_category,
                   li.description AS lost_description, li.image_path AS lost_image,
                   li.location AS lost_location, li.event_date AS lost_date,
                   li.event_time AS lost_time, li.user_id AS lost_user_id,
                   li.identifying_info AS lost_identifying_info,
                   fi.item_name AS found_name, fi.category AS found_category,
                   fi.description AS found_description, fi.image_path AS found_image,
                   fi.location AS found_location, fi.event_date AS found_date,
                   fi.event_time AS found_time, fi.user_id AS found_user_id,
                   fi.identifying_info AS found_identifying_info
            FROM matches m
            JOIN items li ON m.lost_item_id = li.id
            JOIN items fi ON m.found_item_id = fi.id
            WHERE m.id = ?
            """,
            (match_id,),
        ).fetchone()
    finally:
        conn.close()


# ---------------------------------------------------------------------------
# Verification Helpers
# ---------------------------------------------------------------------------
def create_verification(
    match_id: int,
    claimant_user_id: int,
    qa_list: List[Dict[str, str]],
    verification_score: float,
    status: str,
    evaluator_notes: str,
    db_path: str = DEFAULT_DB_PATH,
) -> int:
    now = utc_now_iso()
    conn = get_connection(db_path)
    try:
        cur = conn.execute(
            """
            INSERT INTO verifications (
                match_id, claimant_user_id, questions_answers_json,
                verification_score, status, evaluator_notes, created_at, updated_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                match_id,
                claimant_user_id,
                json.dumps(qa_list),
                verification_score,
                status,
                evaluator_notes,
                now,
                now,
            ),
        )
        # Update match & items if automatically verified
        if status == "verified":
            _mark_match_recovered(conn, match_id, now)
        elif status == "needs_review":
            conn.execute(
                "UPDATE matches SET status = 'under_review', updated_at = ? WHERE id = ?",
                (now, match_id),
            )
        conn.commit()
        return cur.lastrowid
    finally:
        conn.close()


def _mark_match_recovered(conn: sqlite3.Connection, match_id: int, now: str) -> None:
    row = conn.execute(
        "SELECT lost_item_id, found_item_id FROM matches WHERE id = ?", (match_id,)
    ).fetchone()
    if row:
        conn.execute(
            "UPDATE matches SET status = 'verified', updated_at = ? WHERE id = ?",
            (now, match_id),
        )
        conn.execute(
            "UPDATE items SET status = 'recovered', updated_at = ? WHERE id IN (?, ?)",
            (now, row["lost_item_id"], row["found_item_id"]),
        )


def review_verification_decision(
    verification_id: int,
    reviewer_user_id: int,
    decision: str,
    db_path: str = DEFAULT_DB_PATH,
) -> Optional[sqlite3.Row]:
    """Approve or reject a verification attempt during manual review."""
    now = utc_now_iso()
    new_status = "verified" if decision == "approve" else "rejected"
    conn = get_connection(db_path)
    try:
        ver = conn.execute(
            "SELECT * FROM verifications WHERE id = ?", (verification_id,)
        ).fetchone()
        if not ver:
            return None

        conn.execute(
            """
            UPDATE verifications
            SET status = ?, reviewed_by_user_id = ?, updated_at = ?
            WHERE id = ?
            """,
            (new_status, reviewer_user_id, now, verification_id),
        )
        if new_status == "verified":
            _mark_match_recovered(conn, ver["match_id"], now)
        else:
            conn.execute(
                "UPDATE matches SET status = 'rejected', updated_at = ? WHERE id = ?",
                (now, ver["match_id"]),
            )
        conn.commit()
        return conn.execute(
            "SELECT * FROM verifications WHERE id = ?", (verification_id,)
        ).fetchone()
    finally:
        conn.close()


def get_verifications_for_match(
    match_id: int, db_path: str = DEFAULT_DB_PATH
) -> List[sqlite3.Row]:
    conn = get_connection(db_path)
    try:
        return conn.execute(
            """
            SELECT v.*, u.full_name AS claimant_name
            FROM verifications v
            JOIN users u ON v.claimant_user_id = u.id
            WHERE v.match_id = ?
            ORDER BY v.created_at DESC
            """,
            (match_id,),
        ).fetchall()
    finally:
        conn.close()


def get_verifications_for_user(
    user_id: int, db_path: str = DEFAULT_DB_PATH
) -> List[sqlite3.Row]:
    conn = get_connection(db_path)
    try:
        return conn.execute(
            """
            SELECT v.*, u.full_name AS claimant_name,
                   li.item_name AS lost_name, fi.item_name AS found_name
            FROM verifications v
            JOIN users u ON v.claimant_user_id = u.id
            JOIN matches m ON v.match_id = m.id
            JOIN items li ON m.lost_item_id = li.id
            JOIN items fi ON m.found_item_id = fi.id
            WHERE v.claimant_user_id = ? OR li.user_id = ? OR fi.user_id = ?
            ORDER BY v.created_at DESC
            """,
            (user_id, user_id, user_id),
        ).fetchall()
    finally:
        conn.close()


def get_all_verifications(db_path: str = DEFAULT_DB_PATH) -> List[sqlite3.Row]:
    conn = get_connection(db_path)
    try:
        return conn.execute(
            """
            SELECT v.*, u.full_name AS claimant_name,
                   li.item_name AS lost_name, fi.item_name AS found_name
            FROM verifications v
            JOIN users u ON v.claimant_user_id = u.id
            JOIN matches m ON v.match_id = m.id
            JOIN items li ON m.lost_item_id = li.id
            JOIN items fi ON m.found_item_id = fi.id
            ORDER BY v.created_at DESC
            """
        ).fetchall()
    finally:
        conn.close()


# ---------------------------------------------------------------------------
# Notification Helpers
# ---------------------------------------------------------------------------
def create_notification(
    user_id: int,
    title: str,
    message: str,
    match_id: Optional[int] = None,
    db_path: str = DEFAULT_DB_PATH,
) -> int:
    conn = get_connection(db_path)
    try:
        cur = conn.execute(
            """
            INSERT INTO notifications (user_id, match_id, title, message, is_read, created_at)
            VALUES (?, ?, ?, ?, 0, ?)
            """,
            (user_id, match_id, title, message, utc_now_iso()),
        )
        conn.commit()
        return cur.lastrowid
    finally:
        conn.close()


def get_notifications_for_user(
    user_id: int, db_path: str = DEFAULT_DB_PATH
) -> List[sqlite3.Row]:
    conn = get_connection(db_path)
    try:
        return conn.execute(
            "SELECT * FROM notifications WHERE user_id = ? ORDER BY created_at DESC LIMIT 40",
            (user_id,),
        ).fetchall()
    finally:
        conn.close()


def get_unread_notification_count(user_id: int, db_path: str = DEFAULT_DB_PATH) -> int:
    conn = get_connection(db_path)
    try:
        row = conn.execute(
            "SELECT COUNT(*) AS cnt FROM notifications WHERE user_id = ? AND is_read = 0",
            (user_id,),
        ).fetchone()
        return row["cnt"] if row else 0
    finally:
        conn.close()


def mark_notification_read(
    notif_id: int, user_id: int, db_path: str = DEFAULT_DB_PATH
) -> None:
    conn = get_connection(db_path)
    try:
        conn.execute(
            "UPDATE notifications SET is_read = 1 WHERE id = ? AND user_id = ?",
            (notif_id, user_id),
        )
        conn.commit()
    finally:
        conn.close()


def mark_all_notifications_read(user_id: int, db_path: str = DEFAULT_DB_PATH) -> None:
    conn = get_connection(db_path)
    try:
        conn.execute(
            "UPDATE notifications SET is_read = 1 WHERE user_id = ?",
            (user_id,),
        )
        conn.commit()
    finally:
        conn.close()


# ---------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------
def get_platform_stats(db_path: str = DEFAULT_DB_PATH) -> Dict[str, int]:
    conn = get_connection(db_path)
    try:
        total_lost = conn.execute(
            "SELECT COUNT(*) FROM items WHERE report_type = 'lost'"
        ).fetchone()[0]
        total_found = conn.execute(
            "SELECT COUNT(*) FROM items WHERE report_type = 'found'"
        ).fetchone()[0]
        total_matches = conn.execute("SELECT COUNT(*) FROM matches").fetchone()[0]
        total_recovered = conn.execute(
            "SELECT COUNT(*) FROM items WHERE status = 'recovered'"
        ).fetchone()[0]
        total_users = conn.execute("SELECT COUNT(*) FROM users").fetchone()[0]
        return {
            "total_lost": total_lost,
            "total_found": total_found,
            "total_matches": total_matches,
            "total_recovered": total_recovered,
            "total_users": total_users,
        }
    finally:
        conn.close()


def get_user_stats(user_id: int, db_path: str = DEFAULT_DB_PATH) -> Dict[str, int]:
    conn = get_connection(db_path)
    try:
        lost_count = conn.execute(
            "SELECT COUNT(*) FROM items WHERE user_id = ? AND report_type = 'lost'",
            (user_id,),
        ).fetchone()[0]
        found_count = conn.execute(
            "SELECT COUNT(*) FROM items WHERE user_id = ? AND report_type = 'found'",
            (user_id,),
        ).fetchone()[0]
        matches_count = conn.execute(
            """
            SELECT COUNT(DISTINCT m.id)
            FROM matches m
            JOIN items li ON m.lost_item_id = li.id
            JOIN items fi ON m.found_item_id = fi.id
            WHERE li.user_id = ? OR fi.user_id = ?
            """,
            (user_id, user_id),
        ).fetchone()[0]
        recovered_count = conn.execute(
            "SELECT COUNT(*) FROM items WHERE user_id = ? AND status = 'recovered'",
            (user_id,),
        ).fetchone()[0]
        return {
            "lost_count": lost_count,
            "found_count": found_count,
            "matches_count": matches_count,
            "recovered_count": recovered_count,
        }
    finally:
        conn.close()

