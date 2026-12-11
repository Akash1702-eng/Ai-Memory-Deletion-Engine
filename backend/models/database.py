"""
Minimal local SQLite database for model version tracking and training data management.
"""

import os
import re
import sqlite3
import json
import uuid
from typing import Any, Optional

from utils.logger import get_logger

logger = get_logger(__name__)

DB_PATH = "./data/local_app.db"


_DB_INITIALIZED = False


def init_local_db(force: bool = False):
    """Initialize the SQLite database with required tables."""
    global _DB_INITIALIZED
    if _DB_INITIALIZED and not force:
        return

    os.makedirs("./data", exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()

    cursor.execute("""
    CREATE TABLE IF NOT EXISTS model_versions (
        id TEXT PRIMARY KEY,
        version TEXT UNIQUE,
        checkpoint_path TEXT,
        description TEXT,
        parent_version TEXT,
        is_active BOOLEAN DEFAULT 0,
        training_loss REAL,
        validation_loss REAL,
        metadata TEXT DEFAULT '{}',
        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
    );
    """)

    cursor.execute("""
    CREATE TABLE IF NOT EXISTS training_records (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        question TEXT NOT NULL,
        answer TEXT NOT NULL,
        category TEXT DEFAULT 'general',
        split TEXT DEFAULT 'train',
        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
    );
    """)

    cursor.execute("""
    CREATE TABLE IF NOT EXISTS unlearning_logs (
        id TEXT PRIMARY KEY,
        category TEXT,
        num_samples_forgotten INT,
        model_version_before TEXT,
        model_version_after TEXT,
        loss_before REAL,
        loss_after REAL,
        epochs_run INT,
        duration_seconds REAL,
        status TEXT,
        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
    );
    """)

    cursor.execute("""
    CREATE TABLE IF NOT EXISTS forgotten_records (
        record_id INTEGER NOT NULL,
        forget_text TEXT,
        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
        PRIMARY KEY (record_id)
    );
    """)

    cursor.execute("""
    CREATE TABLE IF NOT EXISTS app_settings (
        key TEXT PRIMARY KEY,
        value TEXT NOT NULL,
        updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
    );
    """)

    cursor.execute("""
    CREATE TABLE IF NOT EXISTS users (
        id TEXT PRIMARY KEY,
        email TEXT UNIQUE NOT NULL,
        password_hash TEXT NOT NULL,
        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
        trial_ends_at TIMESTAMP NOT NULL,
        subscription_status TEXT DEFAULT 'trial',
        subscription_plan TEXT DEFAULT 'free',
        subscription_expires_at TIMESTAMP
    );
    """)

    cursor.execute("""
    CREATE TABLE IF NOT EXISTS otp_codes (
        email TEXT PRIMARY KEY,
        otp TEXT NOT NULL,
        expires_at TIMESTAMP NOT NULL,
        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
    );
    """)

    cursor.execute("""
    CREATE TABLE IF NOT EXISTS pdf_documents (
        id TEXT PRIMARY KEY,
        filename TEXT NOT NULL,
        page_count INTEGER DEFAULT 0,
        total_records INTEGER DEFAULT 0,
        record_ids TEXT DEFAULT '[]',
        raw_text TEXT,
        summary TEXT DEFAULT '',
        metadata TEXT DEFAULT '{}',
        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
    );
    """)

    cursor.execute("""
    CREATE TABLE IF NOT EXISTS chat_messages (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        role TEXT NOT NULL,
        content TEXT NOT NULL,
        session_id TEXT DEFAULT 'default',
        extra_data TEXT DEFAULT NULL,
        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
    );
    """)

    cursor.execute("""
    CREATE TABLE IF NOT EXISTS chat_sessions (
        id TEXT PRIMARY KEY,
        title TEXT NOT NULL DEFAULT 'New Chat',
        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
        updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
    );
    """)

    # Safe column migrations if table existed without summary/metadata/extra_data
    try:
        cursor.execute("ALTER TABLE chat_messages ADD COLUMN extra_data TEXT DEFAULT NULL")
    except Exception:
        pass
    try:
        cursor.execute("ALTER TABLE pdf_documents ADD COLUMN summary TEXT DEFAULT ''")
    except Exception:
        pass
    try:
        cursor.execute("ALTER TABLE pdf_documents ADD COLUMN metadata TEXT DEFAULT '{}'")
    except Exception:
        pass

    # Backfill chat_sessions for any legacy chat_messages lacking session metadata
    cursor.execute("""
        SELECT DISTINCT m.session_id
        FROM chat_messages m
        LEFT JOIN chat_sessions s ON s.id = m.session_id
        WHERE s.id IS NULL
    """)
    missing_sessions = [row[0] for row in cursor.fetchall() if row[0]]
    for sid in missing_sessions:
        cursor.execute(
            "SELECT content FROM chat_messages WHERE session_id = ? AND role = 'user' ORDER BY id ASC LIMIT 1",
            (sid,),
        )
        first_user = cursor.fetchone()
        raw_title = (first_user[0] if first_user else "Previous Chat").strip()
        title = _derive_chat_title(raw_title) if first_user else "Previous Chat"
        cursor.execute(
            "SELECT MIN(created_at), MAX(created_at) FROM chat_messages WHERE session_id = ?",
            (sid,),
        )
        times = cursor.fetchone()
        c_at = times[0] if times and times[0] else None
        u_at = times[1] if times and times[1] else c_at
        if c_at:
            cursor.execute(
                "INSERT OR IGNORE INTO chat_sessions (id, title, created_at, updated_at) VALUES (?, ?, ?, ?)",
                (sid, title, c_at, u_at),
            )
        else:
            cursor.execute(
                "INSERT OR IGNORE INTO chat_sessions (id, title) VALUES (?, ?)",
                (sid, title),
            )

    # Insert default compute_target = 'kaggle' if not exists
    cursor.execute("INSERT OR IGNORE INTO app_settings (key, value) VALUES ('compute_target', 'kaggle')")

    # Insert initial model version if not exists
    cursor.execute("SELECT COUNT(*) FROM model_versions WHERE version='v1.0'")
    if cursor.fetchone()[0] == 0:
        cursor.execute("""
        INSERT INTO model_versions (id, version, checkpoint_path, description, is_active, metadata)
        VALUES (?, ?, ?, ?, ?, ?)
        """, (
            str(uuid.uuid4()),
            "v1.0",
            "./models/base",
            "Base Qwen2.5-1.5B-Instruct model (pre-fine-tuning)",
            1,
            '{"model_name": "Qwen/Qwen2.5-1.5B-Instruct", "type": "base"}',
        ))

    conn.commit()
    conn.close()
    _DB_INITIALIZED = True
    logger.info("Local database initialized at %s", DB_PATH)


def get_db_connection():
    """Return a SQLite connection with row factory."""
    if not _DB_INITIALIZED:
        init_local_db()
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


# ── Model Versions ────────────────────────────────────────────────────────────

def save_model_version(
    version: str,
    checkpoint_path: str,
    description: str,
    parent_version: str,
    training_loss: float = None,
    validation_loss: float = None,
    metadata: dict = None,
):
    """Record a new model version in the database."""
    conn = get_db_connection()
    cursor = conn.cursor()

    cursor.execute("UPDATE model_versions SET is_active = 0 WHERE is_active = 1")

    cursor.execute("""
    INSERT OR REPLACE INTO model_versions
        (id, version, checkpoint_path, description, parent_version,
         is_active, training_loss, validation_loss, metadata)
    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
    """, (
        str(uuid.uuid4()),
        version,
        checkpoint_path,
        description,
        parent_version,
        1,
        training_loss,
        validation_loss,
        json.dumps(metadata or {}),
    ))

    conn.commit()
    conn.close()
    logger.info("Model version %s saved to database.", version)


def get_active_version() -> str:
    """Return the currently active model version string."""
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute("SELECT version FROM model_versions WHERE is_active = 1")
    row = cursor.fetchone()
    conn.close()
    return row["version"] if row else "v1.0"


# ── Training Records ─────────────────────────────────────────────────────────

def save_training_records(records: list[dict], clear_existing: bool = True) -> list[int]:
    """Save training records to the database. Returns list of inserted record IDs."""
    conn = get_db_connection()
    cursor = conn.cursor()

    if clear_existing:
        # Clear old records and stale forgotten markers
        cursor.execute("DELETE FROM training_records")
        cursor.execute("DELETE FROM forgotten_records")

    inserted_ids = []
    for rec in records:
        cursor.execute("""
        INSERT INTO training_records (question, answer, category, split)
        VALUES (?, ?, ?, ?)
        """, (
            rec.get("question", ""),
            rec.get("answer", ""),
            rec.get("category", "general"),
            rec.get("split", "train"),
        ))
        if cursor.lastrowid:
            inserted_ids.append(cursor.lastrowid)

    conn.commit()
    conn.close()
    logger.info("Saved %d training records to database (clear=%s).", len(records), clear_existing)
    return inserted_ids


def append_training_records(records: list[dict]) -> list[int]:
    """Append new training records without deleting existing ones."""
    return save_training_records(records, clear_existing=False)


def get_training_records() -> list[dict]:
    """Return all training records."""
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute("SELECT id, question, answer, category, split FROM training_records ORDER BY id")
    rows = cursor.fetchall()
    conn.close()
    return [dict(row) for row in rows]


def get_training_records_by_ids(ids: list[int]) -> list[dict]:
    """Return training records matching the given IDs."""
    if not ids:
        return []
    conn = get_db_connection()
    cursor = conn.cursor()
    placeholders = ",".join("?" for _ in ids)
    cursor.execute(
        f"SELECT id, question, answer, category, split FROM training_records WHERE id IN ({placeholders})",
        ids,
    )
    rows = cursor.fetchall()
    conn.close()
    return [dict(row) for row in rows]


def get_training_records_excluding_ids(ids: list[int]) -> list[dict]:
    """Return training records NOT in the given IDs."""
    if not ids:
        return get_training_records()
    conn = get_db_connection()
    cursor = conn.cursor()
    placeholders = ",".join("?" for _ in ids)
    cursor.execute(
        f"SELECT id, question, answer, category, split FROM training_records WHERE id NOT IN ({placeholders})",
        ids,
    )
    rows = cursor.fetchall()
    conn.close()
    return [dict(row) for row in rows]


# ── Unlearning Logs ──────────────────────────────────────────────────────────

def save_unlearning_log(
    category: str,
    num_samples: int,
    version_before: str,
    version_after: str,
    loss_before: float,
    loss_after: float,
    epochs: int,
    duration: float,
):
    """Record an unlearning run in the database."""
    conn = get_db_connection()
    cursor = conn.cursor()

    cursor.execute("""
    INSERT INTO unlearning_logs
        (id, category, num_samples_forgotten, model_version_before,
         model_version_after, loss_before, loss_after, epochs_run,
         duration_seconds, status)
    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    """, (
        str(uuid.uuid4()),
        category,
        num_samples,
        version_before,
        version_after,
        loss_before,
        loss_after,
        epochs,
        duration,
        "completed",
    ))

    conn.commit()
    conn.close()


def get_unlearning_logs(limit: int = 10) -> list[dict]:
    """Return recent unlearning audit logs."""
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute(
        "SELECT id, category, num_samples_forgotten, model_version_before, model_version_after, "
        "loss_before, loss_after, epochs_run, duration_seconds, status, created_at "
        "FROM unlearning_logs ORDER BY created_at DESC LIMIT ?",
        (limit,),
    )
    rows = cursor.fetchall()
    conn.close()
    return [dict(row) for row in rows]


# ── Forgotten Records ────────────────────────────────────────────────────────

def mark_records_as_forgotten(record_ids: list[int], forget_texts: Optional[list[str]] = None):
    """Mark training record IDs as forgotten so memory injection excludes them."""
    if not record_ids:
        return
    conn = get_db_connection()
    cursor = conn.cursor()
    for i, rid in enumerate(record_ids):
        text = forget_texts[i] if forget_texts and i < len(forget_texts) else None
        cursor.execute(
            "INSERT OR REPLACE INTO forgotten_records (record_id, forget_text) VALUES (?, ?)",
            (rid, text),
        )
    conn.commit()
    conn.close()
    logger.info("Marked %d records as forgotten.", len(record_ids))


def get_forgotten_record_ids() -> set[int]:
    """Return the set of record IDs that have been forgotten."""
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute("SELECT record_id FROM forgotten_records")
    ids = {row["record_id"] for row in cursor.fetchall()}
    conn.close()
    return ids


def is_record_forgotten(record_id: int) -> bool:
    """Check if a specific record has been forgotten."""
    return record_id in get_forgotten_record_ids()


def clear_forgotten_records():
    """Clear all forgotten record markers (e.g. after retraining)."""
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute("DELETE FROM forgotten_records")
    conn.commit()
    conn.close()
    logger.info("Cleared all forgotten record markers.")


def delete_training_records_by_ids(record_ids: list[int]):
    """Delete training records completely from dataset."""
    if not record_ids:
        return
    conn = get_db_connection()
    cursor = conn.cursor()
    placeholders = ",".join("?" for _ in record_ids)
    cursor.execute(f"DELETE FROM training_records WHERE id IN ({placeholders})", record_ids)
    conn.commit()
    conn.close()
    logger.info("Deleted %d records from training_records dataset.", len(record_ids))


def delete_unlearning_logs_by_topic(topic: str):
    """Delete matching unlearning logs."""
    if not topic:
        return
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute("DELETE FROM unlearning_logs WHERE LOWER(category) LIKE ?", (f"%{topic.lower()}%",))
    conn.commit()
    conn.close()


def get_forgotten_texts() -> list[str]:
    """Return the forget_text strings from all forgotten records."""
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute("SELECT forget_text FROM forgotten_records WHERE forget_text IS NOT NULL")
    texts = [row["forget_text"] for row in cursor.fetchall()]
    conn.close()
    return texts


def clear_unlearning_logs():
    """Clear all unlearning audit logs (e.g. after re-fine-tuning)."""
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute("DELETE FROM unlearning_logs")
    conn.commit()
    conn.close()
    logger.info("Cleared all unlearning audit logs.")


def clear_all_training_data():
    """Delete all training records, forgotten markers, and unlearning logs in one transaction."""
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute("DELETE FROM training_records")
    cursor.execute("DELETE FROM forgotten_records")
    cursor.execute("DELETE FROM unlearning_logs")
    conn.commit()
    conn.close()
    logger.info("Cleared all training data, forgotten markers, and unlearning logs.")


# ── App Settings (Compute Target) ────────────────────────────────────────────

def get_compute_target() -> str:
    """Return current compute target ('kaggle' or 'local')."""
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute("SELECT value FROM app_settings WHERE key='compute_target'")
    row = cursor.fetchone()
    conn.close()
    return row["value"] if row else "kaggle"


def set_compute_target(target: str) -> str:
    """Set compute target ('kaggle' or 'local')."""
    target = target.lower().strip()
    if target not in ("kaggle", "local"):
        raise ValueError("Target must be 'kaggle' or 'local'")
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute(
        "INSERT OR REPLACE INTO app_settings (key, value, updated_at) VALUES ('compute_target', ?, CURRENT_TIMESTAMP)",
        (target,),
    )
    conn.commit()
    conn.close()
    logger.info("Compute target updated to: %s", target)
    return target


# ── User Accounts & Subscriptions ───────────────────────────────────────────

def create_user_record(email: str, password_hash: str) -> dict:
    """Create a new user with 7 days of free trial."""
    from datetime import datetime, timedelta
    user_id = str(uuid.uuid4())
    now = datetime.utcnow()
    trial_ends = now + timedelta(days=7)

    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute("""
    INSERT INTO users (id, email, password_hash, created_at, trial_ends_at, subscription_status, subscription_plan)
    VALUES (?, ?, ?, ?, ?, 'trial', 'free_trial_7_days')
    """, (user_id, email.lower().strip(), password_hash, now.isoformat(), trial_ends.isoformat()))
    conn.commit()
    conn.close()

    return {
        "id": user_id,
        "email": email.lower().strip(),
        "created_at": now.isoformat(),
        "trial_ends_at": trial_ends.isoformat(),
        "subscription_status": "trial",
        "subscription_plan": "free_trial_7_days",
    }


def get_user_by_email(email: str) -> Optional[dict]:
    """Retrieve user record by email."""
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute("SELECT * FROM users WHERE email=?", (email.lower().strip(),))
    row = cursor.fetchone()
    conn.close()
    return dict(row) if row else None


def get_user_by_id(user_id: str) -> Optional[dict]:
    """Retrieve user record by ID."""
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute("SELECT * FROM users WHERE id=?", (user_id,))
    row = cursor.fetchone()
    conn.close()
    return dict(row) if row else None


def get_latest_active_user() -> Optional[dict]:
    """Retrieve the most recently active or created user."""
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute("SELECT * FROM users ORDER BY created_at DESC LIMIT 1")
    row = cursor.fetchone()
    conn.close()
    return dict(row) if row else None


def check_user_subscription(email_or_id: str) -> dict:
    """Check subscription/trial status for user."""
    from datetime import datetime
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute("SELECT * FROM users WHERE email=? OR id=?", (email_or_id.lower().strip(), email_or_id))
    row = cursor.fetchone()
    conn.close()
    if not row:
        return {"status": "unregistered", "active": False, "days_left": 0}

    user = dict(row)
    now = datetime.utcnow()

    # Check active paid subscription
    if user.get("subscription_status") == "active" and user.get("subscription_expires_at"):
        exp = datetime.fromisoformat(user["subscription_expires_at"])
        if now < exp:
            days_left = max(1, (exp - now).days)
            return {
                "status": "active",
                "active": True,
                "days_left": days_left,
                "plan": user.get("subscription_plan"),
                "expires_at": user["subscription_expires_at"],
            }

    # Check 7-day trial
    trial_ends = datetime.fromisoformat(user["trial_ends_at"])
    if now < trial_ends:
        days_left = max(1, (trial_ends - now).days)
        return {
            "status": "trial",
            "active": True,
            "days_left": days_left,
            "plan": "free_trial_7_days",
            "expires_at": user["trial_ends_at"],
        }

    return {
        "status": "expired",
        "active": False,
        "days_left": 0,
        "plan": user.get("subscription_plan"),
        "expires_at": user.get("subscription_expires_at"),
    }


def update_user_subscription(email_or_id: str, plan_id: str, months: int) -> dict:
    """Activate or extend user subscription."""
    from datetime import datetime, timedelta
    user = get_user_by_email(email_or_id) or get_user_by_id(email_or_id)
    if not user:
        if "@" in email_or_id:
            import hashlib
            dummy_pwd_hash = hashlib.sha256(f"paid_user_{email_or_id}".encode("utf-8")).hexdigest()
            user = create_user_record(email_or_id, dummy_pwd_hash)
        else:
            raise ValueError(f"User '{email_or_id}' not found.")

    now = datetime.utcnow()
    expires_at = now + timedelta(days=30 * months)

    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute("""
    UPDATE users
    SET subscription_status='active', subscription_plan=?, subscription_expires_at=?
    WHERE id=?
    """, (plan_id, expires_at.isoformat(), user["id"]))
    conn.commit()
    conn.close()

    return {
        "user_id": user["id"],
        "email": user["email"],
        "subscription_status": "active",
        "subscription_plan": plan_id,
        "expires_at": expires_at.isoformat(),
    }


def save_otp_code(email: str, otp: str, expires_minutes: int = 10):
    """Save an OTP code for an email with expiration time."""
    from datetime import datetime, timedelta
    now = datetime.utcnow()
    expires_at = now + timedelta(minutes=expires_minutes)

    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute(
        "INSERT OR REPLACE INTO otp_codes (email, otp, expires_at, created_at) VALUES (?, ?, ?, ?)",
        (email.lower().strip(), otp.strip(), expires_at.isoformat(), now.isoformat()),
    )
    conn.commit()
    conn.close()


def verify_otp_code(email: str, otp: str) -> bool:
    """Verify if the OTP matches and has not expired."""
    from datetime import datetime
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute("SELECT * FROM otp_codes WHERE email=?", (email.lower().strip(),))
    row = cursor.fetchone()

    if not row:
        conn.close()
        return False

    stored_otp = row["otp"]
    expires_at = datetime.fromisoformat(row["expires_at"])
    now = datetime.utcnow()

    if now > expires_at:
        cursor.execute("DELETE FROM otp_codes WHERE email=?", (email.lower().strip(),))
        conn.commit()
        conn.close()
        return False

    if stored_otp == otp.strip():
        # Clear used OTP
        cursor.execute("DELETE FROM otp_codes WHERE email=?", (email.lower().strip(),))
        conn.commit()
        conn.close()
        return True

    conn.close()
    return False


# ── PDF Document Tracking ────────────────────────────────────────────────────

def save_pdf_document(doc_id: str, filename: str, page_count: int,
                      total_records: int, record_ids: list[int],
                      raw_text: str = "", summary: str = "",
                      metadata: Optional[dict] = None):
    """Record a PDF upload with its associated training record IDs and analysis metadata."""
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute("""
    INSERT OR REPLACE INTO pdf_documents
        (id, filename, page_count, total_records, record_ids, raw_text, summary, metadata)
    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
    """, (
        doc_id, filename, page_count, total_records,
        json.dumps(record_ids), raw_text if raw_text else "",
        summary or "",
        json.dumps(metadata or {}),
    ))
    conn.commit()
    conn.close()
    logger.info("Saved PDF document record: %s (%d pages, %d training records)",
                filename, page_count, total_records)


def get_pdf_documents() -> list[dict]:
    """Return all uploaded PDF document records."""
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute(
        "SELECT id, filename, page_count, total_records, record_ids, summary, metadata, created_at "
        "FROM pdf_documents ORDER BY created_at DESC"
    )
    rows = cursor.fetchall()
    conn.close()
    results = []
    for row in rows:
        d = dict(row)
        try:
            d["record_ids"] = json.loads(d.get("record_ids", "[]"))
        except (json.JSONDecodeError, TypeError):
            d["record_ids"] = []
        try:
            d["metadata"] = json.loads(d.get("metadata", "{}"))
        except (json.JSONDecodeError, TypeError):
            d["metadata"] = {}
        results.append(d)
    return results


def get_pdf_document_by_id(doc_id: str) -> Optional[dict]:
    """Return a single PDF document record by ID."""
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute("SELECT * FROM pdf_documents WHERE id=?", (doc_id,))
    row = cursor.fetchone()
    conn.close()
    if not row:
        return None
    d = dict(row)
    try:
        d["record_ids"] = json.loads(d.get("record_ids", "[]"))
    except (json.JSONDecodeError, TypeError):
        d["record_ids"] = []
    try:
        d["metadata"] = json.loads(d.get("metadata", "{}"))
    except (json.JSONDecodeError, TypeError):
        d["metadata"] = {}
    return d


def get_latest_pdf_document() -> Optional[dict]:
    """Return the most recently uploaded PDF document with full raw text and metadata."""
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute("SELECT * FROM pdf_documents ORDER BY created_at DESC LIMIT 1")
    row = cursor.fetchone()
    conn.close()
    if not row:
        return None
    d = dict(row)
    try:
        d["record_ids"] = json.loads(d.get("record_ids", "[]"))
    except (json.JSONDecodeError, TypeError):
        d["record_ids"] = []
    try:
        d["metadata"] = json.loads(d.get("metadata", "{}"))
    except (json.JSONDecodeError, TypeError):
        d["metadata"] = {}
    return d


def delete_pdf_document(doc_id: str, delete_records: bool = True):
    """Delete a PDF document record and optionally its associated training records."""
    doc = get_pdf_document_by_id(doc_id)
    if doc and delete_records and doc.get("record_ids"):
        delete_training_records_by_ids(doc["record_ids"])

    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute("DELETE FROM pdf_documents WHERE id=?", (doc_id,))
    conn.commit()
    conn.close()
    logger.info("Deleted PDF document record: %s (delete_records=%s)", doc_id, delete_records)


def get_pdf_document_records(doc_id: str) -> list[dict]:
    """Return the training records created from a specific PDF document."""
    doc = get_pdf_document_by_id(doc_id)
    if not doc or not doc.get("record_ids"):
        return []
    return get_training_records_by_ids(doc["record_ids"])


def is_pdf_document_forgotten(
    doc: dict,
    active_record_ids: Optional[set[int]] = None,
    forgotten_ids: Optional[set[int]] = None,
    forgotten_texts: Optional[list[str]] = None,
) -> bool:
    """
    Determine whether an uploaded PDF document has been completely forgotten/unlearned.

    Returns True when:
    - The document had extracted training record IDs and none of those records remain
      active in `training_records` (e.g. unlearned and moved to `forgotten_records` or deleted), OR
    - The document has no active records linked and its filename matches forgotten texts.
    Partially unlearned documents (where >= 1 record remains active) return False so
    retained knowledge stays searchable while forgotten chunks/facts are filtered out.
    """
    if active_record_ids is None:
        active_record_ids = {r["id"] for r in get_training_records()}
    if forgotten_ids is None:
        forgotten_ids = get_forgotten_record_ids()
    if forgotten_texts is None:
        forgotten_texts = get_forgotten_texts()

    raw_ids = doc.get("record_ids") or []
    doc_rids = set()
    for rid in raw_ids:
        try:
            doc_rids.add(int(rid))
        except (TypeError, ValueError):
            continue

    if doc_rids:
        # Still active if any record from this document remains in training_records
        if doc_rids & active_record_ids:
            return False
        # All extracted records are gone (unlearned/deleted)
        return True

    # Fallback for documents without record_ids: check filename match against forgotten texts
    if forgotten_texts:
        fname = (doc.get("filename") or "").strip().lower()
        stem = fname.rsplit(".", 1)[0] if "." in fname else fname
        stem_norm = re.sub(r"[^a-z0-9]+", " ", stem).strip()
        if len(stem_norm) >= 4:
            blob = " ".join(re.sub(r"[^a-z0-9]+", " ", t.lower()) for t in forgotten_texts)
            if stem_norm in blob:
                return True

    return False


def _partition_pdf_documents() -> tuple[list[dict], list[dict]]:
    """
    Partition uploaded PDF documents into `(active_docs, forgotten_docs)` in a single pass.

    Documents whose extracted records were completely unlearned remain in `pdf_documents`
    only as metadata for post-unlearning Evaluation audits and are excluded from active
    chat context retrieval and summary generation.
    """
    docs = get_pdf_documents()
    if not docs:
        return [], []

    active_record_ids = {r["id"] for r in get_training_records()}
    forgotten_ids = get_forgotten_record_ids()
    forgotten_texts = get_forgotten_texts()

    active_docs: list[dict] = []
    forgotten_docs: list[dict] = []
    for d in docs:
        if is_pdf_document_forgotten(
            d,
            active_record_ids=active_record_ids,
            forgotten_ids=forgotten_ids,
            forgotten_texts=forgotten_texts,
        ):
            forgotten_docs.append(d)
        else:
            active_docs.append(d)
    return active_docs, forgotten_docs


def get_active_pdf_documents() -> list[dict]:
    """Return uploaded PDF documents that still have active (non-forgotten) records."""
    active_docs, _ = _partition_pdf_documents()
    return active_docs


def get_forgotten_pdf_documents() -> list[dict]:
    """Return uploaded PDF documents whose extracted records have been completely forgotten."""
    _, forgotten_docs = _partition_pdf_documents()
    return forgotten_docs


def get_all_pdf_record_ids() -> list[int]:
    """Return all training record IDs that originated from PDF uploads."""
    docs = get_pdf_documents()
    all_ids = []
    for doc in docs:
        all_ids.extend(doc.get("record_ids", []))
    return all_ids


# ── Chat Messages & Memory Persistence ──────────────────────────────────────

def _derive_chat_title(text: str, max_len: int = 44) -> str:
    """Create a clean, concise sidebar title from the first user message."""
    import re
    cleaned = re.sub(r"[*_`#>📎🗑️📊🧹🚀⚠️❌✅📄📑🛡️•]+", " ", text or "")
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    if not cleaned:
        return "New Chat"
    if len(cleaned) <= max_len:
        return cleaned
    return cleaned[: max_len - 1].rstrip() + "…"


def ensure_chat_session(session_id: str, title: Optional[str] = None) -> dict:
    """Create a chat session row if missing and return it."""
    sid = (session_id or "default").strip() or "default"
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute("SELECT * FROM chat_sessions WHERE id = ?", (sid,))
    row = cursor.fetchone()
    if not row:
        clean_title = _derive_chat_title(title) if title else "New Chat"
        cursor.execute(
            "INSERT INTO chat_sessions (id, title) VALUES (?, ?)",
            (sid, clean_title),
        )
        conn.commit()
        cursor.execute("SELECT * FROM chat_sessions WHERE id = ?", (sid,))
        row = cursor.fetchone()
    conn.close()
    return dict(row)


def get_chat_sessions(limit: int = 50) -> list[dict]:
    """Return all saved chat sessions ordered by most recently active."""
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute("""
        SELECT
            s.id,
            s.title,
            s.created_at,
            s.updated_at,
            COUNT(m.id) AS message_count,
            COALESCE(MAX(m.id), 0) AS last_msg_id
        FROM chat_sessions s
        LEFT JOIN chat_messages m ON m.session_id = s.id
        GROUP BY s.id
        HAVING message_count > 0
        ORDER BY s.updated_at DESC, last_msg_id DESC
        LIMIT ?
    """, (limit,))
    rows = cursor.fetchall()
    conn.close()
    return [dict(r) for r in rows]


def delete_chat_session(session_id: str) -> None:
    """Delete a chat session and all of its messages."""
    sid = (session_id or "").strip()
    if not sid:
        return
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute("DELETE FROM chat_messages WHERE session_id = ?", (sid,))
    cursor.execute("DELETE FROM chat_sessions WHERE id = ?", (sid,))
    conn.commit()
    conn.close()
    logger.info("Deleted chat session %s.", sid)


def save_chat_message(
    role: str,
    content: str,
    session_id: str = "default",
    extra_data: Optional[dict] = None,
) -> int:
    """Save a chat message to history and update session metadata."""
    sid = (session_id or "default").strip() or "default"
    extra_json = json.dumps(extra_data) if extra_data is not None else None
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute(
        "INSERT INTO chat_messages (role, content, session_id, extra_data) VALUES (?, ?, ?, ?)",
        (role, content, sid, extra_json),
    )
    msg_id = cursor.lastrowid

    # Ensure session exists and update its title / timestamp
    cursor.execute("SELECT title FROM chat_sessions WHERE id = ?", (sid,))
    existing_session = cursor.fetchone()
    derived = _derive_chat_title(content) if role == "user" else "New Chat"

    if not existing_session:
        cursor.execute(
            "INSERT INTO chat_sessions (id, title, updated_at) VALUES (?, ?, CURRENT_TIMESTAMP)",
            (sid, derived),
        )
    else:
        if role == "user" and existing_session["title"] in ("New Chat", "Previous Chat") and derived != "New Chat":
            cursor.execute(
                "UPDATE chat_sessions SET title = ?, updated_at = CURRENT_TIMESTAMP WHERE id = ?",
                (derived, sid),
            )
        else:
            cursor.execute(
                "UPDATE chat_sessions SET updated_at = CURRENT_TIMESTAMP WHERE id = ?",
                (sid,),
            )

    conn.commit()
    conn.close()
    return msg_id


def get_recent_chat_messages(session_id: str = "default", limit: int = 200) -> list[dict]:
    """Retrieve recent chat history for a session in chronological order."""
    sid = (session_id or "default").strip() or "default"
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute(
        "SELECT id, role, content, session_id, extra_data, created_at FROM ("
        "    SELECT id, role, content, session_id, extra_data, created_at FROM chat_messages "
        "    WHERE session_id = ? ORDER BY id DESC LIMIT ?"
        ") ORDER BY id ASC",
        (sid, limit),
    )
    rows = cursor.fetchall()
    conn.close()
    results = []
    for r in rows:
        item = dict(r)
        raw_extra = item.pop("extra_data", None)
        if raw_extra:
            try:
                item["extra_data"] = json.loads(raw_extra)
            except (json.JSONDecodeError, TypeError):
                item["extra_data"] = None
        else:
            item["extra_data"] = None
        results.append(item)
    return results


def clear_chat_messages(session_id: str = "default") -> None:
    """Clear chat messages (and session entry) for a session."""
    sid = (session_id or "default").strip() or "default"
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute("DELETE FROM chat_messages WHERE session_id = ?", (sid,))
    cursor.execute("DELETE FROM chat_sessions WHERE id = ?", (sid,))
    conn.commit()
    conn.close()
    logger.info("Cleared chat messages for session %s.", sid)


def delete_chat_message(message_id: int) -> bool:
    """Delete a single chat message by its primary key ID."""
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute("DELETE FROM chat_messages WHERE id = ?", (message_id,))
    deleted = cursor.rowcount > 0
    conn.commit()
    conn.close()
    return deleted


def save_chat_interaction_memory(question: str, answer: str, category: str = "chat_memory") -> Optional[int]:
    """
    Save or update an informative Q&A exchange into training_records so it becomes
    a permanent, recallable memory across chats and can be fine-tuned or unlearned.
    """
    if not question or not answer or len(question.strip()) < 5 or len(answer.strip()) < 10:
        return None

    try:
        conn = get_db_connection()
        cursor = conn.cursor()

        # Check if question already exists in training records
        cursor.execute(
            "SELECT id FROM training_records WHERE LOWER(question) = LOWER(?)",
            (question.strip(),),
        )
        existing = cursor.fetchone()

        if existing:
            rec_id = existing["id"]
            cursor.execute(
                "UPDATE training_records SET answer = ?, category = ? WHERE id = ?",
                (answer.strip(), category, rec_id),
            )
            # Remove from forgotten markers if user re-discussed/re-taught it
            cursor.execute("DELETE FROM forgotten_records WHERE record_id = ?", (rec_id,))
        else:
            cursor.execute(
                "INSERT INTO training_records (question, answer, category, split) "
                "VALUES (?, ?, ?, 'train')",
                (question.strip(), answer.strip(), category),
            )
            rec_id = cursor.lastrowid
            cursor.execute("DELETE FROM forgotten_records WHERE record_id = ?", (rec_id,))

        conn.commit()
        conn.close()
        logger.info("Saved chat interaction memory [id=%s]: '%s' → '%s'", rec_id, question[:50], answer[:50])
        return rec_id
    except Exception as e:
        logger.error("Failed to save chat interaction memory: %s", e)
        return None

