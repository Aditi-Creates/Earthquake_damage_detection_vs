import sqlite3
import os
from datetime import datetime

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DB_PATH = os.path.join(BASE_DIR, "predictions.db")


def get_connection():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    # WAL mode allows reads to proceed without blocking on writes,
    # and generally handles multiple simultaneous users more gracefully.
    conn.execute("PRAGMA journal_mode=WAL")
    return conn


def init_db():
    conn = get_connection()
    conn.execute("""
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            username TEXT NOT NULL UNIQUE,
            password_hash TEXT NOT NULL,
            security_question TEXT NOT NULL,
            security_answer_hash TEXT NOT NULL,
            created_at TEXT NOT NULL
        )
    """)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS predictions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id INTEGER,
            timestamp TEXT NOT NULL,
            original_filename TEXT NOT NULL,
            uploaded_image_path TEXT NOT NULL,
            annotated_image_path TEXT NOT NULL,
            severity TEXT NOT NULL,
            severity_points INTEGER NOT NULL,
            damage_coverage_percent REAL NOT NULL,
            average_damage_score REAL NOT NULL,
            counted_regions INTEGER NOT NULL,
            total_regions_detected INTEGER NOT NULL,
            regions_json TEXT NOT NULL,
            warning_reason TEXT,
            warning_message TEXT,
            FOREIGN KEY (user_id) REFERENCES users (id)
        )
    """)
    conn.commit()
    conn.close()


# =====================================================
# User account functions
# =====================================================

def create_user(username, password_hash, security_question, security_answer_hash):
    conn = get_connection()
    conn.execute(
        """INSERT INTO users
           (username, password_hash, security_question, security_answer_hash, created_at)
           VALUES (?, ?, ?, ?, ?)""",
        (username, password_hash, security_question, security_answer_hash,
         datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
    )
    conn.commit()
    conn.close()


def update_password(user_id, new_password_hash):
    conn = get_connection()
    conn.execute(
        "UPDATE users SET password_hash = ? WHERE id = ?",
        (new_password_hash, user_id)
    )
    conn.commit()
    conn.close()


def get_user_by_username(username):
    conn = get_connection()
    row = conn.execute("SELECT * FROM users WHERE username = ?", (username,)).fetchone()
    conn.close()
    return row


def get_user_by_id(user_id):
    conn = get_connection()
    row = conn.execute("SELECT * FROM users WHERE id = ?", (user_id,)).fetchone()
    conn.close()
    return row


def save_prediction(user_id, original_filename, uploaded_image_path, annotated_image_path, result, regions_json):
    conn = get_connection()
    warning = result.get("reliability_warning")
    conn.execute("""
        INSERT INTO predictions (
            user_id, timestamp, original_filename, uploaded_image_path, annotated_image_path,
            severity, severity_points, damage_coverage_percent, average_damage_score,
            counted_regions, total_regions_detected, regions_json,
            warning_reason, warning_message
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    """, (
        user_id,
        datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        original_filename,
        uploaded_image_path,
        annotated_image_path,
        result["severity"],
        result["severity_points"],
        result["damage_coverage_percent"],
        result["average_damage_score"],
        result["counted_regions"],
        result["total_regions_detected"],
        regions_json,
        warning["reason"] if warning else None,
        warning["message"] if warning else None
    ))
    conn.commit()
    prediction_id = conn.execute("SELECT last_insert_rowid()").fetchone()[0]
    conn.close()
    return prediction_id


def get_predictions_for_user(user_id):
    conn = get_connection()
    rows = conn.execute(
        "SELECT * FROM predictions WHERE user_id = ? ORDER BY id DESC", (user_id,)
    ).fetchall()
    conn.close()
    return rows


def get_all_predictions():
    conn = get_connection()
    rows = conn.execute("SELECT * FROM predictions ORDER BY id DESC").fetchall()
    conn.close()
    return rows


def get_prediction(prediction_id):
    conn = get_connection()
    row = conn.execute("SELECT * FROM predictions WHERE id = ?", (prediction_id,)).fetchone()
    conn.close()
    return row


def delete_prediction(prediction_id):
    conn = get_connection()
    conn.execute("DELETE FROM predictions WHERE id = ?", (prediction_id,))
    conn.commit()
    conn.close()


def get_summary_stats():
    conn = get_connection()
    total = conn.execute("SELECT COUNT(*) FROM predictions").fetchone()[0]
    by_severity = conn.execute("""
        SELECT severity, COUNT(*) as count FROM predictions GROUP BY severity
    """).fetchall()
    conn.close()
    return {"total": total, "by_severity": {row["severity"]: row["count"] for row in by_severity}}
