import sqlite3
from pathlib import Path

DB_PATH = Path(__file__).resolve().parent / "alerts.db"

def init_db():
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()
    cur.execute("""
        CREATE TABLE IF NOT EXISTS alerts (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            ts TEXT NOT NULL,
            label TEXT NOT NULL,
            message TEXT NOT NULL,
            priority TEXT NOT NULL,
            confidence REAL NOT NULL
        )
    """)
    conn.commit()
    conn.close()

def insert_alert(ts, label, message, priority, confidence):
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()
    cur.execute(
        "INSERT INTO alerts (ts, label, message, priority, confidence) VALUES (?, ?, ?, ?, ?)",
        (ts, label, message, priority, confidence)
    )
    conn.commit()
    conn.close()

def fetch_alerts(limit=100):
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()
    cur.execute(
        "SELECT ts, label, message, priority, confidence FROM alerts ORDER BY id DESC LIMIT ?",
        (limit,)
    )
    rows = cur.fetchall()
    conn.close()
    return rows