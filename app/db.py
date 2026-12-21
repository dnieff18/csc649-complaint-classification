"""SQLite storage for every classified complaint, staff corrections and consumer contact details."""
import os
import re
import secrets
import sqlite3
from datetime import datetime, timezone

DB_PATH = os.environ.get("COMPLAINT_DB", os.path.join(os.path.dirname(os.path.abspath(__file__)), "complaints.db"))

SCHEMA = """
CREATE TABLE IF NOT EXISTS complaints (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at TEXT NOT NULL,          -- when the complaint was received (batch) or submitted (live)
    source TEXT NOT NULL,              -- public | telegram | staff | api | batch
    external_id TEXT,                  -- CFPB complaint id or caller's own reference
    state TEXT,                        -- US state code, optional
    narrative TEXT NOT NULL,
    bert_label TEXT, confidence REAL,
    llm_reviewed INTEGER DEFAULT 0, llm_label TEXT,
    final_label TEXT NOT NULL,
    review_flag INTEGER DEFAULT 0,
    status TEXT NOT NULL,              -- auto | pending | confirmed | corrected
    corrected_label TEXT, reviewer TEXT, reviewed_at TEXT,
    latency_s REAL
);
CREATE INDEX IF NOT EXISTS ix_status ON complaints(status);
CREATE INDEX IF NOT EXISTS ix_created ON complaints(created_at);
"""
# columns added in version 2 (older databases are upgraded automatically)
NEW_COLUMNS = {"review_reason": "TEXT", "team": "TEXT", "tracking_code": "TEXT", "contact_email": "TEXT",
               "contact": "TEXT",          # Telegram chat id of the consumer (for status updates)
               "ai_summary": "TEXT",       # Gemini case summary for staff
               "ai_next_action": "TEXT"}   # Gemini suggested next step for staff


def now():
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")


def connect():
    con = sqlite3.connect(DB_PATH)
    con.row_factory = sqlite3.Row
    con.executescript(SCHEMA)
    have = {r["name"] for r in con.execute("PRAGMA table_info(complaints)")}
    for col, typ in NEW_COLUMNS.items():
        if col not in have:
            con.execute(f"ALTER TABLE complaints ADD COLUMN {col} {typ}")
    con.execute("CREATE INDEX IF NOT EXISTS ix_tracking ON complaints(tracking_code)")
    con.commit()
    return con


def new_tracking_code():
    """Short code the consumer can use to check the status (no personal data in it)."""
    return "TRK-" + secrets.token_hex(3).upper()


def insert(con, *, narrative, result, source, state=None, external_id=None, created_at=None, commit=True,
           contact_email=None, tracking_code=None, contact=None):
    status = "pending" if result.get("review_flag") else "auto"
    cur = con.execute(
        """INSERT INTO complaints (created_at, source, external_id, state, narrative, bert_label, confidence,
           llm_reviewed, llm_label, final_label, review_flag, status, latency_s, review_reason, team,
           tracking_code, contact_email, contact)
           VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
        (created_at or now(), source, external_id, state, narrative, result.get("bert_label"),
         result.get("confidence"), int(bool(result.get("llm_reviewed"))), result.get("llm_label"),
         result["final_label"], int(bool(result.get("review_flag"))), status, result.get("total_s"),
         result.get("review_reason") or "", result.get("team"), tracking_code, contact_email, contact))
    if commit:
        con.commit()
    return cur.lastrowid


def get(con, cid):
    return con.execute("SELECT * FROM complaints WHERE id = ?", (cid,)).fetchone()


def by_tracking(con, code):
    code = (code or "").strip().upper()
    if code and not code.startswith("TRK-"):
        code = "TRK-" + code
    return con.execute("SELECT * FROM complaints WHERE tracking_code = ?", (code,)).fetchone()


def find_code(text):
    """Pull a tracking code such as TRK-3F9A1C out of free text (used by the Telegram bot)."""
    m = re.search(r"(?:TRK-)?([0-9A-F]{6})\b", (text or "").upper())
    return "TRK-" + m.group(1) if m else None


def review(con, cid, label, reviewer, team=None):
    row = get(con, cid)
    if row is None:
        return None
    status = "confirmed" if label == row["final_label"] else "corrected"
    con.execute("UPDATE complaints SET status=?, corrected_label=?, reviewer=?, reviewed_at=?, team=COALESCE(?, team) "
                "WHERE id=?", (status, label, reviewer, now(), team, cid))
    con.commit()
    return status


def effective_label_sql():
    """Staff decision wins over the model's label."""
    return "COALESCE(corrected_label, final_label)"


def save_summary(con, cid, summary, next_action):
    con.execute("UPDATE complaints SET ai_summary=?, ai_next_action=? WHERE id=?", (summary, next_action, cid))
    con.commit()


PUBLIC_STATUS = {
    "auto": "Classified and sent to the responsible team",
    "pending": "Being checked by a complaint officer",
    "confirmed": "Checked by a complaint officer",
    "corrected": "Checked by a complaint officer (category updated)",
}


def public_view(row):
    """What a consumer may see about their own complaint (never the narrative)."""
    return {"code": row["tracking_code"], "received": (row["created_at"] or "")[:16],
            "issue": row["corrected_label"] or row["final_label"], "team": row["team"] or "-",
            "status": PUBLIC_STATUS.get(row["status"], row["status"])}
