"""
db.py - Conversation and message storage backed by SQLite.
This file knows nothing about search or LLMs; it is a plain read/write layer.

Every conversation belongs to one owner: an anonymous id that the browser
generates and sends with each request. Reads and writes are always scoped to
that owner, so one visitor can never list, open or append to the conversations
of another visitor.
"""

import json
import os
from pathlib import Path
import sqlite3
from datetime import datetime, timezone

_BACKEND_DIR = Path(__file__).resolve().parent
_DEFAULT_DB = _BACKEND_DIR / "chat_history.db"
if not _DEFAULT_DB.exists() and (_BACKEND_DIR.parent / "chat_history.db").exists():
    _DEFAULT_DB = _BACKEND_DIR.parent / "chat_history.db"

DB_PATH = os.getenv("DB_PATH", str(_DEFAULT_DB))


def get_connection() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row  # access columns by name, e.g. row["title"]
    return conn


def _table_exists(conn: sqlite3.Connection, name: str) -> bool:
    row = conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ?", (name,)
    ).fetchone()
    return row is not None


def _has_owner_column(conn: sqlite3.Connection) -> bool:
    return any(
        row["name"] == "owner_id"
        for row in conn.execute("PRAGMA table_info(conversations)")
    )


def init_db():
    """Create the tables if they do not exist. Safe to call on every startup.

    A database created before conversations had an owner holds one history
    shared by everybody. Nobody can be given ownership of it, so it is deleted
    once, in a single transaction, and the tables are recreated with owners.
    """
    conn = get_connection()
    try:
        if _table_exists(conn, "conversations") and not _has_owner_column(conn):
            conn.execute("BEGIN")
            conn.execute("DROP TABLE IF EXISTS messages")
            conn.execute("DROP TABLE conversations")
            conn.commit()

        conn.execute("""
            CREATE TABLE IF NOT EXISTS conversations (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                title TEXT NOT NULL,
                created_at TEXT NOT NULL,
                owner_id TEXT NOT NULL
            )
        """)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS messages (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                conversation_id INTEGER NOT NULL,
                role TEXT NOT NULL,
                content TEXT NOT NULL,
                sources TEXT,
                created_at TEXT NOT NULL,
                FOREIGN KEY (conversation_id) REFERENCES conversations(id)
            )
        """)
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_conversations_owner "
            "ON conversations (owner_id, created_at)"
        )
        conn.commit()
    finally:
        conn.close()


def create_conversation(title: str, owner_id: str) -> int:
    """Create a new conversation for one owner and return its id."""
    conn = get_connection()
    cursor = conn.execute(
        "INSERT INTO conversations (title, created_at, owner_id) VALUES (?, ?, ?)",
        (title, datetime.now(timezone.utc).isoformat(), owner_id),
    )
    conn.commit()
    new_id = cursor.lastrowid
    conn.close()
    return new_id


def conversation_owned_by(conversation_id: int, owner_id: str) -> bool:
    """True only if the conversation exists AND belongs to this owner."""
    conn = get_connection()
    row = conn.execute(
        "SELECT 1 FROM conversations WHERE id = ? AND owner_id = ?",
        (conversation_id, owner_id),
    ).fetchone()
    conn.close()
    return row is not None


def add_message(conversation_id: int, role: str, content: str, sources: list | None = None):
    """Store one message (user or assistant) in an existing conversation.
    Sources are stored as a JSON string because SQLite has no native list/dict type."""
    conn = get_connection()
    conn.execute(
        "INSERT INTO messages (conversation_id, role, content, sources, created_at) VALUES (?, ?, ?, ?, ?)",
        (
            conversation_id,
            role,
            content,
            json.dumps(sources) if sources is not None else None,
            datetime.now(timezone.utc).isoformat(),
        ),
    )
    conn.commit()
    conn.close()


def list_conversations(owner_id: str) -> list[dict]:
    """The owner's conversations for the sidebar, newest first."""
    conn = get_connection()
    rows = conn.execute(
        "SELECT id, title, created_at FROM conversations "
        "WHERE owner_id = ? ORDER BY created_at DESC",
        (owner_id,),
    ).fetchall()
    conn.close()
    return [dict(row) for row in rows]


def get_conversation_messages(conversation_id: int, owner_id: str) -> list[dict] | None:
    """All messages of one conversation in chronological order, or None when the
    conversation does not exist or belongs to someone else.
    Pure database read: no search or LLM call is made."""
    conn = get_connection()
    owned = conn.execute(
        "SELECT 1 FROM conversations WHERE id = ? AND owner_id = ?",
        (conversation_id, owner_id),
    ).fetchone()
    if owned is None:
        conn.close()
        return None
    rows = conn.execute(
        "SELECT role, content, sources FROM messages WHERE conversation_id = ? ORDER BY id ASC",
        (conversation_id,),
    ).fetchall()
    conn.close()

    return [
        {
            "role": row["role"],
            "content": row["content"],
            "sources": json.loads(row["sources"]) if row["sources"] else None,
        }
        for row in rows
    ]
