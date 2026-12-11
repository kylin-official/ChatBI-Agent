"""会话历史存储：SQLite（标准库 sqlite3），表 sessions / messages。

约束：所有 SQL 均使用 ? 参数绑定，不拼接外部输入；时间统一存 UTC epoch 秒（REAL），
由前端按本地时区格式化。单连接 + 线程锁，满足单进程 P0 场景。
"""
from __future__ import annotations

import json
import sqlite3
import threading
import time
from pathlib import Path

DB_PATH = Path(__file__).resolve().parent / "data" / "chatbi_history.db"

_SCHEMA = """
CREATE TABLE IF NOT EXISTS sessions (
  id         TEXT PRIMARY KEY,
  title      TEXT NOT NULL,
  created_at REAL NOT NULL,
  updated_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS messages (
  id         INTEGER PRIMARY KEY AUTOINCREMENT,
  session_id TEXT NOT NULL,
  role       TEXT NOT NULL,
  content    TEXT NOT NULL,
  meta       TEXT,
  created_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_messages_session ON messages(session_id, id);
CREATE INDEX IF NOT EXISTS idx_sessions_updated ON sessions(updated_at DESC);
"""


def fallback_title(question: str) -> str:
    """首轮标题兜底：压缩空白后截断，保证 8~15 字左右的可读短标题。"""
    text = " ".join(str(question).split())
    return (text[:14] + "…") if len(text) > 15 else (text or "新会话")


class HistoryStore:
    def __init__(self, path: Path = DB_PATH) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(str(path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        with self._lock, self._conn:
            self._conn.executescript(_SCHEMA)

    # ---------- 会话 ----------
    def ensure_session(self, session_id: str, title: str) -> None:
        now = time.time()
        with self._lock, self._conn:
            self._conn.execute(
                "INSERT OR IGNORE INTO sessions (id, title, created_at, updated_at)"
                " VALUES (?, ?, ?, ?)",
                (session_id, title, now, now),
            )

    def set_title(self, session_id: str, title: str) -> None:
        with self._lock, self._conn:
            self._conn.execute(
                "UPDATE sessions SET title = ? WHERE id = ?", (title, session_id))

    def touch(self, session_id: str) -> None:
        with self._lock, self._conn:
            self._conn.execute(
                "UPDATE sessions SET updated_at = ? WHERE id = ?",
                (time.time(), session_id))

    def delete_session(self, session_id: str) -> bool:
        with self._lock, self._conn:
            cur = self._conn.execute(
                "DELETE FROM sessions WHERE id = ?", (session_id,))
            self._conn.execute(
                "DELETE FROM messages WHERE session_id = ?", (session_id,))
            return cur.rowcount > 0

    def list_sessions(self) -> list[dict]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT id, title, created_at, updated_at FROM sessions"
                " ORDER BY updated_at DESC").fetchall()
        return [dict(r) for r in rows]

    def get_session(self, session_id: str) -> dict | None:
        with self._lock:
            head = self._conn.execute(
                "SELECT id, title, created_at, updated_at FROM sessions"
                " WHERE id = ?", (session_id,)).fetchone()
            if head is None:
                return None
            rows = self._conn.execute(
                "SELECT role, content, meta, created_at FROM messages"
                " WHERE session_id = ? ORDER BY id ASC", (session_id,)).fetchall()
        out = dict(head)
        out["messages"] = [
            {"role": r["role"], "content": r["content"],
             "meta": json.loads(r["meta"]) if r["meta"] else None,
             "created_at": r["created_at"]}
            for r in rows
        ]
        return out

    # ---------- 消息 ----------
    def has_messages(self, session_id: str) -> bool:
        with self._lock:
            row = self._conn.execute(
                "SELECT 1 FROM messages WHERE session_id = ? LIMIT 1",
                (session_id,)).fetchone()
        return row is not None

    def append_message(self, session_id: str, role: str, content: str,
                       meta: dict | None = None) -> None:
        meta_text = json.dumps(meta, ensure_ascii=False) if meta else None
        now = time.time()
        with self._lock, self._conn:
            self._conn.execute(
                "INSERT INTO messages (session_id, role, content, meta, created_at)"
                " VALUES (?, ?, ?, ?, ?)",
                (session_id, role, content, meta_text, now))
            self._conn.execute(
                "UPDATE sessions SET updated_at = ? WHERE id = ?", (now, session_id))


history_store = HistoryStore()
