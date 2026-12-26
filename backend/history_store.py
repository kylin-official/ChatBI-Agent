"""会话历史存储：PostgreSQL（psycopg3 + 连接池），表 sessions / messages。

约束：所有 SQL 均使用 %s 参数绑定，不拼接外部输入；时间统一存 UTC epoch 秒（DOUBLE PRECISION），
由前端按本地时区格式化；meta 字段使用 JSONB 原生存储。
会话按 owner（前端生成的匿名 client id）隔离，跨 owner 的读写一律当作不存在。
"""
from __future__ import annotations

import json
import os
import threading
import time

from psycopg.rows import dict_row
from psycopg_pool import ConnectionPool

DEFAULT_DATABASE_URL = "postgresql://chatbi:chatbi@localhost:5432/chatbi"

_TABLES = """
CREATE TABLE IF NOT EXISTS sessions (
  id         TEXT PRIMARY KEY,
  title      TEXT NOT NULL,
  owner      TEXT NOT NULL DEFAULT '',
  created_at DOUBLE PRECISION NOT NULL,
  updated_at DOUBLE PRECISION NOT NULL
);
CREATE TABLE IF NOT EXISTS messages (
  id         BIGSERIAL PRIMARY KEY,
  session_id TEXT NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
  role       TEXT NOT NULL,
  content    TEXT NOT NULL,
  meta       JSONB,
  created_at DOUBLE PRECISION NOT NULL
);
"""

_INDEXES = """
CREATE INDEX IF NOT EXISTS idx_messages_session ON messages(session_id, id);
CREATE INDEX IF NOT EXISTS idx_sessions_owner ON sessions(owner, updated_at DESC);
"""


def resolve_database_url(dsn: str | None = None) -> str:
    if dsn and dsn.strip():
        return dsn.strip()
    return (
        os.environ.get("CHATBI_DATABASE_URL", "").strip()
        or os.environ.get("DATABASE_URL", "").strip()
        or DEFAULT_DATABASE_URL
    )


def fallback_title(question: str) -> str:
    """首轮标题兜底：压缩空白后截断，保证 8~15 字左右的可读短标题。"""
    text = " ".join(str(question).split())
    return (text[:14] + "…") if len(text) > 15 else (text or "新会话")


def _decode_meta(raw) -> dict | None:
    if raw is None:
        return None
    if isinstance(raw, dict):
        return raw
    if isinstance(raw, str):
        return json.loads(raw) if raw else None
    return dict(raw)


class HistoryStore:
    def __init__(self, dsn: str | None = None, *, pool: object | None = None) -> None:
        self._explicit_dsn = dsn
        self._pool = pool
        self._ready = False
        self._init_lock = threading.Lock()

    def _get_pool(self):
        if self._pool is None:
            dsn = resolve_database_url(self._explicit_dsn)
            self._pool = ConnectionPool(
                conninfo=dsn,
                min_size=1,
                max_size=10,
                kwargs={"row_factory": dict_row},
                open=True,
            )
        return self._pool

    def init_schema(self) -> None:
        with self._init_lock:
            if self._ready:
                return
            pool = self._get_pool()
            with pool.connection() as conn, conn.transaction():
                conn.execute(_TABLES)
                conn.execute(_INDEXES)
            self._ready = True

    def _conn(self):
        if not self._ready:
            self.init_schema()
        return self._get_pool().connection()

    def close(self) -> None:
        with self._init_lock:
            if self._pool is not None and hasattr(self._pool, "close"):
                self._pool.close()
            self._pool = None
            self._ready = False

    # ---------- 会话 ----------
    def ensure_session(self, session_id: str, title: str, owner: str) -> None:
        """建会话；已存在且无主（owner 为空的旧数据）时由当前 client 接管。"""
        now = time.time()
        with self._conn() as conn, conn.transaction():
            conn.execute(
                "INSERT INTO sessions (id, title, owner, created_at, updated_at)"
                " VALUES (%s, %s, %s, %s, %s)"
                " ON CONFLICT (id) DO UPDATE SET owner = EXCLUDED.owner"
                " WHERE sessions.owner = ''",
                (session_id, title, owner, now, now),
            )

    def owns(self, session_id: str, owner: str) -> bool:
        with self._conn() as conn:
            row = conn.execute(
                "SELECT 1 FROM sessions WHERE id = %s AND owner = %s",
                (session_id, owner),
            ).fetchone()
        return row is not None

    def owner_of(self, session_id: str) -> str | None:
        """会话不存在返回 None；存在返回其 owner（空串表示旧数据的无主会话）。"""
        with self._conn() as conn:
            row = conn.execute(
                "SELECT owner FROM sessions WHERE id = %s", (session_id,)
            ).fetchone()
        return None if row is None else row["owner"]

    def set_title(self, session_id: str, title: str) -> None:
        with self._conn() as conn, conn.transaction():
            conn.execute(
                "UPDATE sessions SET title = %s WHERE id = %s", (title, session_id)
            )

    def delete_session(self, session_id: str, owner: str) -> bool:
        with self._conn() as conn, conn.transaction():
            cur = conn.execute(
                "DELETE FROM sessions WHERE id = %s AND owner = %s", (session_id, owner)
            )
            return cur.rowcount > 0

    def list_sessions(self, owner: str) -> list[dict]:
        with self._conn() as conn:
            rows = conn.execute(
                "SELECT id, title, created_at, updated_at FROM sessions"
                " WHERE owner = %s ORDER BY updated_at DESC",
                (owner,),
            ).fetchall()
        return [dict(r) for r in rows]

    def get_session(self, session_id: str, owner: str) -> dict | None:
        with self._conn() as conn:
            head = conn.execute(
                "SELECT id, title, created_at, updated_at FROM sessions"
                " WHERE id = %s AND owner = %s",
                (session_id, owner),
            ).fetchone()
            if head is None:
                return None
            rows = conn.execute(
                "SELECT role, content, meta, created_at FROM messages"
                " WHERE session_id = %s ORDER BY id ASC",
                (session_id,),
            ).fetchall()
        out = dict(head)
        out["messages"] = [
            {
                "role": r["role"],
                "content": r["content"],
                "meta": _decode_meta(r["meta"]),
                "created_at": r["created_at"],
            }
            for r in rows
        ]
        return out

    # ---------- 消息 ----------
    def has_messages(self, session_id: str) -> bool:
        with self._conn() as conn:
            row = conn.execute(
                "SELECT 1 FROM messages WHERE session_id = %s LIMIT 1",
                (session_id,),
            ).fetchone()
        return row is not None

    def append_message(
        self, session_id: str, role: str, content: str, meta: dict | None = None
    ) -> None:
        meta_text = json.dumps(meta, ensure_ascii=False) if meta else None
        now = time.time()
        with self._conn() as conn, conn.transaction():
            conn.execute(
                "INSERT INTO messages (session_id, role, content, meta, created_at)"
                " VALUES (%s, %s, %s, %s::jsonb, %s)",
                (session_id, role, content, meta_text, now),
            )
            conn.execute(
                "UPDATE sessions SET updated_at = %s WHERE id = %s", (now, session_id)
            )

    def update_last_meta(self, session_id: str, role: str, patch: dict) -> None:
        """给某会话最后一条指定角色的消息补 meta（如流式结束后才到的追问建议）。"""
        with self._conn() as conn, conn.transaction():
            row = conn.execute(
                "SELECT id, meta FROM messages WHERE session_id = %s AND role = %s"
                " ORDER BY id DESC LIMIT 1 FOR UPDATE",
                (session_id, role),
            ).fetchone()
            if row is None:
                return
            meta = _decode_meta(row["meta"]) or {}
            meta.update(patch)
            conn.execute(
                "UPDATE messages SET meta = %s::jsonb WHERE id = %s",
                (json.dumps(meta, ensure_ascii=False), row["id"]),
            )


history_store = HistoryStore()
