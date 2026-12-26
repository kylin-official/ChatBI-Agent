"""一次性迁移工具：把旧 SQLite (backend/data/chatbi_history.db) 中的会话与消息导入 PostgreSQL。

用法：
    CHATBI_DATABASE_URL=postgresql://chatbi:chatbi@localhost:5432/chatbi python -m backend.migrate_sqlite_to_pg
"""
from __future__ import annotations

import argparse
import json
import sqlite3
from pathlib import Path

from backend.history_store import HistoryStore, resolve_database_url

DEFAULT_SQLITE_PATH = Path(__file__).resolve().parent / "data" / "chatbi_history.db"


def migrate(sqlite_path: Path = DEFAULT_SQLITE_PATH, dsn: str | None = None) -> tuple[int, int]:
    if not sqlite_path.exists():
        raise FileNotFoundError(f"未找到 SQLite 数据库文件：{sqlite_path}")

    src = sqlite3.connect(str(sqlite_path))
    src.row_factory = sqlite3.Row
    store = HistoryStore(dsn=resolve_database_url(dsn))
    store.init_schema()

    sess_count = 0
    msg_count = 0
    try:
        cols = {r["name"] for r in src.execute("PRAGMA table_info(sessions)")}
        has_owner = "owner" in cols
        sessions = src.execute("SELECT * FROM sessions ORDER BY created_at ASC").fetchall()
        with store._conn() as conn, conn.transaction():
            for s in sessions:
                owner = s["owner"] if has_owner else ""
                conn.execute(
                    "INSERT INTO sessions (id, title, owner, created_at, updated_at)"
                    " VALUES (%s, %s, %s, %s, %s)"
                    " ON CONFLICT (id) DO NOTHING",
                    (s["id"], s["title"], owner, s["created_at"], s["updated_at"]),
                )
                sess_count += 1
                existing = conn.execute(
                    "SELECT 1 FROM messages WHERE session_id = %s LIMIT 1", (s["id"],)
                ).fetchone()
                if existing is not None:
                    continue
                msgs = src.execute(
                    "SELECT role, content, meta, created_at FROM messages"
                    " WHERE session_id = ? ORDER BY id ASC",
                    (s["id"],),
                ).fetchall()
                for m in msgs:
                    meta_obj = json.loads(m["meta"]) if m["meta"] else None
                    meta_text = json.dumps(meta_obj, ensure_ascii=False) if meta_obj else None
                    conn.execute(
                        "INSERT INTO messages (session_id, role, content, meta, created_at)"
                        " VALUES (%s, %s, %s, %s::jsonb, %s)",
                        (s["id"], m["role"], m["content"], meta_text, m["created_at"]),
                    )
                    msg_count += 1
    finally:
        src.close()
        store.close()
    return sess_count, msg_count


def main() -> None:
    parser = argparse.ArgumentParser(description="迁移旧 SQLite 历史数据到 PostgreSQL")
    parser.add_argument("--sqlite", type=Path, default=DEFAULT_SQLITE_PATH)
    parser.add_argument("--dsn", type=str, default=None)
    args = parser.parse_args()
    s_cnt, m_cnt = migrate(args.sqlite, args.dsn)
    print(f"迁移完成：扫描 {s_cnt} 个会话，导入 {m_cnt} 条消息。")


if __name__ == "__main__":
    main()
