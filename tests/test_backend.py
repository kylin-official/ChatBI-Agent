"""后端回归测试：沙箱、数据解析、URL 校验、导出、会话隔离与 HTTP 接口。"""
from __future__ import annotations

import base64
import contextlib
import os
import re
import sqlite3
import sys
import threading
import time

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from backend import agent, charts, history_store as hs_mod
from backend.data_store import parse_upload
from backend.executor import run_in_sandbox
from backend.export import ExportError, table_to_bytes
from backend.history_store import HistoryStore
from backend.main import app
from backend.url_guard import UnsafeURLError, validate_http_url


class _FakePGCursor:
    def __init__(self, cur: sqlite3.Cursor) -> None:
        self._cur = cur

    @property
    def rowcount(self) -> int:
        return self._cur.rowcount

    def fetchone(self):
        row = self._cur.fetchone()
        return dict(row) if row is not None else None

    def fetchall(self):
        return [dict(r) for r in self._cur.fetchall()]


class _FakePGConn:
    def __init__(self, conn: sqlite3.Connection) -> None:
        self._conn = conn

    @staticmethod
    def _adapt_sql(sql: str) -> str:
        s = sql.replace("%s::jsonb", "?").replace("%s", "?")
        s = s.replace("BIGSERIAL PRIMARY KEY", "INTEGER PRIMARY KEY AUTOINCREMENT")
        s = s.replace("DOUBLE PRECISION", "REAL")
        s = s.replace("JSONB", "TEXT")
        s = re.sub(r"\s+FOR\s+UPDATE\b", "", s, flags=re.IGNORECASE)
        s = s.replace("EXCLUDED.", "excluded.")
        return s

    def execute(self, sql: str, params=()):
        adapted = self._adapt_sql(sql)
        if adapted.strip().count(";") > 1 and not params:
            self._conn.executescript(adapted)
            return _FakePGCursor(self._conn.cursor())
        return _FakePGCursor(self._conn.execute(adapted, params))

    @contextlib.contextmanager
    def transaction(self):
        with self._conn:
            yield


class _FakePGPool:
    """无外部 PostgreSQL 实例时的单测替身（验证 HistoryStore 的 PG SQL 契约）。"""

    def __init__(self) -> None:
        self._raw = sqlite3.connect(":memory:", check_same_thread=False)
        self._raw.row_factory = sqlite3.Row
        self._raw.execute("PRAGMA foreign_keys = ON")
        self._conn = _FakePGConn(self._raw)
        self._lock = threading.Lock()

    @contextlib.contextmanager
    def connection(self):
        with self._lock:
            yield self._conn

    def close(self) -> None:
        with self._lock:
            self._raw.close()


def _make_test_history_store() -> HistoryStore:
    dsn = os.environ.get("CHATBI_DATABASE_URL") or os.environ.get("DATABASE_URL")
    if dsn:
        return HistoryStore(dsn=dsn)
    return HistoryStore(pool=_FakePGPool())

DATASETS = {
    "df_1": pd.DataFrame({
        "月份": ["1月", "2月", "3月", "4月"],
        "销售额": [120.5, 98.0, 150.25, 175.0],
        "城市": ["北京", "上海", "北京", "上海"],
    })
}


# ---------- 沙箱 ----------
def test_sandbox_table_result():
    out = run_in_sandbox("result = df_1.groupby('城市')['销售额'].sum()", DATASETS)
    assert out["ok"], out.get("error")
    assert out["kind"] == "table"
    assert dict((r[0], r[1]) for r in out["table"]["rows"]) == {"北京": 270.75, "上海": 273.0}


def test_sandbox_scalar_and_stdout():
    out = run_in_sandbox("print('中间过程')\nresult = float(np.round(df_1['销售额'].mean(), 2))", DATASETS)
    assert out["ok"] and out["kind"] == "value" and out["value"] == 135.94
    assert "中间过程" in out["stdout"]


def test_sandbox_blocks_os_import():
    out = run_in_sandbox("import os\nresult = os.listdir('.')", DATASETS)
    assert not out["ok"] and "禁止导入" in out["error"]


def test_sandbox_blocks_open():
    out = run_in_sandbox("result = open('C:/Windows/win.ini').read()", DATASETS)
    assert not out["ok"]


def test_sandbox_requires_result_or_chart():
    out = run_in_sandbox("x = 1 + 1", DATASETS)
    assert not out["ok"] and "result" in out["error"]


def test_sandbox_captures_chart():
    code = ("import matplotlib.pyplot as plt\n"
            "plt.figure(figsize=(3,2))\n"
            "plt.bar(['北京','上海'], [1, 2])\n"
            "result = 1\n")
    out = run_in_sandbox(code, DATASETS)
    assert out["ok"] and len(out.get("charts") or []) == 1
    assert out["charts"][0]["url"].startswith("/api/charts/")


def test_sandbox_captures_echarts_spec():
    code = ("agg = df_1.groupby('城市')['销售额'].sum()\n"
            "chart_spec = {'xAxis': {'type': 'category', 'data': [str(i) for i in agg.index]},\n"
            "              'yAxis': {'type': 'value'},\n"
            "              'series': [{'type': 'bar', 'data': [float(v) for v in agg.values]}]}\n")
    out = run_in_sandbox(code, DATASETS)
    assert out["ok"] and out["kind"] == "none"
    spec = out["specs"][0]
    assert spec["xAxis"]["data"] == ["上海", "北京"]
    assert spec["series"][0]["data"] == [273.0, 270.75]


def test_sandbox_drops_spec_without_series():
    out = run_in_sandbox("chart_spec = {'title': {'text': '空图'}}", DATASETS)
    assert not out["ok"] and "result" in out["error"]


# ---------- 数据解析 ----------
def test_parse_csv_with_bom():
    df = parse_upload("t.csv", "﻿城市,销售额\n北京,1\n".encode("utf-8"))
    assert list(df.columns) == ["城市", "销售额"] and df.shape == (1, 2)


def test_parse_json_records():
    df = parse_upload("t.json", '[{"a": 1}, {"a": 2}]'.encode("utf-8"))
    assert df.shape == (2, 1) and df["a"].tolist() == [1, 2]


# ---------- URL 校验 ----------
def test_url_guard_rejects_loopback():
    with pytest.raises(UnsafeURLError):
        validate_http_url("http://127.0.0.1:8000/v1")


def test_url_guard_accepts_public_https():
    # 使用公网 IP 字面量，避免离线环境或本机代理 DNS 导致测试波动（与 selfcheck.py 口径一致）
    assert validate_http_url("https://93.184.216.34/v1")


# ---------- 规划解析 ----------
def test_parse_plan_code_and_fallback():
    assert agent.parse_plan('{"mode": "code", "code": "result = 1"}')["mode"] == "code"
    assert agent.parse_plan("随便聊聊")["mode"] == "answer"


def test_parse_suggestions_filters_and_caps():
    items = agent._parse_suggestions('```json\n["按月份看趋势", "哪个品类占比最高", "太短", 1]\n```')
    assert items == ["按月份看趋势", "哪个品类占比最高"]
    assert agent._parse_suggestions("不是 JSON") == []


def test_history_digest_included_in_planner_prompt():
    prep = agent.PreparedData([])
    history = [{"role": "assistant", "content": "北京最高。",
                "meta": {"table": {"columns": ["城市"], "rows": [["北京"]], "total_rows": 1},
                         "charts": [{"chart_id": "abc123def456"}], "code": "result = 1"}}]
    messages = agent._plan_messages(prep, history, "再按月份拆")
    assert "[上一轮结果表]" in messages[-2]["content"]
    assert "[上一轮产出 1 张图表]" in messages[-2]["content"]


# ---------- 导出 ----------
def test_export_csv_has_bom():
    raw, media, name = table_to_bytes({"columns": ["城市", "销售额"], "rows": [["北京", 40]]}, "csv")
    assert raw.startswith(b"\xef\xbb\xbf") and "text/csv" in media and name == "result.csv"


def test_export_xlsx_is_zip():
    raw, media, _ = table_to_bytes({"columns": ["城市"], "rows": [["北京"]]}, "xlsx")
    assert raw[:2] == b"PK" and "spreadsheetml" in media


def test_export_rejects_bad_input():
    with pytest.raises(ExportError):
        table_to_bytes({"columns": [], "rows": []}, "csv")
    with pytest.raises(ExportError):
        table_to_bytes({"columns": ["a"], "rows": []}, "pdf")


# ---------- 会话存储隔离 ----------
def test_history_store_owner_isolation():
    store = _make_test_history_store()
    sid = f"s1-{time.time_ns()}"
    try:
        store.ensure_session(sid, "标题", "owner-a")
        store.append_message(sid, "user", "你好")
        assert any(s["id"] == sid for s in store.list_sessions("owner-a"))
        assert not any(s["id"] == sid for s in store.list_sessions("owner-b"))
        assert store.get_session(sid, "owner-b") is None
        assert store.delete_session(sid, "owner-b") is False
        assert store.owner_of(sid) == "owner-a"
        assert store.get_session(sid, "owner-a")["messages"][0]["content"] == "你好"
        assert store.delete_session(sid, "owner-a") is True
    finally:
        store.close()


def test_history_store_update_last_meta():
    store = _make_test_history_store()
    sid = f"s2-{time.time_ns()}"
    try:
        store.ensure_session(sid, "标题", "owner-a")
        store.append_message(sid, "assistant", "结论", meta={"table": None})
        store.update_last_meta(sid, "assistant", {"suggestions": ["再看看趋势"]})
        meta = store.get_session(sid, "owner-a")["messages"][-1]["meta"]
        assert meta["suggestions"] == ["再看看趋势"]
        store.delete_session(sid, "owner-a")
    finally:
        store.close()


def test_history_store_resolve_database_url(monkeypatch):
    monkeypatch.delenv("CHATBI_DATABASE_URL", raising=False)
    monkeypatch.delenv("DATABASE_URL", raising=False)
    assert hs_mod.resolve_database_url() == hs_mod.DEFAULT_DATABASE_URL
    monkeypatch.setenv("CHATBI_DATABASE_URL", "postgresql://u:p@db:5432/app")
    assert hs_mod.resolve_database_url() == "postgresql://u:p@db:5432/app"


# ---------- 图表 TTL ----------
def test_chart_expires_and_sweeps(tmp_path, monkeypatch):
    monkeypatch.setattr(charts, "CHART_DIR", tmp_path)
    info = charts.put_chart(base64.b64encode(b"\x89PNG fake").decode(), 1)
    assert charts.get_chart(info["chart_id"]) is not None
    old = time.time() - charts.CHART_TTL_SECONDS - 10
    os.utime(tmp_path / f"{info['chart_id']}.png", (old, old))
    assert charts.get_chart(info["chart_id"]) is None
    assert charts.sweep_expired() == 1


# ---------- HTTP 接口 ----------
@pytest.fixture(scope="module")
def client():
    dsn = os.environ.get("CHATBI_DATABASE_URL") or os.environ.get("DATABASE_URL")
    if not dsn:
        hs_mod.history_store._pool = _FakePGPool()
        hs_mod.history_store._ready = False
    with TestClient(app) as c:
        yield c


def test_health(client):
    assert client.get("/api/health").json() == {"ok": True}


def test_sessions_require_client_id(client):
    assert client.get("/api/sessions").status_code == 400


def test_export_endpoint(client):
    table = {"columns": ["城市", "销售额"], "rows": [["北京", 40]]}
    resp = client.post("/api/export", json={"table": table, "format": "csv"})
    assert resp.status_code == 200 and resp.content.startswith(b"\xef\xbb\xbf")
    assert client.post("/api/export", json={"table": {"columns": []}, "format": "csv"}).status_code == 400


def test_dataset_upload_and_session_isolation(client):
    a = {"X-Client-Id": "aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa"}
    b = {"X-Client-Id": "bbbbbbbb-bbbb-4bbb-8bbb-bbbbbbbbbbbb"}
    sid = "pytest-session-1"
    up = client.post("/api/datasets", headers=a, data={"session_id": sid},
                     files={"file": ("s.csv", "城市,销售额\n北京,1\n".encode("utf-8"), "text/csv")})
    assert up.status_code == 200 and up.json()["rows"] == 1
    assert client.get(f"/api/sessions/{sid}", headers=a).status_code == 200
    assert client.get(f"/api/sessions/{sid}", headers=b).status_code == 404
    assert client.get("/api/sessions", headers=b).json()["sessions"] == []
    assert client.delete(f"/api/sessions/{sid}", headers=b).status_code == 404
    assert client.post("/api/datasets", headers=b, data={"session_id": sid},
                       files={"file": ("s.csv", b"a,b\n1,2\n", "text/csv")}).status_code == 404


# ---------- DuckDB + Parquet 持久化 ----------
def test_sandbox_duckdb_sql_and_parquet(tmp_path):
    from backend.data_store import DatasetStore

    local_store = DatasetStore(base_dir=tmp_path)
    ds = local_store.add("s-duck", "sales.csv", "城市,销售额\n北京,10\n上海,20\n北京,30\n".encode("utf-8"))
    assert ds.parquet_path is not None and ds.parquet_path.exists()

    # 模拟服务重启：新建 DatasetStore 实例应能从磁盘 manifest + parquet 恢复
    reloaded_store = DatasetStore(base_dir=tmp_path)
    ds2 = reloaded_store.get("s-duck", ds.dataset_id)
    assert ds2 is not None and ds2.rows == 3 and ds2.cols == 2

    out = run_in_sandbox(
        "result = sql('SELECT 城市, SUM(销售额) AS total FROM t_1 GROUP BY 城市 ORDER BY total DESC')",
        parquet_sources={"df_1": {"path": str(ds2.parquet_path), "dtypes": ds2.dtypes}},
    )
    assert out["ok"], out.get("error")
    assert out["kind"] == "table"
    assert out["table"]["rows"] == [["北京", 40], ["上海", 20]]

    # 纯 SQL 查询也允许使用 df_1 视图别名，且仍不把整表物化到 Pandas
    out_alias = run_in_sandbox(
        "result = sql('SELECT COUNT(*) AS n FROM df_1')",
        parquet_sources={"df_1": {"path": str(ds2.parquet_path), "dtypes": ds2.dtypes}},
    )
    assert out_alias["ok"] and out_alias["table"]["rows"] == [[3]]

    # 当代码显式引用 df_1 时，按需加载为 Pandas DataFrame
    out_pd = run_in_sandbox(
        "result = int(df_1['销售额'].sum())",
        parquet_sources={"df_1": {"path": str(ds2.parquet_path), "dtypes": ds2.dtypes}},
    )
    assert out_pd["ok"] and out_pd["value"] == 60


def test_sandbox_parquet_lazy_ast_detection():
    from backend.executor import _needed_dataframe_names

    assert _needed_dataframe_names("result = sql('SELECT * FROM t_1')", {"df_1", "df_2"}) == set()
    assert _needed_dataframe_names("result = sql('SELECT * FROM df_1')", {"df_1"}) == set()
    assert _needed_dataframe_names("result = df_1.groupby('a').sum()", {"df_1", "df_2"}) == {"df_1"}
    assert _needed_dataframe_names("result = globals()['df_1'].shape[0]", {"df_1", "df_2"}) == {"df_1", "df_2"}


def test_sandbox_duckdb_security_lockdown(tmp_path):
    from backend.data_store import DatasetStore

    local_store = DatasetStore(base_dir=tmp_path)
    ds = local_store.add("s-sec", "sales.csv", "城市,销售额\n北京,10\n上海,20\n".encode("utf-8"))
    pq = {"df_1": {"path": str(ds.parquet_path), "dtypes": ds.dtypes}}

    # 1. 禁止通过 DuckDB 读取外部文件
    out_read = run_in_sandbox("result = sql(\"SELECT * FROM read_csv('README.md')\")", parquet_sources=pq)
    assert not out_read["ok"]

    # 2. 禁止 COPY 写文件
    evil_out = (tmp_path / "evil.csv").as_posix()
    out_copy = run_in_sandbox(f"result = sql(\"COPY (SELECT 1) TO '{evil_out}'\")", parquet_sources=pq)
    assert not out_copy["ok"]
    assert not (tmp_path / "evil.csv").exists()

    # 3. 禁止 ATTACH / SET / 多语句
    for bad_sql in [
        "ATTACH ':memory:' AS x",
        "SET enable_external_access=true",
        "SELECT 1; SELECT 2",
        "DROP VIEW t_1",
    ]:
        out = run_in_sandbox(f"result = sql({bad_sql!r})", parquet_sources=pq)
        assert not out["ok"], f"应当拦截危险 SQL: {bad_sql}"

    # 4. 禁止 duckdb.connect() 新建未受限连接或导入子模块
    out_conn = run_in_sandbox("import duckdb\nresult = duckdb.connect(':memory:').execute('SELECT 1').df()", parquet_sources=pq)
    assert not out_conn["ok"]
    out_sub = run_in_sandbox("import duckdb.duckdb\nresult = 1", parquet_sources=pq)
    assert not out_sub["ok"]

    # 5. 受限 duckdb.sql() 代理与包含关键字的字符串字面量仍正常可用
    out_ok = run_in_sandbox(
        "import duckdb\nresult = duckdb.sql(\"SELECT 'copy delete' AS tag, SUM(销售额) AS total FROM t_1\").df()",
        parquet_sources=pq,
    )
    assert out_ok["ok"], out_ok.get("error")
    assert out_ok["table"]["rows"] == [["copy delete", 30]]


def test_sandbox_windows_job_object_available():
    from backend.executor import _create_windows_job

    if sys.platform != "win32":
        pytest.skip("仅在 Windows 验证 Job Object 创建")
    k32, job = _create_windows_job(512, 10)
    assert k32 is not None and job is not None
    k32.CloseHandle(job)


def test_agent_execute_does_not_block_event_loop(monkeypatch):
    import asyncio
    from backend.llm import ModelConfig

    def slow_sandbox(code, datasets=None, payload=None, parquet_sources=None):
        time.sleep(0.25)
        return {"ok": True, "kind": "value", "value": 42, "stdout": ""}

    monkeypatch.setattr(agent, "run_in_sandbox", slow_sandbox)
    ticks = 0

    async def ticker():
        nonlocal ticks
        for _ in range(5):
            await asyncio.sleep(0.03)
            ticks += 1

    async def main_coro():
        cfg = ModelConfig(base_url="https://example.com/v1", api_key="k", model="m")
        plan = {"mode": "code", "reason": "test", "code": "result = 42"}
        _, (_, executed, _, _) = await asyncio.gather(
            ticker(),
            agent._execute(cfg, agent.PreparedData([]), [], plan),
        )
        return executed

    executed = asyncio.run(main_coro())
    assert executed["ok"] and executed["value"] == 42
    assert ticks == 5


# ---------- 轻量 YAML 语义层 ----------
def test_semantic_yaml_and_prompt_injection(tmp_path):
    from backend.semantic import SemanticError, SemanticStore, parse_semantic_yaml

    with pytest.raises(SemanticError):
        parse_semantic_yaml("metrics: not-a-list")

    sem_store = SemanticStore(base_dir=tmp_path)
    parsed = sem_store.set_raw("s-sem", """
description: 电商订单
default_time_column: order_date
synonyms:
  华东: ["上海", "江苏"]
metrics:
  - name: 客单价
    formula: SUM(amount) / COUNT(DISTINCT order_id)
    description: 不含退款
""")
    assert parsed["default_time_column"] == "order_date"
    prep = agent.PreparedData([], semantic=sem_store.get_parsed("s-sem"))
    brief = prep.brief()
    assert "[业务语义层" in brief and "客单价" in brief and "华东" in brief


def test_semantic_endpoints(client):
    h = {"X-Client-Id": "cccccccc-cccc-4ccc-8ccc-cccccccccccc"}
    sid = "pytest-sem-1"
    r1 = client.put(f"/api/semantic/{sid}", headers=h, json={"yaml": "default_time_column: dt\n"})
    assert r1.status_code == 200 and r1.json()["configured"] is True
    r2 = client.get(f"/api/semantic/{sid}", headers=h)
    assert r2.status_code == 200 and "dt" in r2.json()["yaml"]
    r3 = client.put(f"/api/semantic/{sid}", headers=h, json={"yaml": "metrics: bad"})
    assert r3.status_code == 400
    assert client.delete(f"/api/semantic/{sid}", headers=h).status_code == 200


# ---------- 歧义反问模式 ----------
def test_parse_plan_clarify_and_execute():
    import asyncio
    from backend.llm import ModelConfig

    plan = agent.parse_plan('{"mode": "clarify", "question": "请问看哪个指标？", "options": ["销售额", "订单量"]}')
    assert plan["mode"] == "clarify" and plan["options"] == ["销售额", "订单量"]
    cfg = ModelConfig(base_url="https://example.com/v1", api_key="k", model="m")
    _, _, _, early = asyncio.run(agent._execute(cfg, agent.PreparedData([]), [], plan))
    assert early is not None and early["clarify_options"] == ["销售额", "订单量"]


# ---------- 服务端托管模型密钥 ----------
def test_server_hosted_model_config(client, monkeypatch):
    from backend.llm import ModelConfig

    monkeypatch.setenv("CHATBI_BASE_URL", "https://api.example.com/v1")
    monkeypatch.setenv("CHATBI_API_KEY", "sk-secret-server-key")
    monkeypatch.setenv("CHATBI_MODEL", "qwen-plus")

    status = client.get("/api/config/status").json()
    assert status == {"server_configured": True, "model": "qwen-plus", "base_url_host": "api.example.com"}
    assert "sk-secret-server-key" not in str(status)

    cfg = ModelConfig.from_dict({})
    assert cfg.base_url == "https://api.example.com/v1"
    assert cfg.api_key == "sk-secret-server-key"
    assert cfg.model == "qwen-plus"


def test_migrate_sqlite_to_pg(tmp_path, monkeypatch):
    import json as _json
    from backend import migrate_sqlite_to_pg

    db_path = tmp_path / "old.db"
    src = sqlite3.connect(str(db_path))
    with src:
        src.executescript("""
            CREATE TABLE sessions (id TEXT PRIMARY KEY, title TEXT, owner TEXT, created_at REAL, updated_at REAL);
            CREATE TABLE messages (id INTEGER PRIMARY KEY AUTOINCREMENT, session_id TEXT, role TEXT, content TEXT, meta TEXT, created_at REAL);
        """)
        src.execute("INSERT INTO sessions VALUES ('m1', '迁移会话', 'u1', 1.0, 2.0)")
        src.execute("INSERT INTO messages (session_id, role, content, meta, created_at) VALUES ('m1', 'user', 'hello', NULL, 1.0)")
        src.execute("INSERT INTO messages (session_id, role, content, meta, created_at) VALUES ('m1', 'assistant', 'world', ?, 2.0)",
                    (_json.dumps({"code": "result = 1"}),))
    src.close()

    fake_store = _make_test_history_store()
    # 防止 migrate() 里 store.close() 清空测试替身
    monkeypatch.setattr(fake_store, "close", lambda: None)
    monkeypatch.setattr(migrate_sqlite_to_pg, "HistoryStore", lambda dsn=None: fake_store)

    s_cnt, m_cnt = migrate_sqlite_to_pg.migrate(db_path)
    assert s_cnt == 1 and m_cnt == 2
    detail = fake_store.get_session("m1", "u1")
    assert detail is not None and len(detail["messages"]) == 2
    assert detail["messages"][1]["meta"] == {"code": "result = 1"}
    fake_store.delete_session("m1", "u1")
