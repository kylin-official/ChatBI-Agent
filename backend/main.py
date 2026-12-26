"""ChatBI 后端入口：FastAPI + 静态托管前端。

启动（仓库根目录）：uvicorn backend.main:app --port 8000
"""
from __future__ import annotations

import asyncio
import json
import re
from contextlib import asynccontextmanager
from pathlib import Path
from urllib.parse import quote

from fastapi import Depends, FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from backend import agent
from backend.charts import delete_chart, get_chart, sweep_expired
from backend.data_store import ALLOWED_EXTENSIONS, DataParseError, store
from backend.export import ExportError, table_to_bytes
from backend.history_store import fallback_title, history_store
from backend.llm import LLMError, ModelConfig, chat_completion, server_config_status  # noqa: F401
from backend.semantic import DEFAULT_SEMANTIC_TEMPLATE, SemanticError, semantic_store

MAX_UPLOAD_BYTES = 50 * 1024 * 1024  # 50MB
TITLE_WAIT_SECONDS = 30
CHART_SWEEP_INTERVAL_SECONDS = 1800
CLIENT_ID_RE = re.compile(r"^[0-9a-fA-F-]{16,64}$")


async def _sweep_charts_loop() -> None:
    while True:
        await asyncio.sleep(CHART_SWEEP_INTERVAL_SECONDS)
        await asyncio.to_thread(sweep_expired)


@asynccontextmanager
async def lifespan(_: FastAPI):
    sweeper = asyncio.create_task(_sweep_charts_loop())
    try:
        yield
    finally:
        sweeper.cancel()
        await asyncio.to_thread(history_store.close)


app = FastAPI(title="ChatBI Agent", lifespan=lifespan)


@app.middleware("http")
async def no_cache_frontend(request: Request, call_next):
    """静态前端一律协商缓存（no-cache），避免浏览器拿旧 JS/CSS 导致改动不生效。"""
    response = await call_next(request)
    if not request.url.path.startswith("/api/"):
        response.headers["Cache-Control"] = "no-cache"
    return response


def require_client(request: Request) -> str:
    """匿名 client id：前端生成并保存在 localStorage，会话与数据集按它隔离。"""
    client_id = (request.headers.get("X-Client-Id") or "").strip()
    if not CLIENT_ID_RE.match(client_id):
        raise HTTPException(status_code=400, detail="缺少或非法的 X-Client-Id。")
    return client_id


async def _require_free_session(session_id: str, client: str) -> None:
    """会话 id 已被别的 client 占用时按"不存在"处理，避免写入他人会话。"""
    owner = await asyncio.to_thread(history_store.owner_of, session_id)
    if owner is not None and owner != client:
        raise HTTPException(status_code=404, detail="会话不存在或已删除。")


class ChatRequest(BaseModel):
    config: dict = Field(default_factory=dict)
    session_id: str
    message: str
    dataset_ids: list[str] = Field(default_factory=list)


class ExportRequest(BaseModel):
    table: dict
    format: str = "csv"


class SemanticRequest(BaseModel):
    yaml: str = ""


@app.get("/api/health")
async def health() -> dict:
    return {"ok": True}


@app.get("/api/config/status")
async def config_status() -> dict:
    """服务端模型托管状态（仅返回是否已配置与模型名，绝不暴露密钥）。"""
    return server_config_status()


# ---------- 会话历史（PostgreSQL） ----------
@app.get("/api/sessions")
async def list_sessions(client: str = Depends(require_client)) -> dict:
    """当前 client 的历史会话列表，按最后一次消息时间倒序。"""
    return {"sessions": await asyncio.to_thread(history_store.list_sessions, client)}


@app.get("/api/sessions/{session_id}")
async def get_session(session_id: str, client: str = Depends(require_client)) -> dict:
    detail = await asyncio.to_thread(history_store.get_session, session_id, client)
    if detail is None:
        raise HTTPException(status_code=404, detail="会话不存在或已删除。")
    return detail


def _cleanup_session_files(session_id: str, detail: dict | None) -> None:
    store.clear_session(session_id)
    semantic_store.delete(session_id)
    if detail:
        for msg in detail.get("messages", []):
            meta = msg.get("meta") or {}
            for ch in meta.get("charts") or []:
                if isinstance(ch, dict) and ch.get("chart_id"):
                    delete_chart(ch["chart_id"])


@app.delete("/api/sessions/{session_id}")
async def delete_session(session_id: str, client: str = Depends(require_client)) -> dict:
    detail = await asyncio.to_thread(history_store.get_session, session_id, client)
    if not await asyncio.to_thread(history_store.delete_session, session_id, client):
        raise HTTPException(status_code=404, detail="会话不存在或已删除。")
    await asyncio.to_thread(_cleanup_session_files, session_id, detail)
    return {"ok": True}


# ---------- 数据集 ----------
@app.post("/api/datasets")
async def upload_dataset(session_id: str = Form(...), file: UploadFile = File(...),
                         client: str = Depends(require_client)) -> dict:
    filename = file.filename or ""
    suffix = Path(filename).suffix.lower()
    if suffix not in ALLOWED_EXTENSIONS:
        raise HTTPException(status_code=400,
                            detail=f"仅支持 {sorted(ALLOWED_EXTENSIONS)} 文件，收到：{suffix or '(无扩展名)'}")
    raw = await file.read()
    if len(raw) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=400, detail="文件超过 50MB 上限。")
    if not raw:
        raise HTTPException(status_code=400, detail="文件为空。")
    await _require_free_session(session_id, client)
    if not await asyncio.to_thread(history_store.owns, session_id, client):
        await asyncio.to_thread(
            history_store.ensure_session, session_id, fallback_title(filename), client
        )
    try:
        dataset = await asyncio.to_thread(store.add, session_id, filename, raw)
    except DataParseError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return dataset.summary()


@app.get("/api/datasets/{session_id}")
async def list_datasets(session_id: str, client: str = Depends(require_client)) -> dict:
    """某会话当前可用的数据集（Parquet 磁盘持久化，服务重启后可自动恢复）。"""
    if not await asyncio.to_thread(history_store.owns, session_id, client):
        raise HTTPException(status_code=404, detail="会话不存在或已删除。")
    return {"datasets": await asyncio.to_thread(store.list, session_id)}


@app.delete("/api/datasets/{session_id}/{dataset_id}")
async def delete_dataset(session_id: str, dataset_id: str,
                         client: str = Depends(require_client)) -> dict:
    if not await asyncio.to_thread(history_store.owns, session_id, client):
        raise HTTPException(status_code=404, detail="会话不存在或已删除。")
    removed = await asyncio.to_thread(store.remove, session_id, dataset_id)
    if not removed:
        raise HTTPException(status_code=404, detail="数据集不存在或已移除。")
    return {"ok": True}


@app.get("/api/charts/{chart_id}")
async def chart_png(chart_id: str) -> Response:
    """沙箱产出的图表 PNG（磁盘持久化，24 小时后过期）。"""
    raw = await asyncio.to_thread(get_chart, chart_id)
    if raw is None:
        raise HTTPException(status_code=404, detail="图表不存在或已过期。")
    return Response(content=raw, media_type="image/png",
                    headers={"Content-Disposition": f'inline; filename="{chart_id}.png"'})


# ---------- 结果表导出 ----------
@app.post("/api/export")
async def export_table(req: ExportRequest) -> Response:
    try:
        raw, media_type, filename = await asyncio.to_thread(
            table_to_bytes, req.table, req.format.strip().lower()
        )
    except ExportError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return Response(
        content=raw, media_type=media_type,
        headers={"Content-Disposition":
                 f'attachment; filename="result.{filename.rsplit(".", 1)[-1]}";'
                 f" filename*=UTF-8''{quote(filename)}"})


# ---------- 业务语义层（YAML） ----------
@app.get("/api/semantic/{session_id}")
async def get_semantic(session_id: str, client: str = Depends(require_client)) -> dict:
    await _require_free_session(session_id, client)
    raw = await asyncio.to_thread(semantic_store.get_raw, session_id)
    return {"yaml": raw, "template": DEFAULT_SEMANTIC_TEMPLATE, "configured": bool(raw.strip())}


@app.put("/api/semantic/{session_id}")
async def put_semantic(session_id: str, req: SemanticRequest,
                       client: str = Depends(require_client)) -> dict:
    await _require_free_session(session_id, client)
    if not await asyncio.to_thread(history_store.owns, session_id, client):
        await asyncio.to_thread(history_store.ensure_session, session_id, "新会话", client)
    try:
        parsed = await asyncio.to_thread(semantic_store.set_raw, session_id, req.yaml)
    except SemanticError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {"ok": True, "configured": bool(parsed), "parsed": parsed}


@app.delete("/api/semantic/{session_id}")
async def delete_semantic(session_id: str, client: str = Depends(require_client)) -> dict:
    await _require_free_session(session_id, client)
    await asyncio.to_thread(semantic_store.delete, session_id)
    return {"ok": True}


# ---------- 对话 ----------
def _sse(event: dict) -> str:
    return "data: " + json.dumps(event, ensure_ascii=False) + "\n\n"


def _load_chat_inputs(session_id: str, dataset_ids: list[str]) -> tuple[list, dict, str | None]:
    datasets = []
    for dataset_id in dataset_ids:
        ds = store.get(session_id, dataset_id)
        if ds is None:
            return [], {}, dataset_id
        datasets.append(ds)
    return datasets, semantic_store.get_parsed(session_id), None


@app.post("/api/chat")
async def chat(req: ChatRequest, client: str = Depends(require_client)) -> StreamingResponse:
    """流式对话：SSE 事件依次为 plan / result / delta / done（可选 suggestions / title，异常为 error）。"""
    session_id = req.session_id.strip()
    if not session_id:
        raise HTTPException(status_code=400, detail="缺少 session_id。")
    await _require_free_session(session_id, client)
    try:
        cfg = ModelConfig.from_dict(req.config)
    except LLMError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    datasets, semantic, missing_id = await asyncio.to_thread(
        _load_chat_inputs, session_id, req.dataset_ids
    )
    if missing_id is not None:
        raise HTTPException(status_code=400,
                            detail=f"数据集 {missing_id} 不存在或已被移除。")

    prep = agent.PreparedData(datasets=datasets, semantic=semantic)
    question = req.message.strip()
    if not question:
        raise HTTPException(status_code=400, detail="消息不能为空。")

    # 历史以服务端存储为准（含上一轮的结果表/图表/代码），不信任前端传来的历史
    session = await asyncio.to_thread(history_store.get_session, session_id, client) or {}
    history = session.get("messages") or []
    first_turn = not history
    await asyncio.to_thread(
        history_store.ensure_session, session_id, fallback_title(question), client
    )
    title_task = asyncio.create_task(agent.generate_title(cfg, question)) if first_turn else None

    async def event_stream():
        try:
            async for event in agent.run_chat_stream(cfg, prep, question, history):
                if event["type"] == "done":
                    await asyncio.to_thread(
                        history_store.append_message, session_id, "user", question
                    )
                    await asyncio.to_thread(
                        history_store.append_message,
                        session_id, "assistant", event.get("answer") or "",
                        meta={"table": event.get("table"), "charts": event.get("charts"),
                              "specs": event.get("specs"), "code": event.get("code"),
                              "clarify_options": event.get("clarify_options")})
                    event["session_id"] = session_id
                    event["first_turn"] = first_turn
                elif event["type"] == "suggestions":
                    await asyncio.to_thread(
                        history_store.update_last_meta,
                        session_id, "assistant", {"suggestions": event.get("items") or []})
                yield _sse(event)
            if title_task is not None:
                try:
                    title = await asyncio.wait_for(title_task, timeout=TITLE_WAIT_SECONDS)
                except Exception:  # 标题生成失败仅保留兜底标题，不影响本轮回答
                    title = ""
                if title:
                    await asyncio.to_thread(history_store.set_title, session_id, title)
                    yield _sse({"type": "title", "title": title, "session_id": session_id})
        except LLMError as exc:
            yield _sse({"type": "error", "message": str(exc)})
        except Exception as exc:  # 兜底：流已开启，不能再改 HTTP 状态码
            yield _sse({"type": "error", "message": f"服务端错误：{exc}"})
        finally:
            if title_task is not None and not title_task.done():
                title_task.cancel()

    return StreamingResponse(
        event_stream(), media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


FRONTEND_DIR = Path(__file__).resolve().parent.parent / "frontend"
app.mount("/", StaticFiles(directory=FRONTEND_DIR, html=True), name="frontend")
