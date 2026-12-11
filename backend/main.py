"""ChatBI P0 后端入口：FastAPI + 静态托管前端。

启动（仓库根目录）：uvicorn backend.main:app --port 8000
"""
from __future__ import annotations

import asyncio
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from backend import agent
from backend.charts import delete_chart, get_chart
from backend.data_store import ALLOWED_EXTENSIONS, DataParseError, store
from backend.history_store import fallback_title, history_store
from backend.llm import LLMError, ModelConfig, chat_completion  # noqa: F401  (re-export)
from backend.url_guard import UnsafeURLError

MAX_UPLOAD_BYTES = 20 * 1024 * 1024  # 20MB
TITLE_WAIT_SECONDS = 30

app = FastAPI(title="ChatBI Agent P0")


@app.middleware("http")
async def no_cache_frontend(request: Request, call_next):
    """静态前端一律协商缓存（no-cache），避免浏览器拿旧 JS/CSS 导致改动不生效。"""
    response = await call_next(request)
    if not request.url.path.startswith("/api/"):
        response.headers["Cache-Control"] = "no-cache"
    return response


class ChatRequest(BaseModel):
    config: dict = Field(default_factory=dict)
    session_id: str
    message: str
    history: list[dict] = Field(default_factory=list)
    dataset_ids: list[str] = Field(default_factory=list)


@app.get("/api/health")
async def health() -> dict:
    return {"ok": True}


# ---------- 会话历史（SQLite） ----------
@app.get("/api/sessions")
async def list_sessions() -> dict:
    """历史会话列表，按最后一次消息时间倒序。"""
    return {"sessions": history_store.list_sessions()}


@app.get("/api/sessions/{session_id}")
async def get_session(session_id: str) -> dict:
    detail = history_store.get_session(session_id)
    if detail is None:
        raise HTTPException(status_code=404, detail="会话不存在或已删除。")
    return detail


@app.delete("/api/sessions/{session_id}")
async def delete_session(session_id: str) -> dict:
    detail = history_store.get_session(session_id)
    if not history_store.delete_session(session_id):
        raise HTTPException(status_code=404, detail="会话不存在或已删除。")
    store.clear_session(session_id)
    if detail:
        for msg in detail.get("messages", []):
            meta = msg.get("meta") or {}
            for ch in meta.get("charts") or []:
                if isinstance(ch, dict) and ch.get("chart_id"):
                    delete_chart(ch["chart_id"])
    return {"ok": True}


# ---------- 数据集 ----------
@app.post("/api/datasets")
async def upload_dataset(session_id: str = Form(...), file: UploadFile = File(...)) -> dict:
    filename = file.filename or ""
    suffix = Path(filename).suffix.lower()
    if suffix not in ALLOWED_EXTENSIONS:
        raise HTTPException(status_code=400,
                            detail=f"仅支持 {sorted(ALLOWED_EXTENSIONS)} 文件，收到：{suffix or '(无扩展名)'}")
    raw = await file.read()
    if len(raw) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=400, detail="文件超过 20MB 上限。")
    if not raw:
        raise HTTPException(status_code=400, detail="文件为空。")
    try:
        dataset = store.add(session_id, filename, raw)
    except DataParseError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return dataset.summary()


@app.get("/api/datasets/{session_id}")
async def list_datasets(session_id: str) -> dict:
    """某会话当前可用的数据集（服务重启后为空属预期）。"""
    return {"datasets": store.list(session_id)}


@app.delete("/api/datasets/{session_id}/{dataset_id}")
async def delete_dataset(session_id: str, dataset_id: str) -> dict:
    removed = store.remove(session_id, dataset_id)
    if not removed:
        raise HTTPException(status_code=404, detail="数据集不存在或已移除。")
    return {"ok": True}


@app.get("/api/charts/{chart_id}")
async def chart_png(chart_id: str) -> Response:
    """沙箱产出的图表 PNG（磁盘持久化，历史会话回放与下载共用）。"""
    raw = get_chart(chart_id)
    if raw is None:
        raise HTTPException(status_code=404, detail="图表不存在或已过期。")
    return Response(content=raw, media_type="image/png",
                    headers={"Content-Disposition": f'inline; filename="{chart_id}.png"'})


# ---------- 对话 ----------
@app.post("/api/chat")
async def chat(req: ChatRequest) -> dict:
    session_id = req.session_id.strip()
    if not session_id:
        raise HTTPException(status_code=400, detail="缺少 session_id。")
    try:
        cfg = ModelConfig.from_dict(req.config)
    except LLMError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    datasets = []
    for dataset_id in req.dataset_ids:
        ds = store.get(session_id, dataset_id)
        if ds is None:
            raise HTTPException(status_code=400,
                                detail=f"数据集 {dataset_id} 不存在，可能已被移除或服务器已重启。")
        datasets.append(ds)

    prep = agent.PreparedData(datasets=datasets)
    question = req.message.strip()
    if not question:
        raise HTTPException(status_code=400, detail="消息不能为空。")

    # 首轮：先落一个兜底标题会话，并行调用模型生成 8~15 字语义标题
    first_turn = not history_store.has_messages(session_id)
    history_store.ensure_session(session_id, fallback_title(question))
    title_task = asyncio.create_task(agent.generate_title(cfg, question)) if first_turn else None

    try:
        result = await agent.run_chat(cfg, prep, question, req.history)
    except LLMError as exc:
        if title_task is not None:
            title_task.cancel()
            try:
                await title_task
            except BaseException:
                pass
        status = 400 if isinstance(exc.__cause__, UnsafeURLError) else 502
        raise HTTPException(status_code=status, detail=str(exc)) from exc
    except Exception:
        if title_task is not None:
            title_task.cancel()
            try:
                await title_task
            except BaseException:
                pass
        raise

    history_store.append_message(session_id, "user", question)
    history_store.append_message(
        session_id, "assistant", result.get("answer") or "",
        meta={"table": result.get("table"), "charts": result.get("charts"),
              "code": result.get("code")})

    title = ""
    if title_task is not None:
        try:
            title = await asyncio.wait_for(title_task, timeout=TITLE_WAIT_SECONDS)
        except Exception:  # 标题生成失败仅保留兜底标题，不影响本轮回答
            title = ""
        if title:
            history_store.set_title(session_id, title)

    head = history_store.get_session(session_id)
    return {**result, "session_id": session_id,
            "title": (head or {}).get("title", ""), "first_turn": first_turn}


FRONTEND_DIR = Path(__file__).resolve().parent.parent / "frontend"
app.mount("/", StaticFiles(directory=FRONTEND_DIR, html=True), name="frontend")
