"""端到端演示服务器（仅供 UI 验收，非生产入口）：

- 在 18123 起一个固定应答的 mock OpenAI 兼容服务；
- 仅在【本测试进程】放行 url_guard（生产代码不变，8000 端口服务仍严格拦截）；
- 在 8001 跑真实的 backend.main:app（上传/对话/静态前端全部真实路由）。

用法：python -m backend.e2e_demo   然后打开 http://127.0.0.1:8001
"""
from __future__ import annotations

import asyncio
import json
import os
import threading

# 确保本地 mock 服务不经过系统/环境代理
for _k in ("NO_PROXY", "no_proxy"):
    _cur = os.environ.get(_k, "")
    _items = [x.strip() for x in _cur.split(",") if x.strip()]
    for _host in ("127.0.0.1", "localhost"):
        if _host not in _items:
            _items.append(_host)
    os.environ[_k] = ",".join(_items)

import backend.llm as llm

# 测试进程内放行本机 mock 地址（生产路径仍由 selfcheck.py 验证拦截行为）
llm.validate_http_url = lambda url: url

from fastapi import FastAPI  # noqa: E402
from fastapi.responses import StreamingResponse  # noqa: E402
from uvicorn.config import Config  # noqa: E402
from uvicorn.server import Server  # noqa: E402

from backend.main import app as main_app  # noqa: E402

mock = FastAPI()


@mock.post("/v1/chat/completions")
async def completions(body: dict):
    systems = "\n".join(m.get("content", "") for m in body.get("messages", [])
                        if m.get("role") == "system")
    if "请基于执行结果" in systems:
        content = "根据执行结果：北京销售额合计最高（40），上海为 20。已生成柱状图供查看。"
    elif "追问推荐器" in systems:
        content = json.dumps(["按月份看销售额趋势", "哪个城市占比最高"], ensure_ascii=False)
    elif "会话标题生成器" in systems:
        content = "各城市销售额与图表分析"
    else:
        content = json.dumps({
            "mode": "code",
            "reason": "按城市汇总销售额并绘制柱状图",
            "code": (
                "agg = df_1.groupby('城市')['销售额'].sum().sort_values(ascending=False)\n"
                "chart_spec = {\n"
                "    'title': {'text': '各城市销售额合计'},\n"
                "    'xAxis': {'type': 'category', 'data': [str(i) for i in agg.index]},\n"
                "    'yAxis': {'type': 'value'},\n"
                "    'series': [{'type': 'bar', 'data': [float(v) for v in agg.values]}],\n"
                "}\n"
                "result = agg"
            ),
        }, ensure_ascii=False)
    if not body.get("stream"):
        return {"choices": [{"message": {"role": "assistant", "content": content}}]}
    return StreamingResponse(_sse_chunks(content), media_type="text/event-stream")


async def _sse_chunks(content: str):
    """把整段内容切成小块按 SSE 吐出，便于在前端观察流式效果。"""
    for i in range(0, len(content), 6):
        chunk = {"choices": [{"delta": {"content": content[i:i + 6]}}]}
        yield "data: " + json.dumps(chunk, ensure_ascii=False) + "\n\n"
        await asyncio.sleep(0.05)
    yield "data: [DONE]\n\n"


def start_mock() -> Server:
    srv = Server(Config(mock, host="127.0.0.1", port=18123, log_level="error"))
    threading.Thread(target=srv.run, daemon=True).start()
    return srv


if __name__ == "__main__":
    start_mock()
    Server(Config(main_app, host="127.0.0.1", port=8001)).run()
