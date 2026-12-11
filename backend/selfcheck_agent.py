"""Agent 编排链路自检（用本地 mock OpenAI 服务，无需真实 API Key）。

用法（先起 mock，由本脚本自己 fork 进程实现）：python -m backend.selfcheck_agent
验证点：
1. planner 返回 code → 沙箱执行 → summarizer 输出结论 + 表格；
2. planner 返回 answer → 直接回答，不执行代码；
3. 第一次代码报错 → 自动带 traceback 重试一次；
4. 模型不按 JSON 输出 → 兜底为文字回答。
"""
from __future__ import annotations

import json
import os
import sys
import threading

# 确保本地 mock 服务不经过系统/环境代理
for _k in ("NO_PROXY", "no_proxy"):
    _cur = os.environ.get(_k, "")
    _items = [x.strip() for x in _cur.split(",") if x.strip()]
    for _host in ("127.0.0.1", "localhost"):
        if _host not in _items:
            _items.append(_host)
    os.environ[_k] = ",".join(_items)

import pandas as pd
from fastapi import FastAPI
from fastapi.responses import JSONResponse
from uvicorn.server import Server

import backend.llm as llm
from backend.agent import PreparedData, run_chat
from backend.data_store import store

app = FastAPI()
calls: list[dict] = []
scenario: dict = {"queue": []}


@app.post("/v1/chat/completions")
async def completions(body: dict):
    calls.append(body)
    reply = scenario["queue"].pop(0) if scenario["queue"] else json.dumps(
        {"mode": "answer", "answer": "默认mock"})
    return JSONResponse({"choices": [{"message": {"role": "assistant", "content": reply}}]})


# 自检专用：放行到本机 mock 的校验（生产路径仍强制拦截，见 selfcheck.py url_guard 用例）
llm.validate_http_url = lambda url: url

import uvicorn

config = uvicorn.Config(app, host="127.0.0.1", port=18123, log_level="error")
server = uvicorn.Server(config)
threading.Thread(target=server.run, daemon=True).start()


def main() -> int:
    import time

    for _ in range(50):
        import httpx

        try:
            httpx.get("http://127.0.0.1:18123/openapi.json", timeout=1)
            break
        except Exception:
            time.sleep(0.1)

    cfg = llm.ModelConfig(base_url="http://127.0.0.1:18123/v1", api_key="k", model="mock")
    ds = store.add("agent-selfcheck", "sales.csv",
                   "城市,销售额\n北京,10\n上海,20\n北京,30\n".encode())
    prep = PreparedData(datasets=[ds])
    failures: list[str] = []

    def check(name, cond, detail=""):
        print(f"[{'PASS' if cond else 'FAIL'}] {name}" + (f" — {detail}" if not cond else ""))
        if not cond:
            failures.append(name)

    import asyncio

    # 场景 1：代码 → 表格 → 总结
    calls.clear()
    scenario["queue"] = [
        json.dumps({"mode": "code", "reason": "聚合",
                    "code": "result = df_1.groupby('城市')['销售额'].sum()"}),
        "北京最高，上海次之。",
    ]
    res = asyncio.run(run_chat(cfg, prep, "各城市销售额合计", []))
    check("链路-代码到总结",
          res["answer"] == "北京最高，上海次之。" and res["table"] is not None
          and res["code"] and "groupby" in res["code"] and res["error"] is None, json.dumps(res, ensure_ascii=False))
    check("链路-表格内容", sorted((r[0], r[1]) for r in res["table"]["rows"]) == [("上海", 20), ("北京", 40)],
          json.dumps(res["table"], ensure_ascii=False))

    # 场景 2：直接回答
    scenario["queue"] = [json.dumps({"mode": "answer", "answer": "你好！我可以帮你分析数据。"})]
    res = asyncio.run(run_chat(cfg, prep, "你好", []))
    check("链路-直接回答", res["answer"].startswith("你好！") and res["table"] is None and res["code"] is None,
          json.dumps(res, ensure_ascii=False))

    # 场景 3：错误代码自动重试
    calls.clear()
    scenario["queue"] = [
        json.dumps({"mode": "code", "reason": "先写错", "code": "result = df_1['不存在的列'].sum()"}),
        json.dumps({"mode": "code", "reason": "修正", "code": "result = df_1['销售额'].sum()"}),
        "合计 60。",
    ]
    res = asyncio.run(run_chat(cfg, prep, "总销售额", []))
    check("链路-自动重试", res["answer"] == "合计 60。" and "销售额'].sum()" in res["code"]
          and len(calls) == 3, json.dumps(res, ensure_ascii=False))
    retry_ctx = json.dumps(calls[1], ensure_ascii=False)
    check("链路-重试携带报错", "KeyError" in retry_ctx or "不存在" in retry_ctx, retry_ctx[-300:])

    # 场景 4：模型不输出 JSON → 兜底文字回答
    scenario["queue"] = ["我觉得直接告诉你结果就好，不需要代码。"]
    res = asyncio.run(run_chat(cfg, prep, "随便聊聊", []))
    check("链路-非JSON兜底", res["answer"].startswith("我觉得") and res["code"] is None)

    # 场景 5：代码执行仍失败 → 返回失败说明而非崩溃
    scenario["queue"] = [
        json.dumps({"mode": "code", "reason": "x", "code": "result = 1/0"}),
        json.dumps({"mode": "code", "reason": "x", "code": "result = 2/0"}),
    ]
    res = asyncio.run(run_chat(cfg, prep, "制造错误", []))
    check("链路-失败可见", res["error"] and "ZeroDivisionError" in res["error"]
          and "执行失败" in res["answer"], json.dumps(res, ensure_ascii=False)[:300])

    server.should_exit = True
    print()
    if failures:
        print(f"Agent 自检失败 {len(failures)} 项：{failures}")
        return 1
    print("Agent 链路自检全部通过")
    return 0


if __name__ == "__main__":
    sys.exit(main())
