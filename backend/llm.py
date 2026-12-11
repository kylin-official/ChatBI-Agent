"""OpenAI 兼容 /chat/completions 客户端（httpx 直连，不依赖 SDK）。

所有出站请求先经 url_guard 校验（仅 http/https，拒绝本机/私有/保留地址）。
"""
from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator
from dataclasses import dataclass

import httpx

from backend.url_guard import UnsafeURLError, validate_http_url

REQUEST_TIMEOUT_SECONDS = 120


class LLMError(RuntimeError):
    """面向用户的模型调用错误，message 可直接展示到前端。"""


@dataclass
class ModelConfig:
    base_url: str
    api_key: str
    model: str

    @classmethod
    def from_dict(cls, raw: dict) -> "ModelConfig":
        cfg = cls(
            base_url=(raw or {}).get("base_url", "").strip(),
            api_key=(raw or {}).get("api_key", "").strip(),
            model=(raw or {}).get("model", "").strip(),
        )
        if not cfg.base_url:
            raise LLMError("缺少模型 Base URL，请先在设置中配置。")
        if not cfg.model:
            raise LLMError("缺少模型名称，请先在设置中配置。")
        return cfg


def completions_url(base_url: str) -> str:
    url = base_url.rstrip("/")
    if url.endswith("/chat/completions"):
        return url
    if not url.endswith("/v1"):
        url += "/v1"
    return url + "/chat/completions"


async def chat_completion(cfg: ModelConfig, messages: list[dict],
                          temperature: float = 0.1) -> str:
    """调用一次 chat completions，返回首个 choice 的文本内容。"""
    endpoint = completions_url(cfg.base_url)
    try:
        # DNS 解析是阻塞调用，放线程池避免卡住事件循环
        await asyncio.to_thread(validate_http_url, endpoint)
    except UnsafeURLError as exc:
        raise LLMError(str(exc)) from exc

    payload = {"model": cfg.model, "messages": messages, "temperature": temperature}
    headers = {"Content-Type": "application/json"}
    if cfg.api_key:
        headers["Authorization"] = f"Bearer {cfg.api_key}"

    try:
        async with httpx.AsyncClient(timeout=REQUEST_TIMEOUT_SECONDS) as client:
            resp = await client.post(endpoint, json=payload, headers=headers)
    except httpx.HTTPError as exc:
        raise LLMError(f"无法连接模型服务：{exc.__class__.__name__} {exc}") from exc

    if resp.status_code != 200:
        snippet = resp.text[:500]
        raise LLMError(f"模型服务返回 HTTP {resp.status_code}：{snippet}")
    try:
        data = resp.json()
        content = data["choices"][0]["message"]["content"]
    except (ValueError, KeyError, IndexError, TypeError) as exc:
        raise LLMError(f"模型返回内容无法解析：{resp.text[:300]}") from exc
    if not isinstance(content, str) or not content.strip():
        raise LLMError("模型返回了空内容。")
    return content


async def stream_chat_completion(cfg: ModelConfig, messages: list[dict],
                                 temperature: float = 0.1) -> AsyncIterator[str]:
    """流式调用，逐段产出文本增量（OpenAI 兼容的 SSE：data: {choices[0].delta.content}）。"""
    endpoint = completions_url(cfg.base_url)
    try:
        await asyncio.to_thread(validate_http_url, endpoint)
    except UnsafeURLError as exc:
        raise LLMError(str(exc)) from exc

    payload = {"model": cfg.model, "messages": messages, "temperature": temperature, "stream": True}
    headers = {"Content-Type": "application/json"}
    if cfg.api_key:
        headers["Authorization"] = f"Bearer {cfg.api_key}"

    try:
        async with httpx.AsyncClient(timeout=REQUEST_TIMEOUT_SECONDS) as client:
            async with client.stream("POST", endpoint, json=payload, headers=headers) as resp:
                if resp.status_code != 200:
                    body = (await resp.aread()).decode("utf-8", "replace")
                    raise LLMError(f"模型服务返回 HTTP {resp.status_code}：{body[:500]}")
                async for line in resp.aiter_lines():
                    if not line.startswith("data:"):
                        continue
                    data = line[5:].strip()
                    if data == "[DONE]":
                        break
                    try:
                        chunk = json.loads(data)
                    except json.JSONDecodeError:
                        continue
                    delta = (chunk.get("choices") or [{}])[0].get("delta", {}).get("content")
                    if isinstance(delta, str) and delta:
                        yield delta
    except httpx.HTTPError as exc:
        raise LLMError(f"无法连接模型服务：{exc.__class__.__name__} {exc}") from exc
