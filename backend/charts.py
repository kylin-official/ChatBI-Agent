"""图表存储：沙箱产出的 PNG 以随机 id 持久化到磁盘，经 /api/charts/{id} 提供查看与下载。

id 为 12 位十六进制（uuid4 截断），读取前先用正则校验，杜绝路径穿越；历史会话重启后仍可回放。
"""
from __future__ import annotations

import base64
import binascii
import re
import uuid
from pathlib import Path

MAX_CHART_BYTES = 8 * 1024 * 1024  # 单图 8MB 上限
CHART_DIR = Path(__file__).resolve().parent / "data" / "charts"
_ID_RE = re.compile(r"^[0-9a-f]{12}$")


def put_chart(b64_text: str, index: int) -> dict | None:
    """解码并保存一张图，返回 {chart_id, url, name}；数据异常返回 None。"""
    try:
        raw = base64.b64decode(b64_text, validate=True)
    except (binascii.Error, ValueError):
        return None
    if not raw or len(raw) > MAX_CHART_BYTES:
        return None
    chart_id = uuid.uuid4().hex[:12]
    CHART_DIR.mkdir(parents=True, exist_ok=True)
    (CHART_DIR / f"{chart_id}.png").write_bytes(raw)
    return {"chart_id": chart_id, "url": f"/api/charts/{chart_id}",
            "name": f"chart-{index}.png"}


def get_chart(chart_id: str) -> bytes | None:
    if not _ID_RE.match(chart_id or ""):
        return None
    path = CHART_DIR / f"{chart_id}.png"
    if not path.is_file():
        return None
    return path.read_bytes()


def delete_chart(chart_id: str) -> bool:
    """删除持久化图表 PNG（id 经正则校验防路径穿越）。"""
    if not _ID_RE.match(chart_id or ""):
        return False
    path = CHART_DIR / f"{chart_id}.png"
    try:
        path.unlink()
        return True
    except FileNotFoundError:
        return False
    except OSError:
        return False
