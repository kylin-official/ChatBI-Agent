"""结果表导出：把前端展示的结果表转成 CSV / XLSX 字节流。"""
from __future__ import annotations

import io
import re

import pandas as pd

MAX_EXPORT_ROWS = 20000
MAX_EXPORT_COLUMNS = 200
_UNSAFE_NAME = re.compile(r"[^\w\u4e00-\u9fff.-]+")

FORMATS = {
    "csv": ("text/csv; charset=utf-8", "csv"),
    "xlsx": ("application/vnd.openxmlformats-officedocument.spreadsheetml.sheet", "xlsx"),
}


class ExportError(ValueError):
    pass


def safe_filename(name: str, ext: str) -> str:
    base = _UNSAFE_NAME.sub("_", str(name or "").strip())[:60].strip("._")
    return f"{base or 'result'}.{ext}"


def table_to_bytes(table: dict, fmt: str) -> tuple[bytes, str, str]:
    """返回 (字节, media_type, 文件名)。table 形如 {columns, rows}。"""
    if fmt not in FORMATS:
        raise ExportError(f"仅支持 {sorted(FORMATS)} 格式，收到：{fmt}")
    columns = table.get("columns")
    rows = table.get("rows")
    if not isinstance(columns, list) or not columns or not isinstance(rows, list):
        raise ExportError("缺少可导出的表格数据。")
    if len(columns) > MAX_EXPORT_COLUMNS:
        raise ExportError(f"列数超过 {MAX_EXPORT_COLUMNS} 上限。")
    if len(rows) > MAX_EXPORT_ROWS:
        raise ExportError(f"行数超过 {MAX_EXPORT_ROWS} 上限。")

    width = len(columns)
    normalized = []
    for row in rows:
        cells = row if isinstance(row, list) else [row]
        normalized.append((cells + [None] * width)[:width])
    df = pd.DataFrame(normalized, columns=[str(c) for c in columns])

    media_type, ext = FORMATS[fmt]
    filename = safe_filename(table.get("name") or "result", ext)
    if fmt == "csv":
        # 带 BOM，Excel 直接打开中文不乱码
        return df.to_csv(index=False).encode("utf-8-sig"), media_type, filename
    buf = io.BytesIO()
    df.to_excel(buf, index=False, engine="openpyxl")
    return buf.getvalue(), media_type, filename
