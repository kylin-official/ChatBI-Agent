"""轻量 YAML 语义层：定义指标口径、同义词、默认时间列与字段业务说明。"""
from __future__ import annotations

import re
import uuid
from pathlib import Path

import yaml

from backend.data_store import DATASETS_DIR

_SAFE_ID_RE = re.compile(r"^[0-9a-zA-Z_-]{1,64}$")

DEFAULT_SEMANTIC_TEMPLATE = """# 轻量业务语义层（YAML）
# 保存后会自动注入分析规划 Prompt，统一指标口径与业务黑话
description: 销售与订单分析数据集
default_time_column: ""
synonyms:
  # 示例：华东: ["上海", "江苏", "浙江"]
metrics:
  # 示例：
  # - name: 客单价
  #   formula: SUM(销售额) / COUNT(DISTINCT 订单ID)
  #   description: 仅统计已成交订单
columns:
  # 示例：
  # amount:
  #   alias: 销售额
  #   description: 订单实付金额（元）
"""


class SemanticError(ValueError):
    """语义层 YAML 解析或结构校验失败。"""


def parse_semantic_yaml(raw_yaml: str) -> dict:
    """解析并校验语义层 YAML，返回规范化后的字典。"""
    text = (raw_yaml or "").strip()
    if not text:
        return {}
    try:
        data = yaml.safe_load(text)
    except yaml.YAMLError as exc:
        raise SemanticError(f"YAML 语法错误：{exc}") from exc
    if data is None:
        return {}
    if not isinstance(data, dict):
        raise SemanticError("语义层根节点必须是 YAML 对象（键值对）。")

    out: dict = {}
    if data.get("description"):
        out["description"] = str(data["description"]).strip()
    if data.get("default_time_column"):
        out["default_time_column"] = str(data["default_time_column"]).strip()

    synonyms = data.get("synonyms")
    if synonyms is not None:
        if not isinstance(synonyms, dict):
            raise SemanticError("synonyms 必须是映射对象（key: value）。")
        out["synonyms"] = {str(k).strip(): v for k, v in synonyms.items() if str(k).strip()}

    metrics = data.get("metrics")
    if metrics is not None:
        if not isinstance(metrics, list):
            raise SemanticError("metrics 必须是列表。")
        clean_metrics = []
        for idx, item in enumerate(metrics, start=1):
            if not isinstance(item, dict) or not str(item.get("name") or "").strip():
                raise SemanticError(f"metrics 第 {idx} 项缺少 name 字段。")
            clean_metrics.append({
                "name": str(item["name"]).strip(),
                "formula": str(item.get("formula") or "").strip(),
                "description": str(item.get("description") or "").strip(),
            })
        if clean_metrics:
            out["metrics"] = clean_metrics

    columns = data.get("columns")
    if columns is not None:
        if not isinstance(columns, dict):
            raise SemanticError("columns 必须是映射对象（列名: {alias, description}）。")
        clean_cols: dict[str, dict] = {}
        for k, v in columns.items():
            col_name = str(k).strip()
            if not col_name:
                continue
            if isinstance(v, str):
                clean_cols[col_name] = {"alias": v.strip(), "description": ""}
            elif isinstance(v, dict):
                clean_cols[col_name] = {
                    "alias": str(v.get("alias") or "").strip(),
                    "description": str(v.get("description") or "").strip(),
                }
            else:
                raise SemanticError(f"columns.{col_name} 必须是字符串或对象。")
        if clean_cols:
            out["columns"] = clean_cols

    return out


def format_semantic_prompt(cfg: dict) -> str:
    """将规范化语义层格式化为紧凑的 Prompt 约束文本。"""
    if not cfg:
        return ""
    lines = ["[业务语义层（请严格遵守以下口径、同义词与字段含义）]"]
    if cfg.get("description"):
        lines.append(f"- 业务背景：{cfg['description']}")
    if cfg.get("default_time_column"):
        lines.append(f"- 默认时间列：{cfg['default_time_column']}")
    if cfg.get("synonyms"):
        syn_items = [
            f"{k} => {', '.join(map(str, v)) if isinstance(v, list) else v}"
            for k, v in cfg["synonyms"].items()
        ]
        lines.append("- 业务同义词：" + "；".join(syn_items))
    if cfg.get("metrics"):
        lines.append("- 标准指标口径：")
        for m in cfg["metrics"]:
            desc = f"（{m['description']}）" if m.get("description") else ""
            formula = f" = `{m['formula']}`" if m.get("formula") else ""
            lines.append(f"  - {m['name']}{formula}{desc}")
    if cfg.get("columns"):
        lines.append("- 字段业务说明：")
        for col, meta in cfg["columns"].items():
            alias = f"（别名：{meta['alias']}）" if meta.get("alias") else ""
            desc = f"：{meta['description']}" if meta.get("description") else ""
            lines.append(f"  - {col}{alias}{desc}")
    return "\n".join(lines)


class SemanticStore:
    def __init__(self, base_dir: Path | None = None) -> None:
        self._base_dir = base_dir

    @property
    def base_dir(self) -> Path:
        return self._base_dir if self._base_dir is not None else DATASETS_DIR

    def _path(self, session_id: str) -> Path:
        folder = session_id if _SAFE_ID_RE.match(session_id) else uuid.uuid5(uuid.NAMESPACE_OID, session_id).hex
        return self.base_dir / folder / "semantic.yaml"

    def get_raw(self, session_id: str) -> str:
        p = self._path(session_id)
        if not p.exists():
            return ""
        return p.read_text(encoding="utf-8")

    def get_parsed(self, session_id: str) -> dict:
        raw = self.get_raw(session_id)
        if not raw.strip():
            return {}
        try:
            return parse_semantic_yaml(raw)
        except SemanticError:
            return {}

    def set_raw(self, session_id: str, raw_yaml: str) -> dict:
        parsed = parse_semantic_yaml(raw_yaml)
        p = self._path(session_id)
        if not raw_yaml.strip():
            if p.exists():
                p.unlink()
            return {}
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(raw_yaml, encoding="utf-8")
        return parsed

    def delete(self, session_id: str) -> None:
        p = self._path(session_id)
        if p.exists():
            p.unlink()


semantic_store = SemanticStore()
