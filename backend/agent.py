"""Agent 编排：规划（生成 Pandas 代码）→ 沙箱执行（带一次自动纠错重试）→ 总结。"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass

from backend.data_store import Dataset
from backend.executor import run_in_sandbox
from backend.llm import LLMError, ModelConfig, chat_completion

MAX_HISTORY_MESSAGES = 12
SUMMARY_RESULT_CHAR_LIMIT = 3000

PLANNER_SYSTEM = """你是 ChatBI 数据分析 Agent。你会看到用户已上传数据集的结构信息，
可用变量为 df_1、df_2…（均为 pandas DataFrame）。

请针对用户问题，只输出一个 JSON 对象（不要任何多余文字或代码围栏），两种格式二选一：
1) 需要基于数据计算/筛选/聚合时：
{"mode": "code", "reason": "一句话说明思路", "code": "完整的 Python/Pandas 代码"}
2) 无需操作数据即可回答（闲聊、解释、已给出结果的分析）时：
{"mode": "answer", "answer": "中文回答"}

code 的硬性要求：
- 只能使用已提供的 df_i 变量与 pandas(numpy 可用，别名 pd/np)；
- 支持库仅限 pandas/numpy/math/statistics/datetime/json/re/itertools/functools/collections/matplotlib/seaborn，
  禁止读写文件、网络、系统调用；
- 必须把最终要展示/分析的对象（DataFrame / Series / 数值 / 字典 / 列表）赋给变量 result；
- 列名、取值大小写必须与 schema 完全一致；
- 代码尽量简短（30 行以内），结果行数较多时用 head(100) 截断。

数据可视化（二维图表）：
- 当图表比纯表格更直观时（对比、趋势、分布、占比），用 matplotlib（import matplotlib.pyplot as plt）
  或 seaborn（import seaborn as sns）绘制柱状图/折线图/散点图/直方图/箱线图/热力图等二维图；
- 正常调用 plt.figure()/plt.bar()/sns.xxxplot() 即可，图表会被自动捕获为 PNG 展示给用户；
  不要调用 plt.show()/plt.savefig()，中文标题标签可直接使用；
- 用户明确要求"只要表格"时不要绘图；只出图时 result 可不赋值。"""

SUMMARY_SYSTEM = """你是 ChatBI 数据分析 Agent。用户的问题、所用数据概况和代码执行结果如下。
请基于执行结果用简洁的中文给出结论：先直接回答问题，再给关键数字或要点。
不要编造结果中不存在的内容；结果被截断时如实说明。回答控制在 200 字左右。"""

TITLE_SYSTEM = """你是会话标题生成器。用户会给出对数据分析工具的第一个提问。
请用一个 8~15 个字的中文短语概括其大致含义（分析对象 + 意图），
例如"各城市销售额排名分析"、"缺失数据与质量检查"。
只输出标题本身：不要引号、书名号、句号或任何解释。"""


async def generate_title(cfg: ModelConfig, question: str) -> str:
    """为首次提问生成 8~15 字的会话标题；异常或长度离谱时返回空串（调用方保留兜底标题）。"""
    raw = await chat_completion(cfg, [
        {"role": "system", "content": TITLE_SYSTEM},
        {"role": "user", "content": question},
    ], temperature=0.3)
    first_line = (raw.strip().splitlines() or [""])[0]
    title = " ".join(first_line.strip("\"'“”‘’《》【】").split())
    if 4 <= len(title) <= 24:
        return title
    return ""


@dataclass
class PreparedData:
    """本次对话可用的数据集（含沙箱变量名）。"""

    datasets: list[Dataset]

    def sandbox_vars(self) -> dict[str, object]:
        return {f"df_{i + 1}": ds.df for i, ds in enumerate(self.datasets)}

    def brief(self) -> str:
        if not self.datasets:
            return "（当前没有已上传的数据集）"
        lines = []
        for i, ds in enumerate(self.datasets, start=1):
            cols = ", ".join(
                f"{c['name']}({c['dtype']}, 例: {c['samples']})" for c in ds.columns
            )
            lines.append(f"- df_{i} = 文件「{ds.name}」，{ds.df.shape[0]} 行 × {ds.df.shape[1]} 列；列：{cols}")
        return "\n".join(lines)


def _clean_json_text(raw: str) -> str:
    text = raw.strip()
    fence = re.match(r"^```(?:json)?\s*(.*?)\s*```$", text, re.DOTALL)
    if fence:
        text = fence.group(1).strip()
    if not text.startswith("{"):
        start, end = text.find("{"), text.rfind("}")
        if start != -1 and end > start:
            text = text[start : end + 1]
    return text


def parse_plan(raw: str) -> dict:
    try:
        plan = json.loads(_clean_json_text(raw))
        if isinstance(plan, dict) and plan.get("mode") in ("code", "answer"):
            return plan
    except json.JSONDecodeError:
        pass
    # 兜底：模型没有按 JSON 输出时，整体作为文字回答
    return {"mode": "answer", "answer": raw.strip()}


def _plan_messages(prep: PreparedData, history: list[dict], question: str) -> list[dict]:
    messages = [
        {"role": "system", "content": PLANNER_SYSTEM},
        {"role": "system", "content": "已上传数据集：\n" + prep.brief()},
    ]
    for item in history[-MAX_HISTORY_MESSAGES:]:
        if item.get("role") in ("user", "assistant") and isinstance(item.get("content"), str):
            messages.append({"role": item["role"], "content": item["content"]})
    messages.append({"role": "user", "content": question})
    return messages


def _result_for_summary(out: dict) -> str:
    parts = []
    stdout = (out.get("stdout") or "").strip()
    if stdout:
        parts.append("代码 print 输出：\n" + stdout[:1000])
    if out.get("kind") == "table":
        table = out["table"]
        header = " | ".join(table["columns"])
        rows = "\n".join(" | ".join("" if c is None else str(c) for c in row)
                         for row in table["rows"][:20])
        note = f"（共 {table['total_rows']} 行"
        if table["truncated"]:
            note += f"，仅展示前 {len(table['rows'])} 行"
        parts.append(f"result 表格：\n{header}\n{rows}\n{note}）")
    elif out.get("kind") == "value":
        parts.append(f"result 数值：{out.get('value')!r}")
    text = "\n\n".join(parts)
    return text[:SUMMARY_RESULT_CHAR_LIMIT] or "（结果为空）"


async def run_chat(cfg: ModelConfig, prep: PreparedData, question: str,
                   history: list[dict], *, with_result: bool = False) -> dict:
    """一次对话回合。返回 {answer, table|null, charts|null, code|null, error|null}。

    with_result=True 时额外返回 result（沙箱结构化输出）与 attempts（代码执行次数），
    供评测使用；HTTP 接口不传该参数，响应结构保持不变。
    """
    messages = _plan_messages(prep, history, question)
    plan = parse_plan(await chat_completion(cfg, messages))

    if plan.get("mode") != "code":
        return {"answer": plan.get("answer", "").strip() or "模型没有给出有效回答。",
                "table": None, "charts": None, "code": None, "error": None}

    code = plan.get("code") or ""
    attempts = 1
    executed = run_in_sandbox(code, prep.sandbox_vars())
    if not executed.get("ok") and executed.get("error"):
        # 自动纠错重试一次：把报错回喂给模型
        retry_messages = messages + [
            {"role": "assistant", "content": json.dumps(plan, ensure_ascii=False)},
            {"role": "user", "content": "代码执行失败：\n" + str(executed["error"])[:1500]
             + "\n请修正后重新输出同格式的 JSON（mode/code）。"},
        ]
        plan2 = parse_plan(await chat_completion(cfg, retry_messages))
        if plan2.get("mode") == "code":
            code = plan2.get("code") or code
            attempts = 2
            executed = run_in_sandbox(code, prep.sandbox_vars())
        elif plan2.get("mode") == "answer" and (plan2.get("answer") or "").strip():
            return {"answer": plan2["answer"].strip(),
                    "table": None, "charts": None, "code": None, "error": None}

    if not executed.get("ok"):
        detail = str(executed.get("error") or "未知错误")[:800]
        safe_detail = detail.replace("\n", " ").replace("`", "'")[:400]
        return {"answer": "我尝试用代码计算但执行失败，请换个问法或检查数据。\n\n失败原因：\n`"
                + safe_detail + "`",
                "table": None, "charts": None, "code": code, "error": detail}

    charts = executed.get("charts") or None
    result_text = _result_for_summary(executed)
    if charts:
        result_text += f"\n\n（本次同时生成了 {len(charts)} 张图表，将直接展示给用户，你的结论可引用图中趋势但不要重复罗列数据）"
    summary_messages = [
        {"role": "system", "content": SUMMARY_SYSTEM},
        {"role": "user", "content":
            f"问题：{question}\n所用数据：\n{prep.brief()}\n\n执行结果：\n{result_text}"},
    ]
    answer = await chat_completion(cfg, summary_messages)
    out = {"answer": answer.strip(), "table": executed.get("table"),
           "charts": charts, "code": code, "error": None}
    if with_result:
        out["result"] = executed
        out["attempts"] = attempts
    return out
