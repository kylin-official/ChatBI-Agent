"""Agent 编排：规划（生成 Pandas 代码）→ 沙箱执行（带一次自动纠错重试）→ 总结。"""
from __future__ import annotations

import asyncio
import json
import re
from dataclasses import dataclass

from backend.data_store import Dataset
from backend.executor import dump_frame, run_in_sandbox
from backend.llm import LLMError, ModelConfig, chat_completion, stream_chat_completion
from backend.semantic import format_semantic_prompt

MAX_HISTORY_MESSAGES = 12
SUMMARY_RESULT_CHAR_LIMIT = 3000
MAX_BRIEF_COLUMNS = 60  # 超宽表只展开前 N 列画像，避免 prompt 膨胀
SUGGEST_WAIT_SECONDS = 12
MAX_SUGGESTIONS = 3

PLANNER_SYSTEM = """你是 ChatBI 数据分析 Agent。你会看到用户已上传数据集的结构信息（以及可选的业务语义层），
可用变量为 df_1、df_2…（均为 pandas DataFrame），同时内置 DuckDB 引擎，可用 sql("SELECT ... FROM t_1 ...") 直接执行 SQL 查询（t_1、t_2… 对应 df_1、df_2…）。

请针对用户问题，只输出一个 JSON 对象（不要任何多余文字或代码围栏），三种格式三选一：
1) 需要基于数据计算/筛选/聚合时：
{"mode": "code", "reason": "一句话说明思路", "code": "完整的 Python/Pandas/DuckDB 代码"}
2) 无需操作数据即可回答（闲聊、解释、已给出结果的分析）时：
{"mode": "answer", "answer": "中文回答"}
3) 问题存在明显歧义（如缺少时间范围、指标口径有多种理解、无法确定指代列）且语义层未明确指定时，先向用户反问确认：
{"mode": "clarify", "question": "简明的澄清问题", "options": ["选项1", "选项2", "选项3"]}

code 的硬性要求：
- 只能使用已提供的 df_i / t_i 与 pandas / numpy / duckdb（可用 sql(query) 返回 DataFrame）；
  大数据量筛选、分组聚合、多表 Join 推荐优先用 sql(...)，再结合 pandas/ECharts 处理结果；
- 支持库仅限 pandas/numpy/duckdb/math/statistics/datetime/json/re/itertools/functools/collections/matplotlib/seaborn，
  禁止读写文件、网络、系统调用；
- 必须把最终要展示/分析的对象（DataFrame / Series / 数值 / 字典 / 列表）赋给变量 result；
- 列名、取值大小写必须与 schema 完全一致；schema 里给出的「取值」是真实存在的枚举值，
  直接使用，不要臆造其它取值；若语义层定义了标准指标或同义词，必须严格遵循；
- 代码尽量简短（30 行以内），结果行数较多时用 head(100) 截断。

数据可视化（二维图表）：
- 首选交互式图表：把 ECharts option（dict）赋给变量 chart_spec，例如
  chart_spec = {"title": {"text": "各城市销售额"},
                "xAxis": {"type": "category", "data": [str(x) for x in agg.index]},
                "yAxis": {"type": "value"},
                "series": [{"type": "bar", "data": [float(v) for v in agg.values]}]}
  支持 bar / line / pie / scatter；数据必须是纯 Python 数值与字符串（不要放 DataFrame/Series/numpy 对象）；
  需要多张图时把 chart_spec 赋值为 list[dict]；
- ECharts 不擅长的图（热力图、箱线图、直方图等）用 matplotlib（import matplotlib.pyplot as plt）
  或 seaborn（import seaborn as sns）：正常调用 plt.figure()/plt.bar()/sns.xxxplot() 即可，
  图表会被自动捕获为 PNG；不要调用 plt.show()/plt.savefig()，中文标题标签可直接使用；
- 用户指定图表类型时严格按用户要求；用户明确要求"只要表格"时不要绘图；只出图时 result 可不赋值。"""

SUMMARY_SYSTEM = """你是 ChatBI 数据分析 Agent。用户的问题、所用数据概况和代码执行结果如下。
请基于执行结果用简洁的中文给出结论：先直接回答问题，再给关键数字或要点。
不要编造结果中不存在的内容；结果被截断时如实说明。回答控制在 200 字左右。"""

TITLE_SYSTEM = """你是会话标题生成器。用户会给出对数据分析工具的第一个提问。
请用一个 8~15 个字的中文短语概括其大致含义（分析对象 + 意图），
例如"各城市销售额排名分析"、"缺失数据与质量检查"。
只输出标题本身：不要引号、书名号、句号或任何解释。"""

SUGGEST_SYSTEM = """你是数据分析助手的追问推荐器。根据用户刚才的问题、结论和结果数据，
给出 2~3 个自然的后续追问，每个不超过 20 个字，必须能用当前数据集直接回答。
只输出一个 JSON 数组，不要任何多余文字，例如：["按月份看销售额趋势","哪个品类占比最高"]"""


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


def _parse_suggestions(raw: str) -> list[str]:
    text = raw.strip()
    fence = re.match(r"^```(?:json)?\s*(.*?)\s*```$", text, re.DOTALL)
    if fence:
        text = fence.group(1).strip()
    start, end = text.find("["), text.rfind("]")
    if start == -1 or end <= start:
        return []
    try:
        items = json.loads(text[start:end + 1])
    except json.JSONDecodeError:
        return []
    if not isinstance(items, list):
        return []
    out: list[str] = []
    for item in items:
        if not isinstance(item, str):
            continue
        text_item = " ".join(item.split()).strip("\"'“”")
        if 4 <= len(text_item) <= 30 and text_item not in out:
            out.append(text_item)
        if len(out) == MAX_SUGGESTIONS:
            break
    return out


async def generate_suggestions(cfg: ModelConfig, question: str, executed: dict,
                               answer: str) -> list[str]:
    """基于本轮结果生成 2~3 个追问；解析失败返回空列表。"""
    raw = await chat_completion(cfg, [
        {"role": "system", "content": SUGGEST_SYSTEM},
        {"role": "user", "content":
            f"问题：{question}\n结论：{answer}\n结果：\n{_result_for_summary(executed)}"},
    ], temperature=0.4)
    return _parse_suggestions(raw)


@dataclass
class PreparedData:
    """本次对话可用的数据集（含沙箱变量名与可选语义层）。"""

    datasets: list[Dataset]
    semantic: dict | None = None

    def sandbox_vars(self) -> dict[str, object]:
        return {f"df_{i + 1}": ds.ensure_df() for i, ds in enumerate(self.datasets)}

    def parquet_sources(self) -> dict[str, dict] | None:
        if not self.datasets:
            return None
        sources: dict[str, dict] = {}
        for i, ds in enumerate(self.datasets, start=1):
            if not ds.parquet_path or not ds.parquet_path.exists():
                return None
            sources[f"df_{i}"] = {"path": str(ds.parquet_path), "dtypes": ds.dtypes}
        return sources

    def payload(self) -> str:
        """各数据集合并后的沙箱输入 JSON；单表只序列化一次，之后多轮直接拼接复用。"""
        parts = []
        for i, ds in enumerate(self.datasets, start=1):
            if ds.payload is None:
                ds.payload = dump_frame(ds.ensure_df())
            parts.append(f'"df_{i}": {ds.payload}')
        return "{" + ", ".join(parts) + "}"

    def brief(self) -> str:
        if not self.datasets:
            base = "（当前没有已上传的数据集）"
        else:
            lines = []
            for i, ds in enumerate(self.datasets, start=1):
                lines.append(f"- df_{i} (SQL表 t_{i}) = 文件「{ds.name}」，{ds.rows} 行 × {ds.cols} 列")
                shown = ds.columns[:MAX_BRIEF_COLUMNS]
                lines.extend("  - " + _describe_column(c) for c in shown)
                if len(ds.columns) > len(shown):
                    lines.append(f"  - …其余 {len(ds.columns) - len(shown)} 列未展开")
            base = "\n".join(lines)
        sem = format_semantic_prompt(self.semantic or {})
        return f"{base}\n\n{sem}" if sem else base


def _describe_column(col: dict) -> str:
    parts = [f"{col['name']}({col['dtype']}", f"唯一值 {col.get('nunique', '?')}",
             f"缺失 {col.get('nulls', '?')}"]
    if "values" in col:
        parts.append("取值: " + "/".join(col["values"]))
    elif "top" in col:
        parts.append("高频取值: " + "/".join(col["top"]))
    elif "min" in col:
        parts.append(f"范围 {col['min']}~{col['max']}")
    else:
        samples = [str(v) for v in col.get("samples") or []]
        if samples:
            parts.append("例: " + "/".join(samples))
    return ", ".join(parts) + ")"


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
        if isinstance(plan, dict) and plan.get("mode") in ("code", "answer", "clarify"):
            return plan
    except json.JSONDecodeError:
        pass
    # 兜底：模型没有按 JSON 输出时，整体作为文字回答
    return {"mode": "answer", "answer": raw.strip()}


def _history_digest(meta: dict) -> str:
    """上一轮产出的紧凑摘要：结果表前几行、图表数量、执行代码。

    只带纯文字的历史时，"把刚才那张表按月份拆"这类追问接不上。
    """
    parts = []
    table = meta.get("table")
    if isinstance(table, dict) and table.get("columns"):
        header = " | ".join(str(c) for c in table["columns"])
        rows = "\n".join(" | ".join("" if c is None else str(c) for c in row)
                         for row in (table.get("rows") or [])[:5])
        note = f"（共 {table.get('total_rows', '?')} 行，仅列前 5 行）"
        parts.append(f"[上一轮结果表]{note}\n{header}\n{rows}")
    chart_count = len(meta.get("charts") or []) + len(meta.get("specs") or [])
    if chart_count:
        parts.append(f"[上一轮产出 {chart_count} 张图表]")
    code = meta.get("code")
    if isinstance(code, str) and code.strip():
        parts.append("[上一轮执行代码]\n" + code.strip()[:800])
    return "\n".join(parts)


def _plan_messages(prep: PreparedData, history: list[dict], question: str) -> list[dict]:
    messages = [
        {"role": "system", "content": PLANNER_SYSTEM},
        {"role": "system", "content": "已上传数据集：\n" + prep.brief()},
    ]
    for item in history[-MAX_HISTORY_MESSAGES:]:
        role = item.get("role")
        content = item.get("content")
        if role not in ("user", "assistant") or not isinstance(content, str):
            continue
        if role == "assistant":
            digest = _history_digest(item.get("meta") or {})
            if digest:
                content = f"{content}\n\n{digest}"
        messages.append({"role": role, "content": content})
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


async def _plan(cfg: ModelConfig, prep: PreparedData, question: str,
                history: list[dict]) -> tuple[dict, list[dict]]:
    messages = _plan_messages(prep, history, question)
    return parse_plan(await chat_completion(cfg, messages)), messages


def _clean_clarify_options(raw_opts) -> list[str]:
    if not isinstance(raw_opts, list):
        return []
    out: list[str] = []
    for item in raw_opts:
        text = " ".join(str(item).split()).strip()
        if text and text not in out:
            out.append(text[:60])
        if len(out) >= 4:
            break
    return out


def _run_sandbox_for_prep(code: str, prep: PreparedData) -> dict:
    pq = prep.parquet_sources()
    if pq is not None:
        return run_in_sandbox(code, parquet_sources=pq)
    return run_in_sandbox(code, prep.sandbox_vars(), prep.payload())


async def _execute(cfg: ModelConfig, prep: PreparedData, messages: list[dict],
                   plan: dict) -> tuple[str, dict, int, dict | None]:
    """执行 plan 里的代码，失败时带报错重试一次。

    返回 (code, executed, attempts, early)；early 非 None 表示这一轮直接给文字回答或反问澄清。
    """
    mode = plan.get("mode")
    if mode == "clarify":
        q = str(plan.get("question") or "").strip() or "请补充说明您的具体分析口径或时间范围："
        opts = _clean_clarify_options(plan.get("options"))
        return "", {}, 0, {"answer": q, "clarify_options": opts,
                           "table": None, "charts": None, "specs": None,
                           "code": None, "error": None}
    if mode != "code":
        return "", {}, 0, {"answer": plan.get("answer", "").strip() or "模型没有给出有效回答。",
                           "table": None, "charts": None, "specs": None,
                           "code": None, "error": None}

    code = plan.get("code") or ""
    attempts = 1
    executed = await asyncio.to_thread(_run_sandbox_for_prep, code, prep)
    if not executed.get("ok") and executed.get("error"):
        retry_messages = messages + [
            {"role": "assistant", "content": json.dumps(plan, ensure_ascii=False)},
            {"role": "user", "content": "代码执行失败：\n" + str(executed["error"])[:1500]
             + "\n请修正后重新输出同格式的 JSON（mode/code）。"},
        ]
        plan2 = parse_plan(await chat_completion(cfg, retry_messages))
        if plan2.get("mode") == "code":
            code = plan2.get("code") or code
            attempts = 2
            executed = await asyncio.to_thread(_run_sandbox_for_prep, code, prep)
        elif plan2.get("mode") == "answer" and (plan2.get("answer") or "").strip():
            return code, executed, attempts, {"answer": plan2["answer"].strip(),
                                              "table": None, "charts": None, "specs": None,
                                              "code": None, "error": None}
    return code, executed, attempts, None


def _failure_reply(code: str, executed: dict) -> dict:
    detail = str(executed.get("error") or "未知错误")[:800]
    safe_detail = detail.replace("\n", " ").replace("`", "'")[:400]
    return {"answer": "我尝试用代码计算但执行失败，请换个问法或检查数据。\n\n失败原因：\n`"
            + safe_detail + "`",
            "table": None, "charts": None, "specs": None, "code": code, "error": detail}


def _summary_messages(prep: PreparedData, question: str, executed: dict,
                      chart_count: int) -> list[dict]:
    result_text = _result_for_summary(executed)
    if chart_count:
        result_text += f"\n\n（本次同时生成了 {chart_count} 张图表，将直接展示给用户，你的结论可引用图中趋势但不要重复罗列数据）"
    return [
        {"role": "system", "content": SUMMARY_SYSTEM},
        {"role": "user", "content":
            f"问题：{question}\n所用数据：\n{prep.brief()}\n\n执行结果：\n{result_text}"},
    ]


async def run_chat(cfg: ModelConfig, prep: PreparedData, question: str,
                   history: list[dict], *, with_result: bool = False) -> dict:
    """一次对话回合。返回 {answer, table|null, charts|null, code|null, error|null}。

    with_result=True 时额外返回 result（沙箱结构化输出）与 attempts（代码执行次数），
    供评测使用；HTTP 接口不传该参数，响应结构保持不变。
    """
    plan, messages = await _plan(cfg, prep, question, history)
    code, executed, attempts, early = await _execute(cfg, prep, messages, plan)
    if early is not None:
        return early
    if not executed.get("ok"):
        return _failure_reply(code, executed)

    charts = executed.get("charts") or None
    specs = executed.get("specs") or None
    answer = await chat_completion(
        cfg, _summary_messages(prep, question, executed, len(charts or []) + len(specs or [])))
    out = {"answer": answer.strip(), "table": executed.get("table"),
           "charts": charts, "specs": specs, "code": code, "error": None}
    if with_result:
        out["result"] = executed
        out["attempts"] = attempts
    return out


async def run_chat_stream(cfg: ModelConfig, prep: PreparedData, question: str,
                          history: list[dict]):
    """run_chat 的流式版本，依次产出事件：

    plan（思路+代码）→ result（表格/图表）→ delta（结论增量）→ done（整轮结果）。
    """
    plan, messages = await _plan(cfg, prep, question, history)
    if plan.get("mode") == "code":
        yield {"type": "plan", "reason": str(plan.get("reason") or "").strip(),
               "code": plan.get("code") or ""}

    code, executed, attempts, early = await _execute(cfg, prep, messages, plan)
    if early is not None:
        yield {"type": "delta", "text": early["answer"]}
        yield {"type": "done", **early}
        return
    if not executed.get("ok"):
        reply = _failure_reply(code, executed)
        yield {"type": "delta", "text": reply["answer"]}
        yield {"type": "done", **reply}
        return

    charts = executed.get("charts") or None
    specs = executed.get("specs") or None
    yield {"type": "result", "table": executed.get("table"),
           "charts": charts or [], "specs": specs or []}

    parts: list[str] = []
    async for delta in stream_chat_completion(
            cfg, _summary_messages(prep, question, executed, len(charts or []) + len(specs or []))):
        parts.append(delta)
        yield {"type": "delta", "text": delta}
    answer = "".join(parts).strip()
    yield {"type": "done", "answer": answer, "table": executed.get("table"),
           "charts": charts, "specs": specs, "code": code, "error": None, "attempts": attempts}

    try:
        items = await asyncio.wait_for(
            generate_suggestions(cfg, question, executed, answer), timeout=SUGGEST_WAIT_SECONDS)
    except Exception:  # 追问建议只是锦上添花，失败不影响本轮结果
        items = []
    if items:
        yield {"type": "suggestions", "items": items}
