"""ChatBI 评测：用固定数据集 + 参考实现量化「模型生成的代码是否算对」。

用法（仓库根目录）：
    python -m backend.eval --ref      # 只跑参考实现，校验用例本身可执行
    python -m backend.eval --mock     # 用参考实现冒充模型输出，验证评测链路（不联网）
    python -m backend.eval            # 真实评测，读取 CHATBI_BASE_URL / CHATBI_API_KEY / CHATBI_MODEL

评分口径：
- 执行成功：模型代码在沙箱里跑通（error 为空且 result.ok）。
- 结果正确：沙箱结构化输出与参考实现一致。数值按 1e-6 相对/绝对容差比较，
  字符串去空白后比较，默认按多重集匹配（忽略行序），ordered 用例要求行序一致；
  标量与 1x1 表格互相兼容；只比取值，不比列名（聚合列名各家写法不一）。
- 结论含数：结论文本里出现参考答案的关键数字（标量必须出现，表格至少出现一个）。
- 出图：expect_chart 用例必须产出图表。
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import time
from pathlib import Path

from backend import agent
from backend.agent import PreparedData, run_chat
from backend.data_store import store
from backend.eval_cases import CASES
from backend.executor import run_in_sandbox
from backend.llm import ModelConfig

EVAL_DIR = Path(__file__).resolve().parent / "eval_data"
REPORT_PATH = Path(__file__).resolve().parent / "data" / "eval_report.json"
EVAL_SESSION = "eval"

if hasattr(sys.stdout, "reconfigure"):  # Windows 控制台默认 GBK，避免中文/符号输出崩溃
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")


# ---------- 结果比对 ----------
def _as_number(v):
    if isinstance(v, bool):
        return None
    if isinstance(v, (int, float)):
        return float(v)
    if isinstance(v, str):
        try:
            return float(v.replace(",", "").strip())
        except ValueError:
            return None
    return None


def _cell_equal(a, b) -> bool:
    if a is None or b is None:
        return a is None and b is None
    na, nb = _as_number(a), _as_number(b)
    if na is not None and nb is not None:
        return abs(na - nb) <= max(1e-6, 1e-6 * max(abs(na), abs(nb)))
    return str(a).strip() == str(b).strip()


def _shape(payload):
    """沙箱输出 -> ("grid", [行元组]) / ("scalar", 值) / None。"""
    if not payload or not payload.get("ok"):
        return None
    kind = payload.get("kind")
    if kind == "table":
        return ("grid", [tuple(row) for row in payload["table"]["rows"]])
    if kind == "value":
        return ("scalar", payload.get("value"))
    return None


def _coerce(expected, got):
    """标量与 1x1 表格互相兼容，避免形态差异造成的误判。"""
    if expected is None or got is None:
        return expected, got
    if expected[0] == "scalar" and got[0] == "grid" and len(got[1]) == 1 and len(got[1][0]) == 1:
        return expected, ("scalar", got[1][0][0])
    if expected[0] == "grid" and got[0] == "scalar" and len(expected[1]) == 1 and len(expected[1][0]) == 1:
        return expected, ("grid", [(got[1],)])
    return expected, got


def compare(expected_payload, got_payload, ordered: bool) -> tuple[bool, str]:
    expected, got = _coerce(_shape(expected_payload), _shape(got_payload))
    if expected is None:
        return False, "参考答案没有结构化输出"
    if got is None:
        return False, "模型没有给出结构化结果"
    if expected[0] != got[0]:
        return False, f"结果形态不一致（参考 {expected[0]}，模型 {got[0]}）"
    if expected[0] == "scalar":
        ok = _cell_equal(expected[1], got[1])
        return ok, "" if ok else f"期望 {expected[1]!r}，实际 {got[1]!r}"

    exp_rows, got_rows = expected[1], got[1]
    if len(exp_rows) != len(got_rows):
        return False, f"行数不一致（参考 {len(exp_rows)}，模型 {len(got_rows)}）"
    if exp_rows and len(exp_rows[0]) != len(got_rows[0]):
        return False, f"列数不一致（参考 {len(exp_rows[0])}，模型 {len(got_rows[0])}）"

    if ordered:
        for r1, r2 in zip(exp_rows, got_rows):
            if not all(_cell_equal(a, b) for a, b in zip(r1, r2)):
                return False, f"行序或取值不一致：参考 {r1}，模型 {r2}"
        return True, ""

    remaining = list(got_rows)
    for r1 in exp_rows:
        for i, r2 in enumerate(remaining):
            if all(_cell_equal(a, b) for a, b in zip(r1, r2)):
                remaining.pop(i)
                break
        else:
            return False, f"参考行 {r1} 在模型结果中找不到"
    return True, ""


def _number_forms(n: float) -> list[str]:
    forms = {f"{n:.2f}", f"{n:.1f}"}
    if abs(n - round(n)) < 1e-9:
        forms.add(str(int(round(n))))
    else:
        forms.add(f"{round(n, 2):g}")
    return [f for f in forms if f]


def answer_mentions(answer: str, expected_payload) -> bool | None:
    """结论是否提到参考答案的关键数字；参考答案里没有数字时返回 None（不计分）。"""
    shape = _shape(expected_payload)
    if shape is None:
        return None
    cells = [shape[1]] if shape[0] == "scalar" else [c for row in shape[1] for c in row]
    numbers = [n for n in (_as_number(c) for c in cells) if n is not None]
    if not numbers:
        return None
    text = (answer or "").replace(",", "").replace(" ", "")
    hits = [any(form in text for form in _number_forms(n)) for n in numbers]
    return all(hits) if shape[0] == "scalar" else any(hits)


# ---------- mock 模型 ----------
class _MockModel:
    """把参考实现当作模型输出，走完整的 规划→沙箱→总结 链路。"""

    def __init__(self, ref_code: str) -> None:
        self.ref_code = ref_code

    async def __call__(self, cfg, messages, temperature: float = 0.1) -> str:
        system = messages[0]["content"]
        if system == agent.PLANNER_SYSTEM:
            return json.dumps({"mode": "code", "reason": "参考实现", "code": self.ref_code},
                              ensure_ascii=False)
        if system == agent.TITLE_SYSTEM:
            return "评测用例"
        return "（mock 模式不生成结论）"


# ---------- 运行 ----------
def _load_dataset(name: str):
    raw = (EVAL_DIR / name).read_bytes()
    return store.add(EVAL_SESSION, name, raw)


def _mark(flag) -> str:
    return "-" if flag is None else ("OK" if flag else "FAIL")


def run_ref_only(cases: list[dict]) -> int:
    failures = []
    for case in cases:
        ds = _load_dataset(case["dataset"])
        out = run_in_sandbox(case["ref"], {"df_1": ds.df})
        ok = bool(out.get("ok"))
        if not ok:
            failures.append(case["id"])
        print(f"[{'PASS' if ok else 'FAIL'}] {case['id']} {case['dataset']}"
              + ("" if ok else f" — {str(out.get('error'))[:200]}"))
    store.clear_session(EVAL_SESSION)
    print(f"\n参考实现自检：{len(cases) - len(failures)}/{len(cases)} 可执行")
    return 1 if failures else 0


def run_eval(cases: list[dict], cfg: ModelConfig | None, mock: bool) -> int:
    records = []
    for case in cases:
        ds = _load_dataset(case["dataset"])
        prep = PreparedData(datasets=[ds])
        ref_payload = run_in_sandbox(case["ref"], {"df_1": ds.df})
        if not ref_payload.get("ok"):
            raise SystemExit(f"用例 {case['id']} 的参考实现执行失败：{ref_payload.get('error')}")

        original = agent.chat_completion
        if mock:
            agent.chat_completion = _MockModel(case["ref"])
        started = time.perf_counter()
        try:
            res = asyncio.run(run_chat(cfg, prep, case["question"], [], with_result=True))
        finally:
            agent.chat_completion = original
        elapsed = time.perf_counter() - started

        result_payload = res.get("result")
        exec_ok = bool(result_payload and result_payload.get("ok")) and not res.get("error")
        result_ok, reason = compare(ref_payload, result_payload, bool(case.get("ordered")))
        answer_ok = None if mock else answer_mentions(res.get("answer", ""), ref_payload)
        chart_ok = bool(res.get("charts") or res.get("specs")) if case.get("expect_chart") else None
        records.append({
            "id": case["id"], "dataset": case["dataset"], "question": case["question"],
            "exec_ok": exec_ok, "result_ok": result_ok, "answer_ok": answer_ok,
            "chart_ok": chart_ok, "attempts": res.get("attempts", 0),
            "seconds": round(elapsed, 2), "reason": reason,
            "code": res.get("code"), "answer": res.get("answer"),
        })
        print(f"{case['id']:<5}{_mark(exec_ok):<6}{_mark(result_ok):<6}{_mark(answer_ok):<6}"
              f"{_mark(chart_ok):<6}{elapsed:6.1f}s  {reason}")
    store.clear_session(EVAL_SESSION)

    total = len(records)
    def rate(key):
        scored = [r[key] for r in records if r[key] is not None]
        return (sum(scored), len(scored))

    exec_hit, exec_n = rate("exec_ok")
    res_hit, res_n = rate("result_ok")
    ans_hit, ans_n = rate("answer_ok")
    chart_hit, chart_n = rate("chart_ok")
    retried = sum(1 for r in records if r["attempts"] == 2)
    avg = sum(r["seconds"] for r in records) / total if total else 0.0

    print("\n" + "=" * 62)
    print(f"用例总数        {total}")
    print(f"代码执行成功    {exec_hit}/{exec_n}")
    print(f"结果正确        {res_hit}/{res_n}" + (f"  ({res_hit / res_n:.0%})" if res_n else ""))
    if ans_n:
        print(f"结论含关键数字  {ans_hit}/{ans_n}")
    if chart_n:
        print(f"出图成功        {chart_hit}/{chart_n}")
    print(f"触发自动纠错    {retried}/{total}")
    print(f"平均单轮耗时    {avg:.1f}s")
    if mock:
        print("（mock 模式：模型输出即参考实现，仅验证评测链路，不代表真实模型水平）")

    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(json.dumps({
        "mode": "mock" if mock else "model",
        "model": None if mock else cfg.model,
        "summary": {"total": total, "exec_ok": [exec_hit, exec_n], "result_ok": [res_hit, res_n],
                    "answer_ok": [ans_hit, ans_n], "chart_ok": [chart_hit, chart_n],
                    "retried": retried, "avg_seconds": round(avg, 2)},
        "cases": records,
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"报告已写入 {REPORT_PATH}")
    return 0 if res_hit == res_n else 1


def main() -> int:
    parser = argparse.ArgumentParser(description="ChatBI 评测")
    parser.add_argument("--ref", action="store_true", help="只校验参考实现可执行")
    parser.add_argument("--mock", action="store_true", help="用参考实现冒充模型输出，不联网")
    parser.add_argument("--only", default="", help="只跑指定用例，逗号分隔，如 s01,u02")
    parser.add_argument("--base-url", default=os.environ.get("CHATBI_BASE_URL", ""))
    parser.add_argument("--api-key", default=os.environ.get("CHATBI_API_KEY", ""))
    parser.add_argument("--model", default=os.environ.get("CHATBI_MODEL", ""))
    args = parser.parse_args()

    cases = CASES
    if args.only:
        wanted = {x.strip() for x in args.only.split(",") if x.strip()}
        cases = [c for c in CASES if c["id"] in wanted]
        if not cases:
            raise SystemExit(f"没有匹配 --only {args.only} 的用例")

    if args.ref:
        return run_ref_only(cases)

    if args.mock:
        return run_eval(cases, None, mock=True)

    if not args.base_url or not args.model:
        raise SystemExit("真实评测需要模型配置：--base-url/--model 或环境变量 "
                         "CHATBI_BASE_URL / CHATBI_API_KEY / CHATBI_MODEL。"
                         "（注意 url_guard 会拒绝 localhost/内网端点）")
    cfg = ModelConfig(base_url=args.base_url, api_key=args.api_key, model=args.model)
    return run_eval(cases, cfg, mock=False)


if __name__ == "__main__":
    sys.exit(main())
