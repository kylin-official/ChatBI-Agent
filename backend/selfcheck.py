"""后端自检：不依赖前端与 LLM，验证沙箱执行与数据解析。

用法：python -m backend.selfcheck
"""
from __future__ import annotations

import io
import json
import sys

from backend.data_store import parse_upload
from backend.executor import run_in_sandbox
from backend.url_guard import UnsafeURLError, validate_http_url

import numpy as np
import pandas as pd

DATASETS = {
    "df_1": pd.DataFrame(
        {
            "月份": ["1月", "2月", "3月", "4月"],
            "销售额": [120.5, 98.0, 150.25, 175.0],
            "城市": ["北京", "上海", "北京", "上海"],
        }
    )
}

failures: list[str] = []


def check(name: str, ok: bool, detail: str = "") -> None:
    status = "PASS" if ok else "FAIL"
    print(f"[{status}] {name}" + (f" — {detail}" if detail and not ok else ""))
    if not ok:
        failures.append(name)


def main() -> int:
    # 1. 沙箱：groupby 聚合（DataFrame 结果）
    out = run_in_sandbox(
        "result = df_1.groupby('城市')['销售额'].sum().sort_values(ascending=False)",
        DATASETS,
    )
    check("沙箱-聚合表", out.get("ok") and out.get("kind") == "table"
          and dict((r[0], r[1]) for r in out["table"]["rows"]) == {"北京": 270.75, "上海": 273.0},
          json.dumps(out, ensure_ascii=False)[:300])

    # 2. 沙箱：标量 + numpy 可用
    out = run_in_sandbox("result = float(np.round(df_1['销售额'].mean(), 2))", DATASETS)
    check("沙箱-标量", out.get("ok") and out.get("kind") == "value" and out.get("value") == 135.94,
          json.dumps(out, ensure_ascii=False)[:300])

    # 3. 沙箱：print 捕获进 stdout
    out = run_in_sandbox("print('中间过程')\nresult = df_1.shape[0]", DATASETS)
    check("沙箱-stdout", out.get("ok") and "中间过程" in out.get("stdout", ""))

    # 4. 拦截：os 导入
    out = run_in_sandbox("import os\nresult = os.listdir('.')", DATASETS)
    check("沙箱-拦截import os", not out.get("ok") and "禁止导入" in out.get("error", ""),
          json.dumps(out, ensure_ascii=False)[:300])

    # 5. 拦截：open 文件访问
    out = run_in_sandbox("result = open('C:/Windows/win.ini').read()", DATASETS)
    check("沙箱-拦截open", not out.get("ok"), json.dumps(out, ensure_ascii=False)[:300])

    # 6. 拦截：subprocess
    out = run_in_sandbox("import subprocess\nresult = 1", DATASETS)
    check("沙箱-拦截subprocess", not out.get("ok") and "禁止导入" in out.get("error", ""))

    # 6b. 拦截：用户代码直接调用 eval/exec（库内部 namedtuple 等仍可用）
    out = run_in_sandbox("result = eval('__import__(\"os\").getcwd()')", DATASETS)
    check("沙箱-拦截eval", not out.get("ok") and "eval" in out.get("error", ""),
          json.dumps(out, ensure_ascii=False)[:300])
    out = run_in_sandbox("result = exec('x=1')", DATASETS)
    check("沙箱-拦截exec", not out.get("ok") and "exec" in out.get("error", ""))

    # 7. 未赋值 result
    out = run_in_sandbox("x = 1 + 1", DATASETS)
    check("沙箱-缺result报错", not out.get("ok") and "result" in out.get("error", ""))

    # 8. 死循环超时强杀（timeout 走配置值，验证不挂死）
    import backend.executor as ex

    ex.EXEC_TIMEOUT_SECONDS = 5
    out = run_in_sandbox("while True:\n    pass", DATASETS)
    ex.EXEC_TIMEOUT_SECONDS = 15
    check("沙箱-超时", not out.get("ok") and "超时" in out.get("error", ""),
          json.dumps(out, ensure_ascii=False)[:200])

    # 9. NaN 序列化为 null
    out = run_in_sandbox(
        "import pandas as pd\nresult = pd.DataFrame({'a': [1.0, float('nan')]})", DATASETS
    )
    check("沙箱-NaN转null", out.get("ok") and out["table"]["rows"] == [[1.0], [None]])

    # 9b. 沙箱：matplotlib 图表捕获（PNG 入库 + chart_id）
    out = run_in_sandbox(
        "import matplotlib.pyplot as plt\n"
        "agg = df_1.groupby('城市')['销售额'].sum()\n"
        "plt.figure(figsize=(4,3))\n"
        "plt.bar(agg.index, agg.values)\n"
        "plt.title('各城市销售额')\n"
        "result = agg",
        DATASETS,
    )
    charts = out.get("charts") or []
    check("沙箱-图表捕获", out.get("ok") and len(charts) == 1
          and charts[0]["url"].startswith("/api/charts/")
          and charts[0]["name"].endswith(".png"), json.dumps(out, ensure_ascii=False)[:300])
    from backend.charts import get_chart
    png_ok = False
    if charts:
        raw = get_chart(charts[0]["chart_id"])
        png_ok = raw is not None and raw[:8] == b"\x89PNG\r\n\x1a\n"
    check("沙箱-PNG入库可取回", png_ok)

    # 9c. 沙箱：seaborn 可用 + 多图捕获
    out = run_in_sandbox(
        "import seaborn as sns\nimport matplotlib.pyplot as plt\n"
        "sns.barplot(data=df_1, x='城市', y='销售额')\n"
        "plt.figure()\nplt.plot([1,2,3],[1,4,9])\n"
        "result = 'ok'",
        DATASETS,
    )
    check("沙箱-seaborn多图", out.get("ok") and len(out.get("charts") or []) == 2,
          json.dumps(out, ensure_ascii=False)[:300])

    # 9d. 只出图不赋值 result 也允许
    out = run_in_sandbox(
        "import matplotlib.pyplot as plt\nplt.figure()\nplt.plot([1,2],[2,4])",
        DATASETS,
    )
    check("沙箱-仅图表", out.get("ok") and out.get("kind") == "none" and len(out.get("charts") or []) == 1)

    # 9e. 沙箱：dtype 还原（JSON 传不过去的类型靠 dtypes 元数据在子进程还原）
    dtype_df = pd.DataFrame({
        "日期": pd.to_datetime(["2024-01-05", "2024-02-20", "2024-03-09"]),
        "时长": pd.to_timedelta(["1 days", "2 days", "3 days"]),
        "类别": pd.Categorical(["甲", "乙", "甲"]),
        "可空整数": pd.array([1, None, 3], dtype="Int64"),
        "金额": [1.5, 2.5, 3.5],
    })
    out = run_in_sandbox(
        "result = {'日期年': df_1['日期'].dt.year.tolist(),"
        " '日期类型': str(df_1['日期'].dtype),"
        " '时长天数': df_1['时长'].dt.days.tolist(),"
        " '类别类型': str(df_1['类别'].dtype),"
        " '可空类型': str(df_1['可空整数'].dtype),"
        " '金额类型': str(df_1['金额'].dtype)}",
        {"df_1": dtype_df},
    )
    got = dict(out.get("table", {}).get("rows", [])) if out.get("ok") else {}
    check("沙箱-日期列保真", got.get("日期年") == [2024, 2024, 2024]
          and str(got.get("日期类型", "")).startswith("datetime64"),
          json.dumps(out, ensure_ascii=False)[:400])
    check("沙箱-时间差列保真", got.get("时长天数") == [1, 2, 3], json.dumps(out, ensure_ascii=False)[:400])
    check("沙箱-类别列保真", got.get("类别类型") == "category", json.dumps(out, ensure_ascii=False)[:400])
    check("沙箱-可空整数保真", got.get("可空类型") == "Int64", json.dumps(out, ensure_ascii=False)[:400])
    check("沙箱-数值列不受影响", got.get("金额类型") == "float64", json.dumps(out, ensure_ascii=False)[:400])

    # 9f. 沙箱：to_json 无法序列化的列（period）降级为字符串，不让整轮失败
    period_df = pd.DataFrame({"月份": pd.period_range("2024-01", periods=2, freq="M")})
    out = run_in_sandbox(
        "result = {'dtype': str(df_1['月份'].dtype), 'head': df_1['月份'].head(2).tolist()}",
        {"df_1": period_df},
    )
    got = dict(out.get("table", {}).get("rows", [])) if out.get("ok") else {}
    check("沙箱-period降级", "period" not in str(got.get("dtype"))
          and got.get("head") == ["2024-01", "2024-02"],
          json.dumps(out, ensure_ascii=False)[:300])

    # 9g. 沙箱：没有数据集时也能正常跑（模型纯文字回答场景）
    out = run_in_sandbox("result = 1 + 1", {})
    check("沙箱-无数据集", out.get("ok") and out.get("value") == 2, json.dumps(out, ensure_ascii=False)[:300])

    # 10. CSV 解析
    df = parse_upload("t.csv", "a,b\n1,x\n2,y\n".encode())
    check("解析-CSV", list(df.columns) == ["a", "b"] and len(df) == 2)

    # 11. JSON 记录数组
    df = parse_upload("t.json", json.dumps([{"a": 1}, {"a": 2}]).encode())
    check("解析-JSON记录数组", list(df.columns) == ["a"] and len(df) == 2)

    # 12. JSON 二维数组
    df = parse_upload("t.json", json.dumps([[1, 2], [3, 4]]).encode())
    check("解析-JSON二维数组", df.shape == (2, 2))

    # 13. JSON 一维数组
    df = parse_upload("t.json", json.dumps([1, 2, 3]).encode())
    check("解析-JSON一维数组", df.shape == (3, 1) and "value" in df.columns)

    # 14. JSON 列字典
    df = parse_upload("t.json", json.dumps({"a": [1, 2], "b": [3, 4]}).encode())
    check("解析-JSON列字典", df.shape == (2, 2))

    # 15. 拒绝非白名单扩展名
    for bad in ("evil.xls", "evil.parquet", "evil.zip"):
        try:
            parse_upload(bad, b"x")
            check(f"解析-拒绝{bad}", False)
        except ValueError:
            check(f"解析-拒绝{bad}", True)

    # 15a. 分隔符嗅探：首选分隔符解析不出多列时才换候选
    df = parse_upload("t.csv", "name;amt\n甲;1\n乙;2\n".encode())
    check("解析-分号CSV", list(df.columns) == ["name", "amt"] and df.shape == (2, 2),
          str(df.shape))
    df = parse_upload("t.csv", "name\tamt\n甲\t1\n".encode())
    check("解析-制表符CSV", df.shape == (1, 2), str(df.shape))
    df = parse_upload("t.csv", "name|amt\n甲|1\n".encode())
    check("解析-管道CSV", df.shape == (1, 2), str(df.shape))
    df = parse_upload("t.csv", 'a,b\n"x;y",2\n'.encode())
    check("解析-逗号优先(字段含分号)", list(df.columns) == ["a", "b"] and df.iloc[0, 0] == "x;y",
          df.to_dict("records").__repr__())
    df = parse_upload("t.csv", "a\n1\n2\n".encode())
    check("解析-单列CSV不误判", df.shape == (2, 1), str(df.shape))
    df = parse_upload("t.tsv", "a\tb\n1\t2\n".encode())
    check("解析-TSV", list(df.columns) == ["a", "b"] and df.shape == (1, 2), str(df.shape))
    df = parse_upload("t.txt", "a;b\n1;2\n".encode())
    check("解析-TXT嗅探", list(df.columns) == ["a", "b"], str(list(df.columns)))
    df = parse_upload("t.csv", "name,amt\n甲,1\n".encode("gb18030"))
    check("解析-GBK仍可用", list(df.columns) == ["name", "amt"] and df.iloc[0, 0] == "甲")

    # 15b. JSON 包装形态（单键包记录数组）必须展平，不能退化成 1 列 object
    df = parse_upload("t.json", json.dumps({"data": [{"a": 1, "b": "x"}, {"a": 2, "b": "y"}]}).encode())
    check("解析-JSON data包装", list(df.columns) == ["a", "b"] and df.shape == (2, 2),
          f"{list(df.columns)} {df.shape}")
    df = parse_upload("t.json", json.dumps({"records": [{"u": {"n": "甲"}}]}).encode())
    check("解析-JSON 包装+嵌套", list(df.columns) == ["u.n"], str(list(df.columns)))
    df = parse_upload("t.json", json.dumps({"a": [1, 2], "b": [3, 4]}).encode())
    check("解析-JSON列字典不受影响", df.shape == (2, 2), str(df.shape))
    df = parse_upload("t.json", json.dumps({"data": [[1, 2], [3, 4]]}).encode())
    check("解析-JSON单键二维保持列字典", df.shape == (2, 1), str(df.shape))

    # 15c. JSON Lines
    df = parse_upload("t.jsonl", '{"a":1}\n{"a":2}\n'.encode())
    check("解析-JSONL", list(df.columns) == ["a"] and len(df) == 2, str(df.shape))
    df = parse_upload("t.ndjson", '{"a":1}\n\n{"a":2}\n'.encode())
    check("解析-NDJSON空行", len(df) == 2, str(df.shape))
    try:
        parse_upload("t.jsonl", b'{"a":1}\nnot-json\n')
        check("解析-JSONL非法行报错", False)
    except ValueError as exc:
        check("解析-JSONL非法行报错", "第 2 行" in str(exc), str(exc)[:120])

    # 15d. Excel
    try:
        import openpyxl
    except ImportError:
        openpyxl = None
    if openpyxl is None:
        check("解析-XLSX(跳过：未装 openpyxl)", True)
    else:
        from backend.data_store import parse_upload_detailed

        buf = io.BytesIO()
        with pd.ExcelWriter(buf, engine="openpyxl") as writer:
            pd.DataFrame({"a": [1, 2]}).to_excel(writer, sheet_name="一月", index=False)
            pd.DataFrame({"b": [3]}).to_excel(writer, sheet_name="二月", index=False)
        df, note = parse_upload_detailed("t.xlsx", buf.getvalue())
        check("解析-XLSX首表", list(df.columns) == ["a"] and len(df) == 2, str(df.shape))
        check("解析-XLSX多表提示", "二月" in note and "一月" in note, note)
        try:
            parse_upload("t.xlsx", b"PK\x03\x04not-a-workbook")
            check("解析-XLSX损坏报错", False)
        except ValueError:
            check("解析-XLSX损坏报错", True)

    # 16. url_guard：仅 http/https + 拒绝本机/私有/保留
    ok = True
    try:
        validate_http_url("http://127.0.0.1:11434/v1")
        ok = False
    except UnsafeURLError:
        pass
    check("url_guard-拒绝环回", ok)
    try:
        validate_http_url("http://192.168.1.10/v1")
        check("url_guard-拒绝私有段", False)
    except UnsafeURLError:
        check("url_guard-拒绝私有段", True)
    try:
        validate_http_url("http://localhost:8000/v1")
        check("url_guard-拒绝localhost", False)
    except UnsafeURLError:
        check("url_guard-拒绝localhost", True)
    try:
        validate_http_url("ftp://api.example.com")
        check("url_guard-拒绝非http", False)
    except UnsafeURLError:
        check("url_guard-拒绝非http", True)
    try:
        validate_http_url("http://198.18.0.135/v1")
        check("url_guard-拒绝保留段", False)
    except UnsafeURLError:
        check("url_guard-拒绝保留段", True)
    # 用公网 IP 字面量，避免本机 DNS/代理把域名解析到保留段导致误判
    try:
        validate_http_url("https://93.184.216.34/v1")
        check("url_guard-放行公网https", True)
    except UnsafeURLError as exc:
        check("url_guard-放行公网https", False, str(exc))

    print()
    if failures:
        print(f"自检失败 {len(failures)} 项：{failures}")
        return 1
    print("全部自检通过")
    return 0


if __name__ == "__main__":
    sys.exit(main())
